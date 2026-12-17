from typing import Any, Dict, List, Optional, Tuple
import torch
from torch import nn, Tensor
import torch.nn.functional as F

try:
    from .ERBFilterBank import ERBFilterBank
    from .EMANorm import CausalEmaNorm
    from .Layer import (
        CausalDepthwiseConv2d,
        CausalDepthwiseConvTranspose2d,
        CustomLayerNorm,
        LayerScale,
        PConv2d,
        get_groups,
    )
except (ImportError, ValueError):
    from code.DuoFilter_V5.model.ERBFilterBank import ERBFilterBank
    from code.DuoFilter_V5.model.EMANorm import CausalEmaNorm
    from code.DuoFilter_V5.model.Layer import (
        CausalDepthwiseConv2d,
        CausalDepthwiseConvTranspose2d,
        CustomLayerNorm,
        LayerScale,
        PConv2d,
        get_groups,
    )


class CausalSeparableConv2d(nn.Module):
    """
    Depthwise-Separable Convolution Block:
        x -> CausalDepthwiseConv2d -> PConv2d -> out
    """
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: Tuple[int, int] = (3, 3),
        stride: Tuple[int, int] = (1, 1),
        dropout_p: float = 0.0,
    ):
        super().__init__()
        self.depthwise = CausalDepthwiseConv2d(in_ch, kernel_size=kernel_size, stride=stride, use_norm=True, act=nn.Mish())
        self.pointwise = PConv2d(in_ch, out_ch, use_norm=True, act=nn.Mish())
        self.dropout = nn.Dropout2d(dropout_p) if dropout_p > 0.0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(self.pointwise(self.depthwise(x)))

    def forward_step(self, x: Tensor, cache: Optional[Tensor] = None) -> Tuple[Tensor, Optional[Tensor]]:
        h, new_cache = self.depthwise.forward_step(x, cache)
        return self.dropout(self.pointwise(h)), new_cache


class CausalSeparableConvTranspose2d(nn.Module):
    """
    Decoder Block:
        x -> PConv2d -> CausalDepthwiseConvTranspose2d -> out
    """
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: Tuple[int, int] = (1, 3),
        stride: Tuple[int, int] = (1, 2),
        dropout_p: float = 0.0,
    ):
        super().__init__()
        self.pointwise = PConv2d(in_ch, out_ch, use_norm=True, act=nn.Mish())
        self.depthwise = CausalDepthwiseConvTranspose2d(out_ch, kernel_size=kernel_size, stride=stride, use_norm=True, act=nn.Mish())
        self.dropout = nn.Dropout2d(dropout_p) if dropout_p > 0.0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(self.depthwise(self.pointwise(x)))


class ADCB(nn.Module):
    """
    Upgraded Asymmetric Dilated Convolutional Block across the Frequency Dimension only (d={1, 2, 4}).
    - Uses padding_mode='replicate' to avoid zero-padding edge cliffs on low/high bands.
    - Adds Global Frequency Context (SE-style) branch pooling strictly over F within frame t.
    - Entry norm and inner per-dilation dropout removed for clean N-block Pre-Norm stacking.
    - Inner per-dilation frame-wise GroupNorm uses get_groups(channels, 4).
    Strictly causal: operates exclusively on (B*T, C, F) within frame t (never accesses T).
    """
    def __init__(self, channels: int = 48, dilations: Tuple[int, ...] = (1, 2, 4)):
        super().__init__()
        num_groups = get_groups(channels, 4)

        layers = []
        for d in dilations:
            layers.append(nn.Sequential(
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size=3,
                    stride=1,
                    padding=d,
                    dilation=d,
                    groups=channels,
                    padding_mode="replicate",
                ),
                nn.GroupNorm(num_groups=num_groups, num_channels=channels),
                nn.Mish(),
                nn.Conv1d(channels, channels, kernel_size=1),
            ))

        self.convs = nn.ModuleList(layers)

        se_hidden = max(channels // 2, 1)
        self.se = nn.Sequential(
            nn.Linear(channels, se_hidden),
            nn.Mish(),
            nn.Linear(se_hidden, channels),
            nn.Sigmoid(),
        )
        self.proj = nn.Linear(channels, channels)

    def forward(self, x: Tensor) -> Tensor:
        """Input: (B, C, T, F) -> Output: (B, C, T, F)"""
        B, C, T, F_dim = x.shape
        res = x.permute(0, 2, 1, 3).reshape(B * T, C, F_dim)
        for conv in self.convs:
            res = res + conv(res)

        # Global Frequency Context (SE-style) strictly over F within frame t
        g = res.mean(dim=-1)  # (B*T, C)
        res = res * self.se(g).unsqueeze(-1)

        out = self.proj(res.permute(0, 2, 1)).permute(0, 2, 1)
        return out.view(B, T, C, F_dim).permute(0, 2, 1, 3).contiguous()


class CausalConvGLU(nn.Module):
    """
    Channel mixer with past-only 3x3 depthwise causal temporal filtering and sigmoid GLU gating.
    - Internal norm and residual addition stripped so block-level Pre-Norm + LayerScale wrapper controls residuals.
    - Replicate padding on frequency edges (left=1, right=1) and zero past-only padding on time (past=2, future=0).
    - Supports both offline forward(x) and streaming forward_step(x, cache) via a 2-frame FIFO buffer.
    """
    def __init__(self, channels: int = 48, expansion_factor: float = 1.0, dropout_p: float = 0.1):
        super().__init__()
        self.hidden_dim = int(channels * expansion_factor)

        self.fc1 = nn.Conv2d(channels, self.hidden_dim * 2, kernel_size=1)
        self.dwconv = nn.Conv2d(
            self.hidden_dim,
            self.hidden_dim,
            kernel_size=3,
            stride=1,
            padding=0,
            groups=self.hidden_dim,
            bias=True,
        )
        self.act = nn.Mish()
        self.dropout = nn.Dropout(dropout_p) if dropout_p > 0.0 else nn.Identity()
        self.fc2 = nn.Conv2d(self.hidden_dim, channels, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        x_branch, v_branch = self.fc1(x).chunk(2, dim=1)
        # Replicate pad frequency edges (left=1, right=1), then past-only zero pad time (past=2, future=0)
        x_pad = F.pad(x_branch, (1, 1, 0, 0), mode="replicate")
        x_pad = F.pad(x_pad, (0, 0, 2, 0), mode="constant", value=0.0)
        gated = self.act(self.dwconv(x_pad)) * torch.sigmoid(v_branch)
        return self.fc2(self.dropout(gated))

    def forward_step(self, x: Tensor, cache: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        """Streaming step for T=1 input: x shape (B, C, 1, F), cache shape (B, hidden_dim, 2, F)."""
        x_branch, v_branch = self.fc1(x).chunk(2, dim=1)
        if cache is None:
            cache = x_branch.new_zeros(x_branch.shape[0], self.hidden_dim, 2, x_branch.shape[3])
        x_cat = torch.cat([cache, x_branch], dim=2)  # (B, hidden_dim, 3, F)
        new_cache = x_cat[:, :, 1:, :].detach()      # (B, hidden_dim, 2, F)
        x_pad = F.pad(x_cat, (1, 1, 0, 0), mode="replicate")
        gated = self.act(self.dwconv(x_pad)) * torch.sigmoid(v_branch)
        return self.fc2(self.dropout(gated)), new_cache


class ADCB_Temporal_Block(nn.Module):
    """
    Single strictly causal Pre-Norm dual-path bottleneck block:
      1. x + LayerScale(ADCB(FrameNorm(x)))
      2. x + LayerScale(Dropout(time_fc(Uni-GRU(FrameNorm(x)))))
      3. x + LayerScale(CausalConvGLU(FrameNorm(x)))
    """
    def __init__(self, channels: int = 48, freq_bins: int = 32, dropout_p: float = 0.1, layer_scale_init: float = 0.1):
        super().__init__()
        # 1. Parallel Frequency Path via Upgraded ADCB
        self.freq_norm = CustomLayerNorm((channels, freq_bins), stat_dims=(1, 3))
        self.freq_adcb = ADCB(channels=channels, dilations=(1, 2, 4))
        self.ls_freq = LayerScale(channels, init_value=layer_scale_init)

        # 2. Strictly Causal Temporal Path via Uni-GRU
        self.time_norm = CustomLayerNorm((channels, freq_bins), stat_dims=(1, 3))
        self.time_gru = nn.GRU(channels, channels, bidirectional=False, batch_first=True)
        self.time_fc = nn.Linear(channels, channels)
        self.time_dropout = nn.Dropout(dropout_p) if dropout_p > 0.0 else nn.Identity()
        self.ls_time = LayerScale(channels, init_value=layer_scale_init)

        # 3. Channel Mixer via CausalConvGLU
        self.glu_norm = CustomLayerNorm((channels, freq_bins), stat_dims=(1, 3))
        self.conv_glu = CausalConvGLU(channels=channels, expansion_factor=1.0, dropout_p=dropout_p)
        self.ls_glu = LayerScale(channels, init_value=layer_scale_init)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.ls_freq(self.freq_adcb(self.freq_norm(x)))

        B, C, T, F_dim = x.shape
        h_t = self.time_norm(x).permute(0, 3, 2, 1).reshape(B * F_dim, T, C)
        out_t, _ = self.time_gru(h_t)
        out_t = self.time_dropout(self.time_fc(out_t))
        out_t = out_t.view(B, F_dim, T, C).permute(0, 3, 2, 1).contiguous()
        x = x + self.ls_time(out_t)

        x = x + self.ls_glu(self.conv_glu(self.glu_norm(x)))
        return x

    def forward_step(
        self,
        x: Tensor,
        gru_h: Optional[Tensor] = None,
        glu_cache: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        x = x + self.ls_freq(self.freq_adcb(self.freq_norm(x)))

        B, C, T, F_dim = x.shape
        h_t = self.time_norm(x).permute(0, 3, 2, 1).reshape(B * F_dim, T, C)
        out_t, new_gru_h = self.time_gru(h_t, gru_h)
        out_t = self.time_dropout(self.time_fc(out_t))
        out_t = out_t.view(B, F_dim, T, C).permute(0, 3, 2, 1).contiguous()
        x = x + self.ls_time(out_t)

        glu_out, new_glu_cache = self.conv_glu.forward_step(self.glu_norm(x), glu_cache)
        x = x + self.ls_glu(glu_out)
        return x, new_gru_h.detach(), new_glu_cache


class ADCB_Temporal_Bottleneck(nn.Module):
    """
    Decoupled N-Block Stackable Causal Bottleneck (independent weights per block):
      1x1 Proj (C_enc -> C_bot) -> [Block 1 .. Block N] -> Final Frame-Wise Norm -> 1x1 Proj (C_bot -> C_enc) + LayerScale
    """
    def __init__(
        self,
        in_channels: int = 64,
        bot_channels: int = 48,
        freq_bins: int = 32,
        num_blocks: int = 2,
        dropout_p: float = 0.1,
        layer_scale_init: float = 0.1,
    ):
        super().__init__()
        self.proj_in = nn.Conv2d(in_channels, bot_channels, kernel_size=1)
        self.blocks = nn.ModuleList([
            ADCB_Temporal_Block(
                channels=bot_channels,
                freq_bins=freq_bins,
                dropout_p=dropout_p,
                layer_scale_init=layer_scale_init,
            )
            for _ in range(num_blocks)
        ])
        self.final_norm = CustomLayerNorm((bot_channels, freq_bins), stat_dims=(1, 3))
        self.proj_out = nn.Conv2d(bot_channels, in_channels, kernel_size=1)
        self.ls_out = LayerScale(in_channels, init_value=layer_scale_init)

    def forward(self, x: Tensor) -> Tensor:
        h = self.proj_in(x)
        for block in self.blocks:
            h = block(h)
        h = self.final_norm(h)
        return self.ls_out(self.proj_out(h))

    def forward_step(
        self,
        x: Tensor,
        block_states: Optional[List[Dict[str, Optional[Tensor]]]] = None,
    ) -> Tuple[Tensor, List[Dict[str, Tensor]]]:
        h = self.proj_in(x)
        if block_states is None:
            block_states = [{"gru": None, "glu_buf": None} for _ in self.blocks]
        new_states: List[Dict[str, Tensor]] = []
        for block, st in zip(self.blocks, block_states):
            h, new_gru, new_glu = block.forward_step(h, st["gru"], st["glu_buf"])
            new_states.append({"gru": new_gru, "glu_buf": new_glu})
        h = self.final_norm(h)
        return self.ls_out(self.proj_out(h)), new_states


class DuoFilter(nn.Module):
    """
    Full Strictly Causal Pipeline:
        STFT -> BM -> SFE -> Separable Encoder (F=32 or F=16) -> N-Block Causal Bottleneck -> Separable Decoder -> FP32 SM-DM/CRM -> BS -> iSTFT
    """
    def __init__(
        self,
        beta: float = 2.0,
        use_skip_pconv: bool = False,
        dropout_p: float = 0.1,
        use_ema_norm: bool = False,
        use_sm_dm: bool = True,
        c_enc: int = 64,
        bot_channels: int = 48,
        num_bot_blocks: int = 2,
        num_downsamples: int = 2,
        layer_scale_init: float = 0.1,
    ):
        super().__init__()
        assert num_downsamples in (1, 2, 3), f"num_downsamples must be 1, 2 (F=32), or 3 (F=16), got {num_downsamples}"

        self.beta = beta
        self.use_skip_pconv = use_skip_pconv
        self.use_ema_norm = use_ema_norm
        self.use_sm_dm = use_sm_dm
        self.c_enc = c_enc
        self.bot_channels = bot_channels
        self.num_bot_blocks = num_bot_blocks
        self.num_downsamples = num_downsamples
        self.layer_scale_init = layer_scale_init
        self.bot_freq_bins = 128 // (2 ** num_downsamples)

        self.config = {
            "beta": beta,
            "use_skip_pconv": use_skip_pconv,
            "dropout_p": dropout_p,
            "use_ema_norm": use_ema_norm,
            "use_sm_dm": use_sm_dm,
            "c_enc": c_enc,
            "bot_channels": bot_channels,
            "num_bot_blocks": num_bot_blocks,
            "num_downsamples": num_downsamples,
            "layer_scale_init": layer_scale_init,
        }

        self.erb = ERBFilterBank(n_fft=512, fs=16000, n_linear=64, n_erb=64)
        self.ema_norm = CausalEmaNorm(alpha=0.99, eps=1e-5) if self.use_ema_norm else nn.Identity()

        # Causal Depthwise-Separable Encoder
        self.enc0 = CausalSeparableConv2d(9, c_enc, kernel_size=(3, 3), stride=(1, 1), dropout_p=0.0)
        self.encs = nn.ModuleList([
            CausalSeparableConv2d(c_enc, c_enc, kernel_size=(1, 3), stride=(1, 2), dropout_p=0.0)
            for _ in range(num_downsamples)
        ])

        # Skip Connection Projections (index 0 corresponds to x0, ..., index num_downsamples to deepest skip)
        if self.use_skip_pconv:
            self.skip_projs = nn.ModuleList([
                PConv2d(c_enc, c_enc, use_norm=False, act=None, bias=False)
                for _ in range(num_downsamples + 1)
            ])
        else:
            self.skip_projs = nn.ModuleList([nn.Identity() for _ in range(num_downsamples + 1)])

        # Decoupled N-Block Stackable Causal Bottleneck
        self.bottleneck = ADCB_Temporal_Bottleneck(
            in_channels=c_enc,
            bot_channels=bot_channels,
            freq_bins=self.bot_freq_bins,
            num_blocks=num_bot_blocks,
            dropout_p=dropout_p,
            layer_scale_init=layer_scale_init,
        )

        # Causal Depthwise-Separable Transposed Conv Decoder (deepest to shallowest)
        self.ups = nn.ModuleList([
            CausalSeparableConvTranspose2d(c_enc, c_enc, kernel_size=(1, 3), stride=(1, 2), dropout_p=0.0)
            for _ in range(num_downsamples)
        ])

        # Output projection using PConv2d
        self.final_conv = PConv2d(c_enc, 2, use_norm=False, act=None, bias=True)

    def _extract_sfe(
        self,
        noisy_stft: Tensor,
        ema_state: Optional[Dict[str, Tensor]] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Optional[Dict[str, Tensor]]]:
        Yr, Yi = noisy_stft[:, 0], noisy_stft[:, 1]
        mag = torch.clamp(Yr.float() ** 2 + Yi.float() ** 2, min=1e-12) ** 0.15
        feat = torch.stack([Yr, Yi, mag.to(Yr.dtype)], dim=1)  # (B, 3, T, 257)
        feat_sub = self.erb.bm(feat)
        new_ema_state = None
        if self.use_ema_norm:
            if ema_state is not None:
                feat_sub, new_ema_state = self.ema_norm.forward_step(feat_sub, ema_state)
            else:
                feat_sub = self.ema_norm(feat_sub)
        x_pad = F.pad(feat_sub, (1, 1, 0, 0), mode="reflect")
        feat_sfe = x_pad.unfold(dimension=-1, size=3, step=1).permute(0, 1, 4, 2, 3).reshape(noisy_stft.shape[0], 9, -1, 128)
        return feat_sfe, Yr, Yi, new_ema_state

    def _synthesize_mask(self, d0: Tensor, Yr: Tensor, Yi: Tensor) -> Tensor:
        # Amplified Tanh Complex Subband Mask: [-beta, beta]
        crm_sub = self.beta * torch.tanh(self.final_conv(d0) / self.beta)

        # Run mask synthesis in FP32 so sqrt(m_r^2 + m_i^2 + 1e-8) maintains precision
        crm_sub_fp32 = crm_sub.float()
        Yr_fp32 = Yr.float()
        Yi_fp32 = Yi.float()

        if not self.use_sm_dm:
            crm_full = self.erb.bs(crm_sub_fp32)
            Mr, Mi = crm_full[:, 0], crm_full[:, 1]
            Sr = Yr_fp32 * Mr - Yi_fp32 * Mi
            Si = Yr_fp32 * Mi + Yi_fp32 * Mr
            return torch.stack([Sr, Si], dim=1)

        # SM-DM: Subband Magnitude Decoupled Masking
        # 1. Low-Band (0 - 2 kHz, bins 0..63): Full Complex Ratio Masking (CRM)
        y_low_r = Yr_fp32[:, :, :64]
        y_low_i = Yi_fp32[:, :, :64]
        m_low_r = crm_sub_fp32[:, 0, :, :64]
        m_low_i = crm_sub_fp32[:, 1, :, :64]

        s_low_r = y_low_r * m_low_r - y_low_i * m_low_i
        s_low_i = y_low_r * m_low_i + y_low_i * m_low_r

        # 2. High-Band (2 - 8 kHz, subbands 64..127): Subband Magnitude Scaling (preserves noisy phase)
        m_high_r = crm_sub_fp32[:, 0, :, 64:]
        m_high_i = crm_sub_fp32[:, 1, :, 64:]
        g_erb = torch.sqrt(m_high_r.pow(2) + m_high_i.pow(2) + 1e-8)  # [B, T, 64]
        g_linear = torch.matmul(g_erb, self.erb.bs_matrix.float().t())  # [B, T, 193]

        s_high_r = Yr_fp32[:, :, 64:] * g_linear
        s_high_i = Yi_fp32[:, :, 64:] * g_linear

        Sr = torch.cat([s_low_r, s_high_r], dim=-1)  # [B, T, 257]
        Si = torch.cat([s_low_i, s_high_i], dim=-1)  # [B, T, 257]
        return torch.stack([Sr, Si], dim=1)

    def init_streaming_state(
        self,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> Dict[str, Any]:
        """Initializes explicit streaming buffers for B=1, T=1 frame-by-frame inference."""
        if device is None:
            device = next(self.parameters()).device
        state: Dict[str, Any] = {
            "enc0_buf": torch.zeros(batch_size, 9, 2, 128, device=device, dtype=dtype),
            "bot_states": [
                {
                    "gru": torch.zeros(1, batch_size * self.bot_freq_bins, self.bot_channels, device=device, dtype=dtype),
                    "glu_buf": torch.zeros(batch_size, block.conv_glu.hidden_dim, 2, self.bot_freq_bins, device=device, dtype=dtype),
                }
                for block in self.bottleneck.blocks
            ],
        }
        if self.use_ema_norm:
            state["ema_state"] = self.ema_norm.init_state(batch_size, 3, 128, device=device)
        return state

    def forward(self, noisy_stft: Tensor) -> Tensor:
        """
        Offline forward pass:
            noisy_stft: [B, 2, T, 257] -> enhanced_stft: [B, 2, T, 257]
        """
        feat_sfe, Yr, Yi, _ = self._extract_sfe(noisy_stft)

        # Encoder
        skips = [self.enc0(feat_sfe)]
        for enc in self.encs:
            skips.append(enc(skips[-1]))

        # Bottleneck
        d = self.bottleneck(skips[-1])

        # Decoder (deepest to shallowest)
        for i, up in enumerate(self.ups):
            skip_idx = self.num_downsamples - i
            d = up(d + self.skip_projs[skip_idx](skips[skip_idx]))
        d0 = d + self.skip_projs[0](skips[0])

        return self._synthesize_mask(d0, Yr, Yi)

    def forward_step(self, noisy_frame: Tensor, state: Optional[Dict[str, Any]] = None) -> Tuple[Tensor, Dict[str, Any]]:
        """
        Strictly causal single-frame streaming pass (B, 2, 1, 257).
        Matches offline forward() within numerical precision when state is persisted across frames.
        """
        assert noisy_frame.shape[2] == 1, f"forward_step expects T=1, got T={noisy_frame.shape[2]}"
        if state is None:
            state = self.init_streaming_state(batch_size=noisy_frame.shape[0], device=noisy_frame.device, dtype=noisy_frame.dtype)

        ema_state = state.get("ema_state") if self.use_ema_norm else None
        feat_sfe, Yr, Yi, new_ema_state = self._extract_sfe(noisy_frame, ema_state=ema_state)

        # Encoder (enc0 uses 2-frame FIFO; enc1+ have kt=1 so no temporal state needed)
        x0, new_enc0_buf = self.enc0.forward_step(feat_sfe, state["enc0_buf"])
        skips = [x0]
        for enc in self.encs:
            skips.append(enc(skips[-1]))

        # Bottleneck (N GRU hidden states + N CausalConvGLU 2-frame FIFOs)
        d, new_bot_states = self.bottleneck.forward_step(skips[-1], state["bot_states"])

        # Decoder (kt=1 on all upsampling stages)
        for i, up in enumerate(self.ups):
            skip_idx = self.num_downsamples - i
            d = up(d + self.skip_projs[skip_idx](skips[skip_idx]))
        d0 = d + self.skip_projs[0](skips[0])

        enhanced_frame = self._synthesize_mask(d0, Yr, Yi)
        new_state: Dict[str, Any] = {"enc0_buf": new_enc0_buf, "bot_states": new_bot_states}
        if self.use_ema_norm:
            new_state["ema_state"] = new_ema_state
        return enhanced_frame, new_state


def build_optimizer_param_groups(model: nn.Module, weight_decay: float = 1e-4) -> List[Dict[str, Any]]:
    """
    AdamW parameter grouping:
    Excludes LayerScale, CustomLayerNorm (gamma/beta), BatchNorm2d, GroupNorm, LayerNorm, and 1D biases (wd=0.0).
    Applies weight_decay only to 2D+ weights.
    """
    no_decay_modules = (LayerScale, CustomLayerNorm, nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm)
    no_decay_ids = set()
    for module in model.modules():
        if isinstance(module, no_decay_modules):
            for p in module.parameters(recurse=False):
                no_decay_ids.add(id(p))

    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if id(param) in no_decay_ids or param.ndim < 2 or name.endswith(".bias"):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    return [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
