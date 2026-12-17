from typing import Dict, Optional, Tuple, Union
import torch
from torch import nn, Tensor
import torch.nn.functional as F


class CausalEmaNorm(nn.Module):
    """
    Strictly causal, phase-preserving, FP32-safe, stateful Causal EMA RMS Normalizer.

    Normalizes time-frequency features (B, C, T, F) strictly causally across time T
    using a bias-corrected exponential moving average of signal power:
        p_t = alpha * p_{t-1} + (1 - alpha) * u_t
        p_hat_t = p_t / (1 - alpha^{t+1})
        out_t = x_t / sqrt(p_hat_t + eps)

    Key properties:
    - Strictly causal: frame t depends exclusively on frames <= t (past-only conv / recurrence).
    - Phase-preserving: when complex_channels=True and C >= 2, channels [0, 1] (Yr, Yi) share
      a single complex power envelope u_t = Yr^2 + Yi^2 so complex phase atan2(Yi, Yr) is preserved.
      Remaining channels [2:] (e.g., compressed magnitude) are normalized by their own power u_t = x_c^2.
    - Bias-corrected initialization: eliminates the var=1.0 warm-up bias and avoids zeroing frame 0.
    - FP32-safe: runs EMA accumulation and division in float32, then casts back to input dtype.
    - Stateful streaming: supports persistent state via forward(..., state, return_state=True)
      or forward_step(x_frame, state), matching offline causal inference exactly.
    - Fast offline training: uses chunked past-only 1D convolution instead of a per-frame Python loop.
    """

    def __init__(
        self,
        alpha: float = 0.99,
        eps: float = 1e-5,
        complex_channels: bool = True,
        chunk_size: int = 256,
    ):
        super().__init__()
        if not (0.0 <= alpha < 1.0):
            raise ValueError(f"alpha must be in [0.0, 1.0), got {alpha}")
        self.alpha = float(alpha)
        self.eps = float(eps)
        self.complex_channels = bool(complex_channels)
        self.chunk_size = int(chunk_size)

    def _effective_channels(self, channels: int) -> int:
        return (channels - 1) if (self.complex_channels and channels >= 2) else channels

    def init_state(
        self,
        batch_size: int,
        channels: int,
        freq_bins: int,
        device: Optional[torch.device] = None,
    ) -> Dict[str, Tensor]:
        """Initializes FP32 streaming state for causal frame-by-frame or chunked inference."""
        c_eff = self._effective_channels(channels)
        return {
            "ema_pow": torch.zeros(batch_size, c_eff, freq_bins, device=device, dtype=torch.float32),
            "alpha_pow": torch.ones((), device=device, dtype=torch.float32),
        }

    def _compute_power(self, x_fp32: Tensor) -> Tensor:
        """Computes per-frame power tensor u of shape (B, C_eff, T, F) in FP32."""
        if self.complex_channels and x_fp32.shape[1] >= 2:
            cplx_pow = x_fp32[:, 0:1].pow(2) + x_fp32[:, 1:2].pow(2)
            if x_fp32.shape[1] > 2:
                rest_pow = x_fp32[:, 2:].pow(2)
                return torch.cat([cplx_pow, rest_pow], dim=1)
            return cplx_pow
        return x_fp32.pow(2)

    def _expand_scale(self, inv_rms: Tensor, channels: int) -> Tensor:
        """Broadcasts shared complex scale from (B, C_eff, T, F) back to (B, C, T, F)."""
        if self.complex_channels and channels >= 2:
            cplx_scale = inv_rms[:, 0:1].expand(-1, 2, -1, -1)
            if channels > 2:
                return torch.cat([cplx_scale, inv_rms[:, 1:]], dim=1)
            return cplx_scale
        return inv_rms

    def _ema_chunk_causal(
        self,
        u_chunk: Tensor,
        ema_prev: Tensor,
        alpha_pow_prev: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Exact causal EMA over a time chunk u_chunk of shape (B, C_eff, L, F) in FP32:
            p_t = alpha^{t+1} * ema_prev + (1 - alpha) * sum_{k=0}^{t} alpha^{t-k} * u_k
            denom_t = 1 - alpha_pow_prev * alpha^{t+1}
        Uses strictly left-padded causal conv1d (zero right/future padding).
        """
        B, C_eff, L, F_bins = u_chunk.shape
        device = u_chunk.device

        if L == 1:
            u0 = u_chunk[:, :, 0, :]
            ema_curr = self.alpha * ema_prev + (1.0 - self.alpha) * u0
            alpha_pow_curr = alpha_pow_prev * self.alpha
            denom = (1.0 - alpha_pow_curr).clamp_min(1e-7)
            p_hat = (ema_curr / denom).unsqueeze(2)
            return p_hat, ema_curr, alpha_pow_curr

        # Powers: [alpha^1, alpha^2, ..., alpha^L]
        exponents = torch.arange(1, L + 1, device=device, dtype=torch.float32)
        alpha_powers = torch.pow(
            torch.tensor(self.alpha, device=device, dtype=torch.float32),
            exponents,
        )  # (L,)

        # Past-only causal conv1d kernel: weight[j] = (1 - alpha) * alpha^{(L - 1) - j}
        kernel_exponents = torch.arange(L - 1, -1, -1, device=device, dtype=torch.float32)
        kernel = (1.0 - self.alpha) * torch.pow(
            torch.tensor(self.alpha, device=device, dtype=torch.float32),
            kernel_exponents,
        )  # (L,)
        weight = kernel.view(1, 1, L)

        # Reshape (B, C_eff, L, F) -> (B * C_eff * F, 1, L) for grouped/shared 1D causal conv
        u_flat = u_chunk.permute(0, 1, 3, 2).reshape(B * C_eff * F_bins, 1, L)
        u_padded = F.pad(u_flat, (L - 1, 0))  # Strictly past-only left padding
        conv_out = F.conv1d(u_padded, weight).view(B, C_eff, F_bins, L).permute(0, 1, 3, 2)

        # Add decayed carry-over state from previous chunks
        p_seq = conv_out + ema_prev.unsqueeze(2) * alpha_powers.view(1, 1, L, 1)

        # Bias-correction denominator: 1 - alpha_pow_prev * alpha^{t+1}
        denom = (1.0 - alpha_pow_prev * alpha_powers).clamp_min(1e-7).view(1, 1, L, 1)
        p_hat = p_seq / denom

        ema_last = p_seq[:, :, -1, :]
        alpha_pow_last = alpha_pow_prev * alpha_powers[-1]
        return p_hat, ema_last, alpha_pow_last

    def forward(
        self,
        x: Tensor,
        state: Optional[Dict[str, Tensor]] = None,
        return_state: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, Dict[str, Tensor]]]:
        B, C, T, F_bins = x.shape
        if state is None:
            state = self.init_state(B, C, F_bins, device=x.device)

        if T == 0:
            out = x.clone()
            return (out, state) if return_state else out

        orig_dtype = x.dtype
        x_fp32 = x.float()
        u = self._compute_power(x_fp32)  # (B, C_eff, T, F)

        ema_curr = state["ema_pow"].to(device=x.device, dtype=torch.float32)
        alpha_pow_curr = state["alpha_pow"].to(device=x.device, dtype=torch.float32)

        if T <= self.chunk_size:
            p_hat, ema_curr, alpha_pow_curr = self._ema_chunk_causal(u, ema_curr, alpha_pow_curr)
        else:
            p_hat_chunks = []
            for start in range(0, T, self.chunk_size):
                end = min(start + self.chunk_size, T)
                p_hat_c, ema_curr, alpha_pow_curr = self._ema_chunk_causal(
                    u[:, :, start:end, :], ema_curr, alpha_pow_curr
                )
                p_hat_chunks.append(p_hat_c)
            p_hat = torch.cat(p_hat_chunks, dim=2)

        inv_rms = torch.rsqrt(p_hat.clamp_min(0.0) + self.eps)
        scale = self._expand_scale(inv_rms, C)
        out = (x_fp32 * scale).to(dtype=orig_dtype)

        if return_state:
            new_state = {"ema_pow": ema_curr, "alpha_pow": alpha_pow_curr}
            return out, new_state
        return out

    def forward_step(
        self,
        x_frame: Tensor,
        state: Optional[Dict[str, Tensor]] = None,
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """Strictly causal single-frame (or chunk) streaming step returning (out, new_state)."""
        return self.forward(x_frame, state=state, return_state=True)
