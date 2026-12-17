import torch
from torch import nn, Tensor
import torch.nn.functional as F
from typing import Tuple, Optional


def get_groups(channels: int, max_groups: int = 4) -> int:
    """Finds the largest valid divisor of channels <= max_groups for GroupNorm."""
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class CustomLayerNorm(nn.Module):
    """
    Strictly causal frame-wise (C, F) normalization on (B, C, T, F) via stat_dims=(1, 3).
    Computes statistics in FP32 strictly within each frame t (zero access to frames != t).
    """
    def __init__(self, input_dims: Tuple[int, ...], stat_dims: Tuple[int, ...] = (1, 3), num_dims: int = 4, eps: float = 1e-5):
        super().__init__()
        assert len(input_dims) == len(stat_dims)
        param_size = [1] * num_dims
        for input_dim, stat_dim in zip(input_dims, stat_dims):
            param_size[stat_dim] = input_dim
        self.gamma = nn.Parameter(torch.ones(*param_size, dtype=torch.float32))
        self.beta = nn.Parameter(torch.zeros(*param_size, dtype=torch.float32))
        self.eps = eps
        self.stat_dims = stat_dims
        self.num_dims = num_dims

    def forward(self, x: Tensor) -> Tensor:
        assert x.ndim == self.num_dims
        orig_dtype = x.dtype
        x_fp32 = x.float()
        var_, mu_ = torch.var_mean(x_fp32, dim=self.stat_dims, unbiased=False, keepdim=True)
        x_hat = (x_fp32 - mu_) * torch.rsqrt(var_ + self.eps)
        return (x_hat * self.gamma + self.beta).to(orig_dtype)


class LayerScale(nn.Module):
    """
    Per-channel learnable residual scaling (init=0.1..0.2, AdamW weight_decay=0.0).
    Strictly causal: pointwise scaling along C at frame t only.
    """
    def __init__(self, channels: int, init_value: float = 0.1):
        super().__init__()
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), init_value, dtype=torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        return x * self.gamma.to(x.dtype)


class CausalDepthwiseConv2d(nn.Module):
    """
    Causal Depthwise Convolution across Time and Frequency.
    - enc0: kt=3, kf=3 (strictly past-only temporal padding, supports streaming FIFO cache).
    - enc1+: kt=1, kf=3, stride=(1, 2) on F axis only (zero temporal lookahead).
    """
    def __init__(
        self,
        channels: int,
        kernel_size: Tuple[int, int] = (3, 3),
        stride: Tuple[int, int] = (1, 1),
        use_norm: bool = True,
        act: Optional[nn.Module] = None,
        bias: Optional[bool] = None,
    ):
        super().__init__()
        kt, kf = kernel_size
        self.kt = kt
        self.kf = kf
        self.pad = (kf // 2, kf // 2, kt - 1, 0)  # (pad_left, pad_right, pad_past, pad_future)

        if bias is None:
            bias = not use_norm

        self.dwconv = nn.Conv2d(
            channels,
            channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            groups=channels,
            bias=bias,
        )

        self.norm = nn.BatchNorm2d(channels) if use_norm else nn.Identity()
        self.act = act if act is not None else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.norm(self.dwconv(F.pad(x, self.pad))))

    def forward_step(self, x: Tensor, cache: Optional[Tensor] = None) -> Tuple[Tensor, Optional[Tensor]]:
        """Streaming step for T=1 input: x shape (B, C, 1, F)."""
        if self.kt > 1:
            if cache is None:
                cache = x.new_zeros(x.shape[0], x.shape[1], self.kt - 1, x.shape[3])
            x_cat = torch.cat([cache, x], dim=2)  # (B, C, kt, F)
            new_cache = x_cat[:, :, 1:, :].detach()
            x_pad = F.pad(x_cat, (self.kf // 2, self.kf // 2, 0, 0))
        else:
            new_cache = cache
            x_pad = F.pad(x, (self.kf // 2, self.kf // 2, 0, 0))
        return self.act(self.norm(self.dwconv(x_pad))), new_cache


class CausalDepthwiseConvTranspose2d(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: Tuple[int, int] = (1, 3),
        stride: Tuple[int, int] = (1, 2),
        use_norm: bool = True,
        act: Optional[nn.Module] = None,
        bias: Optional[bool] = None,
    ):
        super().__init__()
        kt, kf = kernel_size
        self.kt = kt
        if bias is None:
            bias = not use_norm

        self.dwtconv = nn.ConvTranspose2d(
            channels,
            channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=(0, kf // 2),
            output_padding=(0, stride[1] - 1),
            groups=channels,
            bias=bias,
        )

        self.norm = nn.BatchNorm2d(channels) if use_norm else nn.Identity()
        self.act = act if act is not None else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        out = self.dwtconv(x)
        if self.kt > 1:
            out = out[:, :, :-(self.kt - 1), :]
        return self.act(self.norm(out))


class PConv2d(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        use_norm: bool = True,
        act: Optional[nn.Module] = None,
        bias: Optional[bool] = None,
    ):
        super().__init__()
        if bias is None:
            bias = not use_norm

        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, bias=bias)
        self.norm = nn.BatchNorm2d(out_ch) if use_norm else nn.Identity()
        self.act = act if act is not None else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.norm(self.conv(x)))
