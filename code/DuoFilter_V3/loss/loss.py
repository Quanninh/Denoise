from __future__ import annotations
from typing import List, Tuple, Optional
import torch
from torch import nn, Tensor
import torch.nn.functional as F


class MultiResolutionNormLoss(nn.Module):
    def __init__(self, n_fft: int = 512, fs: int = 16000, fft_sizes=(256, 512, 1024), hop_sizes=(128, 256, 512), gamma: float = 1.5, f0: float = 1000.0, mu: float = 2.0, c: float = 0.3, eps: float = 1e-6):
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.gamma = gamma
        self.f0 = f0
        self.mu = mu
        self.c = c
        self.eps = eps

        # Build Frequency Pre-Emphasis Weight Vector: w(f)
        # f = k * (fs / n_fft), k = 0..256
        num_bins = n_fft // 2 + 1
        freqs = torch.linspace(0.0, fs / 2.0, steps=num_bins)  # [257]
        w_f = 1.0 + self.gamma * torch.log10(1.0 + freqs / self.f0)  # [257]
        for fft_sz in self.fft_sizes:
            self.register_buffer(f"window_{fft_sz}", torch.hann_window(fft_sz))

        self.register_buffer("w_f", w_f.view(1, 1, num_bins))  # Broadcastable to [B, T, 257]

    def forward(self, S_hat: Tensor, S: Tensor, s_hat_time: Tensor, s_time: Tensor) -> Tensor:
        """
        Args:
            S_hat: Predicted STFT [B, 2, T, 257]
            S: Clean Target STFT [B, 2, T, 257]
            s_hat_time: Predicted Waveform [B, 1, L]
            s_time: Clean Target Waveform [B, 1, L]
        """
        # 1. Primary Magnitude Loss (Inside-norm power compression)
        mag_hat_sq = S_hat[:, 0]**2 + S_hat[:, 1]**2
        mag_target_sq = S[:, 0]**2 + S[:, 1]**2

        A_hat = (mag_hat_sq + self.eps) ** (self.c / 2.0)  # [B, T, 257]
        A = (mag_target_sq + self.eps) ** (self.c / 2.0)   # [B, T, 257]

        diff = A_hat - A

        asym_weights = 1.0 + (self.mu - 1.0) * (diff < 0.0).to(diff.dtype)

        focal_error = asym_weights * diff.square()

        loss_mag = torch.mean(self.w_f.to(diff.dtype) * focal_error)

        # 2. Inside-Norm Stabilized Complex Loss
        scale_hat = (mag_hat_sq + self.eps)**((self.c - 1.0) / 2.0)
        scale_target = (mag_target_sq + self.eps)**((self.c - 1.0) / 2.0)
        loss_complex = F.mse_loss(S_hat * scale_hat.unsqueeze(1), S * scale_target.unsqueeze(1))

        # 3. Multi-Resolution Waveform Spectral Loss (Inside-norm eps to prevent NaN gradients on silent frames)
        loss_mr = 0.0
        for fft_sz, hop in zip(self.fft_sizes, self.hop_sizes):
            win = getattr(self, f"window_{fft_sz}").to(s_time.device)
            Y_hat = torch.stft(s_hat_time.squeeze(1), fft_sz, hop, window=win, return_complex=True)
            with torch.no_grad():
                Y_target = torch.stft(s_time.squeeze(1), fft_sz, hop, window=win, return_complex=True)
                mag_target_mr = (Y_target.real.pow(2) + Y_target.imag.pow(2) + self.eps) ** (self.c / 2.0)

            mag_hat_mr = (Y_hat.real.pow(2) + Y_hat.imag.pow(2) + self.eps) ** (self.c / 2.0)
            loss_mr += F.l1_loss(mag_hat_mr, mag_target_mr)

        return 0.50 * loss_mag + 0.30 * loss_complex + 0.20 * (loss_mr / len(self.fft_sizes))
