import torch
import torch.nn as nn
from torch import Tensor
from typing import List

class EnhancedSpectralLoss(nn.Module):
    def __init__(self, power: float = 0.3, factor_under: float = 2.0, eps: float = 1e-10):
        super().__init__()
        self.power = power
        self.factor_under = factor_under
        self.eps = eps

    def forward(self, predicted_spec: Tensor, target_spec: Tensor):
        pred_mag = predicted_spec.abs().clamp_min(self.eps).pow(self.power)
        target_mag = target_spec.abs().clamp_min(self.eps).pow(self.power)

        mag_err = (pred_mag - target_mag).square()
        if self.factor_under != 1.0:
            # Overpenalize when prediction < target (speech was cut)
            under_weight = torch.where(pred_mag < target_mag, self.factor_under, 1)
            mag_err = mag_err * under_weight

        loss_mag = mag_err.mean()

        return loss_mag

class ERBMaskLoss(nn.Module):
    """
    Direct supervision on the ERB mask using Ideal Amplitude Mask (IAM)
    Compute the loss of output gains with ideal gains/IAM
    Uses L2 + L4 penalties to heavily penalize large gain errors
    """
    def __init__(self, power_compress: float = 0.3, factor_under: float = 2.0, factor_l2: float = 1.0, factor_l4: float = 10.0, eps: float = 1e-10):
        super().__init__()
        self.power_compress = power_compress
        self.factor_under = factor_under
        self.factor_l2 = factor_l2
        self.factor_l4 = factor_l4
        self.eps = eps

    def forward(self, predicted_gains: Tensor, input_spec: Tensor, target_spec: Tensor, filterbank: Tensor) -> Tensor:
        input_pow = input_spec.abs().square()
        target_pow = target_spec.abs().square()

        fb = filterbank.to(input_spec.device).T
        input_erb_pow = input_pow @ fb
        target_erb_pow = target_pow @ fb

        # Ideal Amplitude Mask in ERB domain: sqrt(S_power / (X_power + eps))
        target_mask = (target_erb_pow / (input_erb_pow + self.eps)).sqrt().clamp(0.0, 1.0)

        if predicted_gains.ndim == 4 and predicted_gains.shape[1] == 1:
            target_mask = target_mask.unsqueeze(1)  # [B, 1, T, E]

        # Power compress target and prediction for dynamic range equalization
        g_pred = predicted_gains.clamp_min(self.eps).pow(self.power_compress)
        g_true = target_mask.clamp_min(self.eps).pow(self.power_compress)

        diff = g_pred - g_true
        if self.factor_under != 1.0:
            diff = diff * torch.where(g_pred < g_true, self.factor_under, 1.0)

        # L2 and L4 norm penalty
        loss_l2 = diff.square().clamp_min(1e-12).mean() * self.factor_l2
        loss_l4 = diff.square().clamp_min(1e-12).pow(2).mean() * self.factor_l4

        return loss_l2 + loss_l4

class MultiResMagnitudeLoss(nn.Module):
    """Computes magnitude spectral loss across multiple STFT resolutions.
    
    Helps Stage 1 resolve both fine pitch harmonics (n_fft=1024) and sharp
    temporal transients (n_fft=256) without introducing frame-boundary artifacts.
    """
    def __init__(
        self,
        n_ffts: List[int] = [256, 512, 1024],
        gamma: float = 0.3,
        factor_under: float = 1.5,
        eps: float = 1e-10,
    ):
        super().__init__()
        self.n_ffts = n_ffts
        self.gamma = gamma
        self.factor_under = factor_under
        self.eps = eps
    def forward(self, pred_wav: Tensor, target_wav: Tensor) -> Tensor:
        device = pred_wav.device
        loss = torch.zeros((), device=device)
        for n_fft in self.n_ffts:
            hop_length = n_fft // 4
            window = torch.hann_window(n_fft, device=device)
            y = torch.stft(
                pred_wav,
                n_fft=n_fft,
                hop_length=hop_length,
                window=window,
                return_complex=True,
            )
            s = torch.stft(
                target_wav,
                n_fft=n_fft,
                hop_length=hop_length,
                window=window,
                return_complex=True,
            )
            y_mag = y.abs().clamp_min(self.eps).pow(self.gamma)
            s_mag = s.abs().clamp_min(self.eps).pow(self.gamma)
            err = (y_mag - s_mag).square()
            if self.factor_under != 1.0:
                err = err * torch.where(y_mag < s_mag, self.factor_under, 1.0)
            loss = loss + err.mean()

        return loss / len(self.n_ffts)

class CombinedLoss(nn.Module):
    def __init__(
        self,
        filterbank: Tensor,
        lambda_mask: float = 0.5,
        lambda_stage1: float = 1.0,
        lambda_mrsl: float = 0.2,
        power: float = 0.3,
        n_fft: int = 512,
        hop_length: int = 128,
        win_length: int = 512
    ):
        super().__init__()
        self.spectral_loss = EnhancedSpectralLoss(power=power, factor_under=2.0)
        self.mask_loss = ERBMaskLoss(power_compress=power, factor_under=2.0)

        self.lambda_spec = lambda_stage1
        self.lambda_mask = lambda_mask
        self.lambda_mrsl = lambda_mrsl
        self.register_buffer("filterbank", filterbank)

        if lambda_mrsl > 0:
            self.mrsl = MultiResMagnitudeLoss(n_ffts=[256, 512, 1024], gamma=power)
            self.n_fft = n_fft
            self.hop_length = hop_length
            self.win_length = win_length
            self.register_buffer("istft_window", torch.hann_window(win_length))
        else:
            self.mrsl = None

    def forward(self,
                stage1_spec: Tensor, # [B, T, F] (Y^G)
                target_spec: Tensor, # [B, T, F] Clean target (S)
                input_spec: Tensor, # [B, T, F] Noisy input (X)
                pred_gains: Tensor, # [B, 1, T, erb_bins]
               ) -> Tensor:

        l_spec = self.spectral_loss(stage1_spec, target_spec)
        
        l_mask = self.mask_loss(pred_gains, input_spec, target_spec, self.filterbank)
        
        
        total_loss = self.lambda_mask * l_mask + self.lambda_spec * l_spec

        if self.mrsl is not None and self.lambda_mrsl > 0:
            enh_wav = torch.istft(
                stage1_spec.transpose(1, 2),
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.istft_window,
            )
            clean_wav = torch.istft(
                target_spec.transpose(1, 2),
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.istft_window,
            )
            l_mrsl = self.mrsl(enh_wav, clean_wav)
            total_loss = total_loss + self.lambda_mrsl * l_mrsl

        return total_loss