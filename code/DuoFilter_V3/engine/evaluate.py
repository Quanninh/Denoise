from __future__ import annotations
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

try:
    from ..model.ERBFilterBank import wav_to_stft, stft_to_wav
except (ImportError, ValueError):
    from code.DuoFilter_V3.model.ERBFilterBank import wav_to_stft, stft_to_wav


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    window: Tensor,
    device: torch.device,
) -> float:
    """Evaluates validation loss on a DataLoader using MultiResolutionNormLoss."""
    model.eval()
    total_val_loss = 0.0
    total_batches = 0

    for batch in loader:
        noisy_wav = batch["noisy_wav"].to(device)
        clean_target = batch["clean_target"].to(device)
        wav_len = noisy_wav.shape[-1]

        # 1. Forward STFT
        noisy_spec = wav_to_stft(noisy_wav, n_fft=512, hop_length=256, win_length=512, window=window)
        clean_spec = wav_to_stft(clean_target, n_fft=512, hop_length=256, win_length=512, window=window)

        noisy_input = torch.stack([noisy_spec.real, noisy_spec.imag], dim=1)
        clean_stft = torch.stack([clean_spec.real, clean_spec.imag], dim=1)

        # 2. Forward inference through model
        with torch.amp.autocast(device.type, enabled=(device.type == "cuda")):
            enhanced_stft = model(noisy_input)

            # 3. Time synthesis via iSTFT
            enhanced_cplx = torch.complex(enhanced_stft[:, 0].float(), enhanced_stft[:, 1].float())
            s_hat_time = stft_to_wav(
                enhanced_cplx,
                n_fft=512,
                hop_length=256,
                win_length=512,
                window=window.float(),
                length=wav_len,
            )

            # 4. Multi-Resolution Inside-Norm Loss
            loss = criterion(enhanced_stft, clean_stft, s_hat_time.unsqueeze(1), clean_target.unsqueeze(1))

        total_val_loss += loss.item()
        total_batches += 1

    return total_val_loss / max(1, total_batches)


__all__ = ["evaluate_model"]
