import os
import time
from pathlib import Path
from typing import List, Dict, Optional, Any

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

try:
    from ..model.ERBFilterBank import wav_to_stft, stft_to_wav
    from .evaluate import evaluate_model
except (ImportError, ValueError):
    from code.DuoFilter_V5.model.ERBFilterBank import wav_to_stft, stft_to_wav
    from code.DuoFilter_V5.engine.evaluate import evaluate_model


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    criterion: nn.Module,
    total_virtual_epochs: Optional[int] = None,
    checkpoint_dir: str = "/kaggle/working/checkpoints",
    device: Optional[torch.device] = None,
    best_val_loss: float = float("inf"),
    grad_accum_steps: int = 1,
    grad_clip_norm: float = 5.0,
    start_virtual_epoch: int = 0,
    initial_global_step: int = 0,
    initial_audio_hours: float = 0.0,
    target_audio_hours: float = 10000.0,
    segment_seconds: float = 3.0,
    epochs: Optional[int] = None,
    warmup_steps: int = 500,
) -> List[Dict]:
    """
    Trains DuoFilter V5 in pure FP32 using the 10,000-Hour Virtual Epoch Budget System
    with Gradient Accumulation and Linear LR Warmup.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

    if total_virtual_epochs is None:
        total_virtual_epochs = epochs if epochs is not None else 47

    checkpoint_path = Path(checkpoint_dir)
    checkpoint_path.mkdir(parents=True, exist_ok=True)

    window = torch.hann_window(window_length=512, device=device).pow(0.5)
    history = []

    base_lrs = [group["lr"] for group in optimizer.param_groups]
    global_step = initial_global_step
    cumulative_audio_hours = initial_audio_hours

    effective_batch = (train_loader.batch_size or 64) * grad_accum_steps
    print(os.linesep + f"Starting DuoFilter V5 {target_audio_hours:,.0f}-Hour Training Loop ({total_virtual_epochs} Virtual Epochs)")
    print(f"Effective Batch Size: {effective_batch} | Warmup Steps: {warmup_steps} | Device: {device.type.upper()} (FP32)" + os.linesep)

    for v_epoch in range(start_virtual_epoch, total_virtual_epochs):
        epoch_start_time = time.perf_counter()
        model.train()
        total_train_loss = 0.0
        accumulated_batches = 0
        window_has_grads = False
        num_batches = len(train_loader)

        optimizer.zero_grad(set_to_none=True)

        for batch_idx, batch in enumerate(train_loader):
            # Linear LR warmup for N >= 2 stacked GRU stability
            if warmup_steps > 0 and global_step < warmup_steps:
                warmup_scale = float(global_step + 1) / float(warmup_steps)
                for group, base_lr in zip(optimizer.param_groups, base_lrs):
                    group["lr"] = base_lr * warmup_scale

            noisy_wav = batch["noisy_wav"].to(device)        # [B, L]
            clean_target = batch["clean_target"].to(device)  # [B, L]
            wav_len = noisy_wav.shape[-1]
            current_batch_size = noisy_wav.shape[0]

            # 1. Forward STFT
            noisy_spec = wav_to_stft(noisy_wav, n_fft=512, hop_length=256, win_length=512, window=window)
            clean_spec = wav_to_stft(clean_target, n_fft=512, hop_length=256, win_length=512, window=window)

            noisy_input = torch.stack([noisy_spec.real, noisy_spec.imag], dim=1)
            clean_stft = torch.stack([clean_spec.real, clean_spec.imag], dim=1)

            # 2. Forward pass through DuoFilter V5 in pure FP32
            enhanced_stft = model(noisy_input)  # [B, 2, T, 257]

            # 3. iSTFT Time-Domain reconstruction & Loss
            enhanced_stft_fp32 = enhanced_stft.float()
            enhanced_cplx = torch.complex(enhanced_stft_fp32[:, 0], enhanced_stft_fp32[:, 1])
            s_hat_time = stft_to_wav(
                enhanced_cplx, n_fft=512, hop_length=256, win_length=512, window=window.float(), length=wav_len
            )

            # 4. Multi-Resolution AMT Loss (scaled by actual accumulation window size)
            window_start = (batch_idx // grad_accum_steps) * grad_accum_steps
            effective_accum_steps = min(grad_accum_steps, num_batches - window_start)
            loss = criterion(
                enhanced_stft_fp32, clean_stft.float(), s_hat_time.unsqueeze(1), clean_target.float().unsqueeze(1)
            )
            scaled_loss = loss / effective_accum_steps

            if not torch.isfinite(scaled_loss):
                print(f"Warning: Non-finite loss at virtual epoch {v_epoch+1}, batch {batch_idx}! Skipping step.")
                continue

            scaled_loss.backward()
            accumulated_batches += 1
            window_has_grads = True

            # Accumulate audio exposure
            batch_audio_hours = (current_batch_size * segment_seconds) / 3600.0
            cumulative_audio_hours += batch_audio_hours

            # Step optimizer at accumulation boundary
            if ((batch_idx + 1) % grad_accum_steps == 0 or (batch_idx + 1) == num_batches) and window_has_grads:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                window_has_grads = False
                global_step += 1

            total_train_loss += loss.detach().item()

        train_loss = total_train_loss / max(accumulated_batches, 1)

        # Validation Pass (Fixed deterministic validation set)
        val_loss = evaluate_model(model, val_loader, criterion, window, device)

        # Step LR scheduler only after linear warmup completes
        if global_step >= warmup_steps:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            elif hasattr(scheduler, "step"):
                scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        epoch_duration = time.perf_counter() - epoch_start_time
        mins, secs = divmod(int(epoch_duration), 60)
        time_str = f"{mins:02d}m {secs:02d}s"

        history.append({
            "virtual_epoch": v_epoch + 1,
            "epoch": v_epoch + 1,
            "global_step": global_step,
            "cumulative_audio_hours": cumulative_audio_hours,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "lr": current_lr,
        })

        # Check and update best validation loss before packaging checkpoint
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss

        sampler_state = (
            train_loader.sampler.state_dict()
            if hasattr(train_loader.sampler, "state_dict")
            else None
        )

        ckpt_payload = {
            "virtual_epoch": v_epoch + 1,
            "epoch": v_epoch + 1,
            "global_step": global_step,
            "cumulative_audio_hours": cumulative_audio_hours,
            "model_config": getattr(model, "config", None),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if hasattr(scheduler, "state_dict") else None,
            "sampler_state_dict": sampler_state,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "best_val_loss": best_val_loss,
        }

        # Save periodic checkpoint
        torch.save(ckpt_payload, checkpoint_path / f"epoch_{v_epoch + 1:03d}.ckpt")

        # Save best model
        status_flag = ""
        if is_best:
            torch.save(ckpt_payload, checkpoint_path / "best_model.ckpt")
            status_flag = " -> [Best checkpoint saved!]"

        print(
            f"Virtual Epoch [{v_epoch + 1:02d}/{total_virtual_epochs:02d}] [{time_str}] "
            f"Step: {global_step:,} | Audio: {cumulative_audio_hours:,.1f}/{target_audio_hours:,.0f}h | "
            f"Train: {train_loss:.6f} | Val: {val_loss:.6f} | LR: {current_lr:.2e}{status_flag}",
            flush=True,
        )

        if cumulative_audio_hours >= target_audio_hours:
            print(f"\nTarget budget of {target_audio_hours:,.0f} audio hours reached successfully!")
            break

    return history
