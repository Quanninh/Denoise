import os
import math
import argparse
from typing import Optional
import torch

try:
    from .model.DuoFilter import DuoFilter, build_optimizer_param_groups
    from .loss.loss import MultiResolutionNormLoss
    from .engine.train import train_model
    from .data.data_loader import get_dataloaders
except (ImportError, ValueError):
    from code.DuoFilter_V5.model.DuoFilter import DuoFilter, build_optimizer_param_groups
    from code.DuoFilter_V5.loss.loss import MultiResolutionNormLoss
    from code.DuoFilter_V5.engine.train import train_model
    from code.DuoFilter_V5.data.data_loader import get_dataloaders

device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

# Training & Audio Hyperparameters
sample_rate = 16000
segment_samples = 48000  # 3.0 seconds
segment_seconds = segment_samples / sample_rate

n_fft = 512
hop_length = 256
win_length = 512

# 10,000 Hours Target
target_audio_hours = 10000.0
steps_per_virtual_epoch = 1000

physical_batch_size = 64
grad_accum_steps = 1
effective_batch_size = physical_batch_size * grad_accum_steps  # 64

# Mathematical Derivations
audio_seconds_per_step = effective_batch_size * segment_seconds                    # 192.0 s/step
audio_hours_per_step = audio_seconds_per_step / 3600.0                             # 0.0533 h/step
total_audio_seconds = target_audio_hours * 3600.0                                  # 36,000,000 s
total_optimizer_steps = math.ceil(total_audio_seconds / audio_seconds_per_step)    # 187,500
total_virtual_epochs = math.ceil(total_optimizer_steps / steps_per_virtual_epoch)  # 188
hours_per_virtual_epoch = steps_per_virtual_epoch * audio_hours_per_step           # 53.33 h

samples_per_virtual_epoch = steps_per_virtual_epoch * effective_batch_size         # 64,000

learning_rate = 5e-4
weight_decay = 1e-4
dropout_p = 0.1
grad_clip_norm = 5.0
warmup_steps = 500

# Stackable Causal Bottleneck Hyperparameters (from DuoFilter_V5.ipynb)
c_enc = 64
num_downsamples = 2      # F = 128 / 2^2 = 32
num_bot_blocks = 2       # N replicated blocks with independent weights
bot_channels = 48        # C_bot (~iso-param at N=2, F=32)
layer_scale_init = 0.1

# Dataset Paths
clean_dir = "/kaggle/input/datasets/quanninhhoang/dns-cleanspeech-dataset/train"
noise_dir = "/kaggle/input/datasets/quanninhhoang/dns-noise-dataset/train"
rir_dir = "/kaggle/input/datasets/quanninhhoang/dns-impulse-dataset/train"

val_clean_dir = "/kaggle/input/datasets/quanninhhoang/dns-cleanspeech-dataset/val"
val_noise_dir = "/kaggle/input/datasets/quanninhhoang/dns-noise-dataset/val"
val_rir_dir = "/kaggle/input/datasets/quanninhhoang/dns-impulse-dataset/val"

checkpoint_dir = "/kaggle/working/checkpoints"


def parse_args():
    parser = argparse.ArgumentParser(description="Train DuoFilter V5 speech enhancement model.")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint (.ckpt) to resume training from.")
    return parser.parse_args()


def main(resume_path: Optional[str] = None):
    print(f"Using device: {device}")

    # 1. Initialize DuoFilter V5 Model
    model = DuoFilter(
        beta=2.0,
        use_skip_pconv=False,
        dropout_p=dropout_p,
        use_ema_norm=False,
        use_sm_dm=True,
        c_enc=c_enc,
        bot_channels=bot_channels,
        num_bot_blocks=num_bot_blocks,
        num_downsamples=num_downsamples,
        layer_scale_init=layer_scale_init,
    ).to(device)

    # 2. Multi-Resolution Inside-Norm Loss
    criterion = MultiResolutionNormLoss(
        n_fft=n_fft,
        fs=sample_rate,
        fft_sizes=(256, 512, 1024),
        hop_sizes=(128, 256, 512),
        gamma=1.5,
        f0=1000.0,
        mu=2.0,
        c=0.3,
        eps=1e-6,
    ).to(device)

    param_groups = build_optimizer_param_groups(model, weight_decay=weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-6)

    # State variables for resuming training
    start_virtual_epoch = 0
    initial_global_step = 0
    initial_audio_hours = 0.0
    best_val_loss = float("inf")
    initial_sampler_state_dict = None

    if resume_path and os.path.exists(resume_path):
        print(f"Resuming training from checkpoint: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        if "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if ckpt.get("scheduler_state_dict") and hasattr(scheduler, "load_state_dict"):
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        initial_sampler_state_dict = ckpt.get("sampler_state_dict")
        start_virtual_epoch = ckpt.get("virtual_epoch", 0)
        initial_global_step = ckpt.get("global_step", 0)
        initial_audio_hours = ckpt.get("cumulative_audio_hours", 0.0)
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        print(
            f" -> Successfully loaded checkpoint! Resuming from Virtual Epoch {start_virtual_epoch}, "
            f"Step {initial_global_step:,}, Audio Hours {initial_audio_hours:.1f}h, Best Val Loss: {best_val_loss:.6f}"
        )

    # 3. DataLoaders with VirtualEpochSampler
    train_loader, val_loader = get_dataloaders(
        clean_dir=clean_dir,
        noise_dir=noise_dir,
        rir_dir=rir_dir,
        val_clean_dir=val_clean_dir,
        val_noise_dir=val_noise_dir,
        val_rir_dir=val_rir_dir,
        batch_size=physical_batch_size,
        samples_per_virtual_epoch=samples_per_virtual_epoch,
        num_workers=4,
    )

    if train_loader is None or val_loader is None:
        print(f"Dataset path '{clean_dir}' not found on local disk. Please check and configure dataset paths.")
        return

    if initial_sampler_state_dict and hasattr(train_loader.sampler, "load_state_dict"):
        train_loader.sampler.load_state_dict(initial_sampler_state_dict)
        print(" -> Restored VirtualEpochSampler ring-buffer state.")

    print(f"Train micro-batches per epoch : {len(train_loader):,} ({len(train_loader)//grad_accum_steps:,} optimizer steps)")
    print(f"Validation batches            : {len(val_loader):,}")

    # 4. Trigger Training
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        total_virtual_epochs=total_virtual_epochs,
        checkpoint_dir=checkpoint_dir,
        device=device,
        best_val_loss=best_val_loss,
        grad_accum_steps=grad_accum_steps,
        grad_clip_norm=grad_clip_norm,
        start_virtual_epoch=start_virtual_epoch,
        initial_global_step=initial_global_step,
        initial_audio_hours=initial_audio_hours,
        target_audio_hours=target_audio_hours,
        segment_seconds=segment_seconds,
        warmup_steps=warmup_steps,
    )
    return history


if __name__ == "__main__":
    cli_args = parse_args()
    main(resume_path=cli_args.resume)
