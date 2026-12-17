#!/usr/bin/env python3
"""
Standalone VoiceBank+DEMAND Test Set Evaluation & Metric Benchmarking for DuoFilter.

Computes standard objective speech enhancement metrics:
  - PESQ (Perceptual Evaluation of Speech Quality, Wideband)
  - STOI (Short-Time Objective Intelligibility)
  - SI-SDR (Scale-Invariant Signal-to-Distortion Ratio)
  - Composite Metrics: CSIG, CBAK, COVL (via pysepm)
  - Model Complexity: Trainable Parameter Count & MACs / sec (via thop)

Usage:
  python eval_voicebank.py \
      --checkpoint checkpoint/best_model.ckpt \
      --clean_dir /path/to/clean_testset_wav \
      --noisy_dir /path/to/noisy_testset_wav \
      --output_dir /path/to/save_enhanced_wavs \
      --save_csv evaluation_results.csv
"""

from __future__ import annotations
import argparse
import csv
import glob
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import Tensor, nn
import torchaudio

# Support running as a standalone script or within a package
try:
    from .model.DuoFilter import DuoFilter
    from .model.ERBFilterBank import wav_to_stft, stft_to_wav
except (ImportError, ValueError):
    from code.DuoFilter_V5.model.DuoFilter import DuoFilter
    from code.DuoFilter_V5.model.ERBFilterBank import wav_to_stft, stft_to_wav

# Optional benchmark dependencies
try:
    import pystoi
except ImportError:
    pystoi = None

try:
    from pesq import pesq
except ImportError:
    pesq = None

try:
    import pysepm
except ImportError:
    pysepm = None

try:
    from thop import profile
except ImportError:
    profile = None

# HOTFIX for NumPy 2.0 compatibility with pysepm
if not hasattr(np, 'NaN'):
    np.NaN = np.nan
if not hasattr(np, 'NINF'):
    np.NINF = -np.inf


# ==============================================================================
# Speech Metrics Utilities
# ==============================================================================

def calculate_si_sdr(estimate: Tensor, reference: Tensor, eps: float = 1e-8) -> float:
    """Calculates Scale-Invariant Signal-to-Distortion Ratio (SI-SDR) in dB."""
    est = estimate.flatten().double()
    ref = reference.flatten().double()

    # Zero-mean
    est = est - est.mean()
    ref = ref - ref.mean()

    # Projection scale factor alpha
    ref_energy = torch.sum(ref ** 2) + eps
    alpha = torch.sum(est * ref) / ref_energy

    e_target = alpha * ref
    e_res = est - e_target

    target_pow = torch.sum(e_target ** 2) + eps
    res_pow = torch.sum(e_res ** 2) + eps

    return float(10 * torch.log10(target_pow / res_pow).item())


def calculate_stoi(clean_wav: np.ndarray, deg_wav: np.ndarray, sr: int = 16000) -> float:
    """Calculates Short-Time Objective Intelligibility (STOI)."""
    if pystoi is None:
        return float("nan")
    return float(pystoi.stoi(clean_wav, deg_wav, sr, extended=False))


def calculate_pesq(clean_wav: np.ndarray, deg_wav: np.ndarray, sr: int = 16000) -> float:
    """Calculates Perceptual Evaluation of Speech Quality (PESQ Wideband)."""
    if pesq is None:
        return float("nan")
    try:
        c = np.clip(clean_wav.astype(np.float32), -1.0, 1.0)
        d = np.clip(deg_wav.astype(np.float32), -1.0, 1.0)
        mode = "wb" if sr in (16000, 48000) else "nb"
        return float(pesq(sr, c, d, mode))
    except Exception:
        return float("nan")


def print_model_complexity(model: nn.Module, device: torch.device, n_fft: int = 512, hop_length: int = 256):
    """Measures model parameters and MACs per 1 second of audio (16 kHz)."""
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total Trainable Parameters: {num_params:,} ({num_params / 1e3:.2f} K / {num_params / 1e6:.4f} M)")

    if profile is None:
        print("Note: 'thop' library not found. MACs computation skipped.")
        return

    # 1 second of audio at 16 kHz: 16000 samples -> (16000 // hop_length) + 1 frames
    frames_1sec = (16000 // hop_length) + 1  # 63 frames for hop=256
    dummy_input = torch.randn(1, 2, frames_1sec, n_fft // 2 + 1).to(device)

    try:
        import copy
        model_copy = copy.deepcopy(model).to(device)
        macs, _ = profile(model_copy, inputs=(dummy_input,), verbose=False)
        print(f"MACs (per 1 second of 16 kHz audio): {macs / 1e6:.2f} MMACs ({macs / 1e9:.4f} GMACs)")
        del model_copy
    except Exception as e:
        print(f"Could not calculate MACs: {e}")


def evaluate_vctk_demand(
    model: nn.Module,
    clean_dir: str,
    noisy_dir: str,
    device: torch.device,
    sample_rate: int = 16000,
    n_fft: int = 512,
    hop_length: int = 256,
    win_length: int = 512,
    max_files: Optional[int] = None,
    output_dir: Optional[str] = None,
    save_csv: Optional[str] = None
) -> Dict[str, list]:
    """Runs standard VoiceBank+DEMAND test set evaluation."""
    model.eval()
    window = torch.hann_window(window_length=win_length, device=device).pow(0.5)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    noisy_files = sorted(glob.glob(os.path.join(noisy_dir, "*.wav")))
    if max_files:
        noisy_files = noisy_files[:max_files]

    if not noisy_files:
        print(f"Warning: No .wav audio files found in: {noisy_dir}")
        return {}

    metrics = {
        "filename": [],
        "pesq": [], "stoi": [], "sisdr": [], "csig": [], "cbak": [], "covl": [],
        "noisy_pesq": [], "noisy_stoi": [], "noisy_sisdr": [], "noisy_csig": [], "noisy_cbak": [], "noisy_covl": []
    }

    print(os.linesep + f"Evaluating on {len(noisy_files)} files from VoiceBank+DEMAND...")

    with torch.inference_mode():
        for i, noisy_path in enumerate(noisy_files):
            filename = os.path.basename(noisy_path)
            clean_path = os.path.join(clean_dir, filename)

            if not os.path.exists(clean_path):
                continue

            # Load and resample
            noisy_wav, sr_n = torchaudio.load(noisy_path)
            clean_wav, sr_c = torchaudio.load(clean_path)

            if sr_n != sample_rate:
                noisy_wav = torchaudio.functional.resample(noisy_wav, sr_n, sample_rate)
            if sr_c != sample_rate:
                clean_wav = torchaudio.functional.resample(clean_wav, sr_c, sample_rate)

            # Move audio to target device and match length
            noisy_wav = noisy_wav.to(device)
            clean_wav = clean_wav.to(device)
            min_len = min(noisy_wav.shape[-1], clean_wav.shape[-1])
            noisy_wav = noisy_wav[..., :min_len]
            clean_wav = clean_wav[..., :min_len]

            # Forward STFT (noisy_wav is 2D [1, L])
            input_spec = wav_to_stft(noisy_wav, n_fft=n_fft, hop_length=hop_length, win_length=win_length, window=window)
            noisy_input = torch.stack([input_spec.real, input_spec.imag], dim=1)  # [1, 2, T, 257]

            enhanced_stft = model(noisy_input)

            # Inverse STFT (cast to float for safety)
            enhanced_cplx = torch.complex(enhanced_stft[:, 0].float(), enhanced_stft[:, 1].float())
            enh_wav = stft_to_wav(
                enhanced_cplx,
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                window=window.float(),
                length=min_len
            ).squeeze(0)

            # Save enhanced audio to disk if requested
            if output_dir:
                out_wav_path = os.path.join(output_dir, filename)
                torchaudio.save(out_wav_path, enh_wav.unsqueeze(0).cpu(), sample_rate)

            # Squeeze to 1D numpy arrays
            c_np = clean_wav.squeeze().cpu().numpy()
            e_np = enh_wav.squeeze().cpu().numpy()
            n_np = noisy_wav.squeeze().cpu().numpy()

            min_out_len = min(len(c_np), len(e_np), len(n_np))
            c_np = c_np[:min_out_len]
            e_np = e_np[:min_out_len]
            n_np = n_np[:min_out_len]

            # Enhanced Metrics
            curr_p = calculate_pesq(c_np, e_np, sample_rate)
            curr_s = calculate_stoi(c_np, e_np, sample_rate)
            curr_si = calculate_si_sdr(torch.tensor(e_np), torch.tensor(c_np))

            # Noisy Baseline Metrics
            curr_np_p = calculate_pesq(c_np, n_np, sample_rate)
            curr_np_s = calculate_stoi(c_np, n_np, sample_rate)
            curr_np_si = calculate_si_sdr(torch.tensor(n_np), torch.tensor(c_np))

            metrics["filename"].append(filename)
            metrics["pesq"].append(curr_p)
            metrics["stoi"].append(curr_s)
            metrics["sisdr"].append(curr_si)

            metrics["noisy_pesq"].append(curr_np_p)
            metrics["noisy_stoi"].append(curr_np_s)
            metrics["noisy_sisdr"].append(curr_np_si)

            # Composite Metrics (CSIG, CBAK, COVL) via pysepm
            curr_cs, curr_cb, curr_co = float("nan"), float("nan"), float("nan")
            curr_n_cs, curr_n_cb, curr_n_co = float("nan"), float("nan"), float("nan")
            if pysepm is not None:
                try:
                    curr_cs, curr_cb, curr_co = pysepm.composite(c_np, e_np, sample_rate)
                    curr_n_cs, curr_n_cb, curr_n_co = pysepm.composite(c_np, n_np, sample_rate)
                except Exception:
                    pass

            metrics["csig"].append(curr_cs)
            metrics["cbak"].append(curr_cb)
            metrics["covl"].append(curr_co)
            metrics["noisy_csig"].append(curr_n_cs)
            metrics["noisy_cbak"].append(curr_n_cb)
            metrics["noisy_covl"].append(curr_n_co)

            if (i + 1) % 50 == 0 or (i + 1) == len(noisy_files):
                print(f"Processed {i + 1}/{len(noisy_files)} files...")

    # ==========================================
    # Print Table Summary
    # ==========================================
    print("\n" + "="*50)
    print(" VoiceBank+DEMAND Test Set Results")
    print("="*50)
    print(f"{'Metric':<10} | {'Noisy':<8} | {'Enhanced':<8} | {'Delta (Δ)':<8}")
    print("-" * 50)

    p_n, p_e = np.nanmean(metrics['noisy_pesq']), np.nanmean(metrics['pesq'])
    s_n, s_e = np.nanmean(metrics['noisy_stoi']), np.nanmean(metrics['stoi'])
    si_n, si_e = np.nanmean(metrics['noisy_sisdr']), np.nanmean(metrics['sisdr'])

    print(f"{'PESQ':<10} | {p_n:<8.3f} | {p_e:<8.3f} | {p_e - p_n:<+8.3f}")
    print(f"{'STOI':<10} | {s_n:<8.3f} | {s_e:<8.3f} | {s_e - s_n:<+8.3f}")
    print(f"{'SI-SDR':<10} | {si_n:<8.2f} | {si_e:<8.2f} | {si_e - si_n:<+8.2f}")

    if pysepm is not None and any(not np.isnan(x) for x in metrics["csig"]):
        cs_n, cs_e = np.nanmean(metrics['noisy_csig']), np.nanmean(metrics['csig'])
        cb_n, cb_e = np.nanmean(metrics['noisy_cbak']), np.nanmean(metrics['cbak'])
        co_n, co_e = np.nanmean(metrics['noisy_covl']), np.nanmean(metrics['covl'])

        print(f"{'CSIG':<10} | {cs_n:<8.3f} | {cs_e:<8.3f} | {cs_e - cs_n:<+8.3f}")
        print(f"{'CBAK':<10} | {cb_n:<8.3f} | {cb_e:<8.3f} | {cb_e - cb_n:<+8.3f}")
        print(f"{'COVL':<10} | {co_n:<8.3f} | {co_e:<8.3f} | {co_e - co_n:<+8.3f}")
    print("="*50)

    # Optional CSV Export
    if save_csv:
        csv_path = Path(save_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "filename",
                "noisy_pesq", "pesq", "delta_pesq",
                "noisy_stoi", "stoi", "delta_stoi",
                "noisy_sisdr", "sisdr", "delta_sisdr",
                "noisy_csig", "csig", "delta_csig",
                "noisy_cbak", "cbak", "delta_cbak",
                "noisy_covl", "covl", "delta_covl"
            ])
            for idx in range(len(metrics["filename"])):
                writer.writerow([
                    metrics["filename"][idx],
                    f"{metrics['noisy_pesq'][idx]:.4f}", f"{metrics['pesq'][idx]:.4f}", f"{metrics['pesq'][idx] - metrics['noisy_pesq'][idx]:+.4f}",
                    f"{metrics['noisy_stoi'][idx]:.4f}", f"{metrics['stoi'][idx]:.4f}", f"{metrics['stoi'][idx] - metrics['noisy_stoi'][idx]:+.4f}",
                    f"{metrics['noisy_sisdr'][idx]:.2f}", f"{metrics['sisdr'][idx]:.2f}", f"{metrics['sisdr'][idx] - metrics['noisy_sisdr'][idx]:+.2f}",
                    f"{metrics['noisy_csig'][idx]:.4f}", f"{metrics['csig'][idx]:.4f}", f"{metrics['csig'][idx] - metrics['noisy_csig'][idx]:+.4f}",
                    f"{metrics['noisy_cbak'][idx]:.4f}", f"{metrics['cbak'][idx]:.4f}", f"{metrics['cbak'][idx] - metrics['noisy_cbak'][idx]:+.4f}",
                    f"{metrics['noisy_covl'][idx]:.4f}", f"{metrics['covl'][idx]:.4f}", f"{metrics['covl'][idx] - metrics['noisy_covl'][idx]:+.4f}",
                ])
        print(f"Detailed per-file evaluation saved to: {csv_path}")

    return metrics


# ==============================================================================
# CLI Entrypoint & Runner
# ==============================================================================

def find_default_path(candidates: list[str]) -> str | None:
    """Finds the first existing directory or file among candidates."""
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def parse_args():
    script_dir = Path(__file__).resolve().parent
    default_ckpt = script_dir / "checkpoint" / "best_model.ckpt"

    parser = argparse.ArgumentParser(
        description="Evaluate DuoFilter speech enhancement model on VoiceBank+DEMAND test corpus."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(default_ckpt) if default_ckpt.exists() else None,
        help="Path to trained model checkpoint (.ckpt or .pt).",
    )
    parser.add_argument(
        "--clean_dir",
        type=str,
        default=None,
        help="Path to VoiceBank+DEMAND clean test directory (e.g. clean_testset_wav).",
    )
    parser.add_argument(
        "--noisy_dir",
        type=str,
        default=None,
        help="Path to VoiceBank+DEMAND noisy test directory (e.g. noisy_testset_wav).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Optional path to directory where enhanced .wav files will be saved.",
    )
    parser.add_argument(
        "--save_csv",
        type=str,
        default=None,
        help="Optional path to export detailed per-file evaluation metrics (.csv).",
    )
    parser.add_argument(
        "--max_files",
        type=int,
        default=None,
        help="Limit the number of test files evaluated (useful for fast smoke tests).",
    )
    parser.add_argument(
        "--sample_rate",
        type=int,
        default=16000,
        help="Sampling rate in Hz (default: 16000).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Execution device: 'cuda', 'mps', or 'cpu' (auto-detected if omitted).",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=2.0,
        help="Amplified Complex Ratio Mask expansion factor beta (default: 2.0).",
    )
    parser.add_argument(
        "--skip_complexity",
        action="store_true",
        help="Skip MACs / parameter complexity profiling.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Determine execution device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
    print(f"==================================================")
    print(f" DuoFilter VoiceBank+DEMAND Evaluation Benchmark")
    print(f" Device: {device}")
    print(f"==================================================")

    # Resolve Clean & Noisy Test Directories
    clean_candidates = [
        args.clean_dir,
        "clean_testset_wav",
        "VoiceBank_Demand/clean_testset_wav",
        "/content/drive/MyDrive/DNS_Data/VoiceBank_Demand/clean_testset_wav",
        "/content/drive/MyDrive/DNS_Data/VoiceBank_Demand/clean_testset_wav/clean_testset_wav",
        "/kaggle/input/datasets/quanninhhoang/voicebank-demand/clean_testset_wav/clean_testset_wav",
        "/kaggle/input/datasets/quanninhhoang/voicebank-demand/clean_testset_wav",
    ]
    noisy_candidates = [
        args.noisy_dir,
        "noisy_testset_wav",
        "VoiceBank_Demand/noisy_testset_wav",
        "/content/drive/MyDrive/DNS_Data/VoiceBank_Demand/noisy_testset_wav",
        "/content/drive/MyDrive/DNS_Data/VoiceBank_Demand/noisy_testset_wav/noisy_testset_wav",
        "/kaggle/input/datasets/quanninhhoang/voicebank-demand/noisy_testset_wav/noisy_testset_wav",
        "/kaggle/input/datasets/quanninhhoang/voicebank-demand/noisy_testset_wav",
    ]

    clean_dir = find_default_path([c for c in clean_candidates if c is not None])
    noisy_dir = find_default_path([n for n in noisy_candidates if n is not None])

    if not clean_dir or not os.path.exists(clean_dir):
        print(f"\n[ERROR] Clean test set directory not found!")
        print("Please specify via `--clean_dir /path/to/clean_testset_wav`")
        sys.exit(1)

    if not noisy_dir or not os.path.exists(noisy_dir):
        print(f"\n[ERROR] Noisy test set directory not found!")
        print("Please specify via `--noisy_dir /path/to/noisy_testset_wav`")
        sys.exit(1)

    print(f" Clean Directory : {clean_dir}")
    print(f" Noisy Directory : {noisy_dir}")
    if args.output_dir:
        print(f" Enhanced Output : {args.output_dir}")
    if args.save_csv:
        print(f" CSV Results Log : {args.save_csv}")

    # 1. Load Checkpoint & Instantiate DuoFilter V5 Model
    checkpoint_path = args.checkpoint
    checkpoint = None
    model_kwargs = {
        "beta": args.beta,
        "use_skip_pconv": False,
        "dropout_p": 0.0,
        "use_ema_norm": False,
        "use_sm_dm": True,
        "c_enc": 64,
        "bot_channels": 48,
        "num_bot_blocks": 2,
        "num_downsamples": 2,
        "layer_scale_init": 0.1,
    }

    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f" Loading model weights from: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if isinstance(checkpoint, dict) and checkpoint.get("model_config"):
            model_kwargs.update(checkpoint["model_config"])
            model_kwargs["dropout_p"] = 0.0

    model = DuoFilter(**model_kwargs).to(device)

    if checkpoint is not None:
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        elif isinstance(checkpoint, dict):
            model.load_state_dict(checkpoint)
        else:
            print("Warning: Unrecognized checkpoint format. Attempting direct load...")
            model.load_state_dict(checkpoint)
        print(" -> Model checkpoint successfully loaded.")
    else:
        print("\n[WARNING] No checkpoint found or provided. Running with uninitialized random weights.")
        if checkpoint_path:
            print(f" Checked path: {checkpoint_path}")

    model.eval()

    # 3. Model Complexity Profiling
    if not args.skip_complexity:
        print("\n--- Model Complexity ---")
        print_model_complexity(model, device)

    # 4. Run VoiceBank+DEMAND Benchmark
    metrics = evaluate_vctk_demand(
        model=model,
        clean_dir=clean_dir,
        noisy_dir=noisy_dir,
        device=device,
        sample_rate=args.sample_rate,
        max_files=args.max_files,
        output_dir=args.output_dir,
        save_csv=args.save_csv
    )

    print("\nBenchmark Evaluation completed successfully.")
    return metrics


__all__ = [
    "calculate_si_sdr",
    "calculate_stoi",
    "calculate_pesq",
    "print_model_complexity",
    "evaluate_vctk_demand",
    "main"
]


if __name__ == "__main__":
    main()
