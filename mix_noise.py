import random
from typing import Optional, Tuple, Union, List
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from torch import Tensor

def tailor_dB_FS(wav: Tensor, target_dB_FS: float, eps: float = 1e-6) -> float:
    """Normalizes audio to a specific dBFS level."""
    rms = torch.sqrt(torch.mean(wav**2) + eps)
    scalar = float(10 ** (target_dB_FS / 20.0) / rms)
    return scalar


def apply_rir_and_target(
    clean_y: Tensor,
    rir_wav: Tensor,
    time_early: float = 0.05,
    sr: int = 16000,
) -> Tuple[Tensor, Tensor]:
    """Splits RIR into full reverberation (input) and early reflections (target)."""
    T0 = int(time_early * sr)
    T1 = 480
    len_rir = rir_wav.shape[-1]
    device = rir_wav.device

    clean_y_reverb = torchaudio.functional.fftconvolve(clean_y, rir_wav)[:, : clean_y.shape[-1]]

    if len_rir > (T0 + T1):
        Rd = 200.0
        alpha = 0.4
        in_slope_decay = torch.arange(1, len_rir - T0 + 1, 1, device=device, dtype=torch.float32)
        slope_decay = 10 ** ((-3.0 * in_slope_decay) / Rd)
        decay = torch.cat((torch.ones(T0, device=device), slope_decay), dim=0)

        in_slope_att = torch.arange(1, T1 + 1, 1, device=device, dtype=torch.float32)
        slope_att = (1 + alpha) / 2.0 + (1 - alpha) * torch.cos(torch.pi * in_slope_att / T1) / 2.0
        const = alpha * torch.ones(len_rir - T1 - T0, device=device)
        attenuated = torch.cat((torch.ones(T0, device=device), slope_att, const), dim=0)

        out_filter = attenuated * decay
        rir_shorten = rir_wav * out_filter.unsqueeze(0)
    elif (T0 + T1) >= len_rir > T0:
        Rd = 200.0
        in_slope_decay = torch.arange(1, len_rir - T0 + 1, 1, device=device, dtype=torch.float32)
        slope_decay = 10 ** ((-3.0 * in_slope_decay) / Rd)
        decay = torch.cat((torch.ones(T0, device=device), slope_decay), dim=0)
        rir_shorten = rir_wav * decay.unsqueeze(0)
    else:
        rir_shorten = rir_wav

    clean_target = torchaudio.functional.fftconvolve(clean_y, rir_shorten)[:, : clean_y.shape[-1]]
    return clean_y_reverb, clean_target


def apply_clean_augmentations(clean_wav: Tensor, rng: random.Random, sr: int = 16000) -> Tensor:
    """Invariance Augmentation: 2nd-order biquad EQ."""
    if rng.random() < 0.5:
        center_freq = rng.uniform(250, sr // 2 - 500)
        q = rng.uniform(0.7, 2.5)
        gain_db = rng.uniform(-6.0, 6.0)
        clean_wav = torchaudio.functional.equalizer_biquad(
            clean_wav, sample_rate=sr, center_freq=center_freq, gain=gain_db, Q=q
        )
    return clean_wav


def apply_clipping_distortion(noisy_wav: Tensor, rng: random.Random, p: float = 0.25) -> Tensor:
    """Distortion Transform: Applied only to noisy speech."""
    if rng.random() < p:
        peak = torch.max(torch.abs(noisy_wav)) + 1e-7
        theta = rng.uniform(0.5, 0.85) * peak
        clipped_wav = torch.clamp(noisy_wav, -theta, theta)
        return clipped_wav / (theta / peak)
    return noisy_wav


def snr_mix(
    clean_y: Tensor,
    noise_y: Tensor,
    snr: float,
    rir_wav: Optional[Tensor] = None,
    interf_wav: Optional[Tensor] = None,
    sir_db: Optional[float] = None,
    rng: Optional[random.Random] = None,
    target_dB_FS: float = -25.0,
    target_dB_FS_floating_value: float = 10.0,
    time_early: float = 0.05,
    eps: float = 1e-6,
    sr: int = 16000,
) -> Tuple[Tensor, Tensor]:
    """Acoustic mixing with SNR calibration, gain float, and headroom protection."""
    if rng is None:
        rng = random.Random()

    # 1. Reverberation split
    if rir_wav is not None:
        clean_y_reverb, clean_target = apply_rir_and_target(
            clean_y, rir_wav, time_early=time_early, sr=sr
        )
    else:
        clean_y_reverb = clean_y
        clean_target = clean_y

    speech_rms = torch.sqrt(torch.mean(clean_y_reverb**2) + eps)

    # 2. Scale background noise to exact SNR relative to speech
    noise_scalar = tailor_dB_FS(noise_y, -snr, eps)
    noise_scalar = speech_rms * noise_scalar
    noisy_y = clean_y_reverb + (noise_y * noise_scalar)

    # 3. Secondary speaker addition at exact SIR
    if interf_wav is not None and sir_db is not None:
        interf_scalar = tailor_dB_FS(interf_wav, -sir_db, eps)
        interf_scalar = speech_rms * interf_scalar
        noisy_y = noisy_y + (interf_wav * interf_scalar)

    # 4. Floating microphone gain (+/- 10 dB)
    sampled_target_dB = rng.uniform(
        target_dB_FS - target_dB_FS_floating_value,
        target_dB_FS + target_dB_FS_floating_value,
    )
    final_gain = tailor_dB_FS(noisy_y, sampled_target_dB, eps)

    # 5. Headroom protection
    max_val = torch.max(torch.abs(noisy_y)) * final_gain
    if max_val > 0.95:
        scale = 0.95 / (max_val + eps)
        final_gain = final_gain * scale

    noisy_y = noisy_y * final_gain
    clean_target = clean_target * final_gain

    return noisy_y, clean_target

def _prepare_audio_tensor(
    audio: Union[str, Tensor],
    target_sr: int = 16000,
    target_samples: Optional[int] = None,
    rng: Optional[random.Random] = None,
) -> Tensor:
    """Helper to convert str path or Tensor into a mono [1, L] tensor."""
    if rng is None:
        rng = random.Random()

    if isinstance(audio, str):
        wav_np, sr = sf.read(audio, dtype="float32")
        wav = torch.from_numpy(wav_np).float()
    elif isinstance(audio, Tensor):
        wav = audio.float().clone()
        sr = target_sr
    else:
        raise TypeError(f"Expected file path (str) or torch.Tensor, got {type(audio)}")

    # Downmix multi-channel to mono
    if wav.ndim > 1:
        if wav.shape[0] < wav.shape[-1]:
            wav = wav.mean(dim=0)
        else:
            wav = wav.mean(dim=-1)

    # Resample
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=target_sr)

    # Crop or pad to target length
    if target_samples is not None:
        if wav.shape[-1] > target_samples:
            start = rng.randint(0, wav.shape[-1] - target_samples)
            wav = wav[start : start + target_samples]
        elif wav.shape[-1] < target_samples:
            wav = F.pad(wav, (0, target_samples - wav.shape[-1]))

    return wav.unsqueeze(0) if wav.ndim == 1 else wav


def mix_audio(
    clean_audio: Union[str, Tensor],
    noise_audio: Union[str, Tensor, List[Union[str, Tensor]]],
    rir_audio: Optional[Union[str, Tensor]] = None,
    interf_audio: Optional[Union[str, Tensor]] = None,
    snr_db: Optional[float] = None,
    sir_db: Optional[float] = None,
    sr: int = 16000,
    segment_samples: Optional[int] = 48000,
    seed: Optional[int] = None,
) -> Tuple[Tensor, Tensor]:
    """
    Takes clean and noisy audio, runs dynamic mixing augmentations,
    and returns (clean_speech, noisy_speech).

    Args:
        clean_audio: Clean speech (Tensor [L] or path to .wav)
        noise_audio: Noise audio or list of noises (Tensor [L] or path to .wav)
        rir_audio: Optional RIR (Tensor or path to .wav)
        interf_audio: Optional secondary speaker (Tensor or path to .wav)
        snr_db: Target SNR (dB). If None, chosen from [-5, 0, 5, 10, 15, 20]
        sir_db: Target SIR (dB). If None, drawn from [3.0, 10.0]
        sr: Sample rate (default 16000)
        segment_samples: Target sample count (default 48000)
        seed: Optional random seed for deterministic mixing

    Returns:
        clean_speech: 1D Tensor of clean/dereverberated speech [L]
        noisy_speech: 1D Tensor of mixed noisy speech [L]
    """
    rng = random.Random(seed) if seed is not None else random.Random()
    snr_levels = [-5.0, 0.0, 5.0, 10.0, 15.0, 20.0]

    # 1. Load clean speech [1, L]
    clean_wav = _prepare_audio_tensor(
        clean_audio, target_sr=sr, target_samples=segment_samples, rng=rng
    )
    L = clean_wav.shape[-1]

    # 2. Invariance augmentation (Biquad EQ)
    clean_wav = apply_clean_augmentations(clean_wav, rng=rng, sr=sr)

    # 3. Optional RIR
    rir_wav = None
    if rir_audio is not None:
        rir_wav = _prepare_audio_tensor(
            rir_audio, target_sr=sr, target_samples=16000, rng=rng
        )

    # 4. Noise audio (single or multiple)
    if isinstance(noise_audio, (list, tuple)):
        noise_mixture = torch.zeros_like(clean_wav)
        for n in noise_audio:
            noise_mixture += _prepare_audio_tensor(
                n, target_sr=sr, target_samples=L, rng=rng
            )
    else:
        noise_mixture = _prepare_audio_tensor(
            noise_audio, target_sr=sr, target_samples=L, rng=rng
        )

    # 5. Optional interfering speaker
    interf_wav = None
    if interf_audio is not None:
        interf_wav = _prepare_audio_tensor(
            interf_audio, target_sr=sr, target_samples=L, rng=rng
        )
        if sir_db is None:
            sir_db = rng.uniform(3.0, 10.0)

    # 6. Acoustic mixing
    target_snr = snr_db if snr_db is not None else rng.choice(snr_levels)
    noisy_wav, clean_target = snr_mix(
        clean_y=clean_wav,
        noise_y=noise_mixture,
        snr=target_snr,
        rir_wav=rir_wav,
        interf_wav=interf_wav,
        sir_db=sir_db,
        rng=rng,
        sr=sr,
    )

    # 7. Clipping distortion
    noisy_wav = apply_clipping_distortion(noisy_wav, rng=rng, p=0.25)

    return clean_target.squeeze(0), noisy_wav.squeeze(0)