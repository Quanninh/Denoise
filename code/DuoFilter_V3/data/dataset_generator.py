import random
import shutil
import math
import glob
import os
from typing import Optional, Any, Tuple, Dict

import torch
import torchaudio
import torch.nn.functional as F
from torch import Tensor
import soundfile as sf
from torch.utils.data import Dataset

class DynamicMixingDataset(Dataset):
    """
    On-the-fly dynamic mixing dataset for speech enhancement and dereverberation.
    Faithfully incorporates augmentations & distortions:
    - Invariance: 2nd-order biquad EQ, continuous pitch/speed resampling
    - Distortions: Amplitude saturation/clipping on input only
    - Acoustic mixing: Multi-noise, colored noise, interfering talkers, RIR decay
    """
    def __init__(
        self,
        clean_dir: str,
        noise_dir: str,
        rir_dir: Optional[str] = None,
        filterbank: Optional[Any] = None,
        segment_samples: int = 48000,
        samples_per_virtual_epoch: Optional[int] = None,
        flag: bool = False,
    ):
        super().__init__()
        self.clean_files = sorted(glob.glob(f"{clean_dir}/**/*.wav", recursive=True))
        self.noise_files = sorted(glob.glob(f"{noise_dir}/**/*.wav", recursive=True))

        if rir_dir is not None and os.path.exists(rir_dir):
            self.rir_files = sorted(glob.glob(f"{rir_dir}/**/*.wav", recursive=True))
        else:
            self.rir_files = []

        self.segment_samples = segment_samples
        self.filterbank = filterbank
        self.flag = flag  
        self.samples_per_virtual_epoch = samples_per_virtual_epoch

        # Volume baseline & floating variation (+/- 10 dB -> -35 to -15 dBFS)
        self.target_dB_FS = -25.0
        self.target_dB_FS_floating_value = 10.0

        # 50 ms threshold for early reflections
        self.time_early = 0.05
        self.snr_levels = [-5.0, 0.0, 5.0, 10.0, 15.0, 20.0]

    def __len__(self) -> int:
        return len(self.clean_files)
    
    def _load_and_crop(
            self, path: str, rng: random.Random, target_sr: int = 16000, target_samples: int = 48000
        ) -> Tensor:
            """Reads audio, downmixes to mono, crops/pads to target length, and resamples."""
            wav_np, sr = sf.read(path, dtype='float32')
            wav = torch.from_numpy(wav_np).float()
    
            # Downmix to mono
            if wav.ndim == 2:
                wav = wav.mean(dim=1)
            
            orig_length = int(target_samples * (sr / target_sr))
            # Crop first at original sample rate
            if wav.shape[-1] > orig_length:
                start = rng.randint(0, wav.shape[-1] - orig_length)
                wav = wav[start : start + orig_length]
            else:
                wav = F.pad(wav, (0, orig_length - wav.shape[-1]))
            # Resample second
            if sr != target_sr:
                wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=target_sr)
            # Guarantee exact target_samples length
            if wav.shape[-1] > target_samples:
                wav = wav[..., :target_samples]
            elif wav.shape[-1] < target_samples:
                wav = F.pad(wav, (0, target_samples - wav.shape[-1]))
            return wav.unsqueeze(0)  # Shape: [1, L]
    
    def _load_rir(self, path: str, target_sr: int = 16000, target_samples: int = 16000) -> Tensor:
        """Loads RIR starting from sample 0 to preserve direct-path impulse response."""
        wav_np, sr = sf.read(path, dtype='float32')
        wav = torch.from_numpy(wav_np).float()
        if wav.ndim == 2:
            wav = wav.mean(dim=1)
        if sr != target_sr:
            wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=target_sr)
        if wav.shape[-1] > target_samples:
            wav = wav[..., :target_samples]
        elif wav.shape[-1] < target_samples:
            wav = F.pad(wav, (0, target_samples - wav.shape[-1]))
        return wav.unsqueeze(0)  # Shape: [1, L]
    
    def _tailor_dB_FS(self, wav: Tensor, target_dB_FS: float, eps: float = 1e-6) -> float:
        """Normalizes audio to a specific dBFS level."""
        rms = torch.sqrt(torch.mean(wav**2) + eps)
        scalar = float(10 ** (target_dB_FS / 20.0) / rms)
        return scalar

    def _apply_rir_and_target(self, clean_y: Tensor, rir_wav: Tensor, sr: int = 16000) -> Tuple[Tensor, Tensor]:
        """Splits RIR into full reverberation (input) and early reflections (target)."""
        T0 = int(self.time_early * sr)
        T1 = 480
        len_rir = rir_wav.shape[-1]
        device = rir_wav.device

        clean_y_reverb = torchaudio.functional.fftconvolve(clean_y, rir_wav)[:, :clean_y.shape[-1]]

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

        clean_target = torchaudio.functional.fftconvolve(clean_y, rir_shorten)[:, :clean_y.shape[-1]]
        return clean_y_reverb, clean_target

    def _apply_clean_augmentations(self, clean_wav: Tensor, rng: random.Random, sr: int = 16000) -> Tensor:
        """
        Invariance Augmentation: 2nd-order biquad EQ.
        Applied to clean speech and carried over to the target.
        """
        if rng.random() < 0.5:
            center_freq = rng.uniform(250, sr // 2 - 500)
            q = rng.uniform(0.7, 2.5)
            gain_db = rng.uniform(-6.0, 6.0)
            clean_wav = torchaudio.functional.equalizer_biquad(
                clean_wav, sample_rate=sr, center_freq=center_freq, gain=gain_db, Q=q
            )
        return clean_wav

    # def _generate_colored_noise(self, length: int, rng: random.Random) -> Tensor:
    #     """Synthesizes vectorized pink or brown noise without Python loops."""
    #     noise_type = rng.choice(["pink", "brown"])
    #     white = torch.randn(1, length)

    #     if noise_type == "brown":
    #         # Leaky integrator: H(z) = 0.1 / (1 - 0.99 z^-1)
    #         brown = torchaudio.functional.biquad(white, 0.1, 0.0, 0.0, 1.0, -0.99, 0.0)
    #         return brown / (torch.max(torch.abs(brown)) + 1e-7)
    #     else:
    #         # Pink noise filter approximation
    #         b0, b1, b2 = 0.049922, -0.095993, 0.050612
    #         a1, a2 = -1.494779, 0.499850
    #         pink = torchaudio.functional.biquad(white, b0, b1, b2, 1.0, a1, a2)
    #         return pink / (torch.max(torch.abs(pink)) + 1e-7)

    def _apply_clipping_distortion(self, noisy_wav: Tensor, rng: random.Random, p: float = 0.25) -> Tensor:
        """
        Distortion Transform: Applied ONLY to the model input.
        """
        if rng.random() < p:
            peak = torch.max(torch.abs(noisy_wav)) + 1e-7
            theta = rng.uniform(0.5, 0.85) * peak
            clipped_wav = torch.clamp(noisy_wav, -theta, theta)
            return clipped_wav / (theta / peak)
        
        return noisy_wav

    def snr_mix(
        self,
        clean_y: Tensor,
        noise_y: Tensor,
        snr: float,
        rir_wav: Optional[Tensor],
        interf_wav: Optional[Tensor],
        sir_db: Optional[float],
        rng: random.Random,
        eps: float = 1e-6,
        sr: int = 16000,
    ) -> Tuple[Tensor, Tensor]:
        """
        Modular acoustic mixing:
        1. RIR early/late split
        2. Speech & noise level alignment to -25 dBFS baseline
        3. Background noise addition via SNR
        4. Secondary speaker addition via SIR (isolated from noise normalization)
        5. Floating microphone gain simulation
        6. Safety ceiling scaling
        """
        # 1. Reverberation split
        if rir_wav is not None:
            clean_y_reverb, clean_target = self._apply_rir_and_target(clean_y, rir_wav, sr)
        else:
            clean_y_reverb = clean_y
            clean_target = clean_y

        speech_rms = torch.sqrt(torch.mean(clean_y_reverb**2) + eps)

        # 2. Scale background noise to exact SNR relative to speech
        noise_scalar = self._tailor_dB_FS(noise_y, -snr, eps)
        noise_scalar = speech_rms * noise_scalar
        noisy_y = clean_y_reverb + (noise_y * noise_scalar)

        # 3. Correctly inject interfering talker at exact SIR (target vs interferer)
        if interf_wav is not None and sir_db is not None:
            interf_scalar = self._tailor_dB_FS(interf_wav, -sir_db, eps)
            interf_scalar = speech_rms * interf_scalar
            noisy_y = noisy_y + (interf_wav * interf_scalar)

        # 4 . Floating microphone gain (+/- 10 dB)
        target_dB_FS = rng.uniform(
            self.target_dB_FS - self.target_dB_FS_floating_value,
            self.target_dB_FS + self.target_dB_FS_floating_value,
        )

        final_gain = self._tailor_dB_FS(noisy_y, target_dB_FS, eps)

        # 6. Linear headroom protection to prevent accidental DAC wrap-around
        max_val = torch.max(torch.abs(noisy_y)) * final_gain
        if max_val > 0.95:
            scale = 0.95 / (max_val + eps)
            final_gain = final_gain * scale

        noisy_y = noisy_y * final_gain
        clean_target = clean_target * final_gain

        return noisy_y, clean_target
    
    def __getitem__(self, idx: int) -> Dict[str, Tensor]:
        if self.flag:
            rng = random.Random(42 + idx)
        else:
            rng = random.Random()

        # 1. Load clean speech (with speed/pitch perturbation applied before cropping)
        clean_wav = self._load_and_crop(
            self.clean_files[idx], rng, target_samples=self.segment_samples
        )

        # 2. Invariance augmentation (EQ biquad)
        clean_wav = self._apply_clean_augmentations(clean_wav, rng)

        # 3. RIR (50% probability)
        rir_wav = None
        if len(self.rir_files) > 0 and rng.random() < 0.5:
            rir_idx = rng.randint(0, len(self.rir_files) - 1)
            rir_wav = self._load_rir(self.rir_files[rir_idx], target_samples=16000)

        # 4. Noise mixture (1 to 5 noises)
        noise_mixture = torch.zeros_like(clean_wav)
        num_noises = rng.randint(1, 5)
        for _ in range(num_noises):
            n_idx = rng.randint(0, len(self.noise_files) - 1)
            n_wav = self._load_and_crop(self.noise_files[n_idx], rng, target_samples=self.segment_samples)
            noise_mixture += n_wav

        # 5. Secondary interfering talker (SIR 3 to 10 dB)
        interf_wav = None
        sir_db = None
        if rng.random() < 0.5:
            interf_idx = rng.randint(0, len(self.clean_files) - 1)
            if interf_idx != idx:
                interf_wav = self._load_and_crop(self.clean_files[interf_idx], rng, target_samples=self.segment_samples)
                sir_db = rng.uniform(3.0, 10.0)

        # 6. SNR & SIR acoustic mixing
        # target_snr_db = rng.choice(self.snr_levels)
        target_snr_db = rng.uniform(-5.0, 15.0)
        noisy_wav, clean_target = self.snr_mix(
            clean_wav, noise_mixture, target_snr_db, rir_wav, interf_wav, sir_db, rng
        )

        # 7. Distortion (Clipping applied strictly to input)
        noisy_wav = self._apply_clipping_distortion(noisy_wav, rng, p=0.25)

        return {
            "noisy_wav": noisy_wav.squeeze(0),
            "clean_target": clean_target.squeeze(0),
        }