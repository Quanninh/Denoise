import random
import shutil
import math
import glob

import torch
import torchaudio
import soundfile as sf
from torch.utils.data import Dataset


class DynamicMixingDataset(Dataset):
    def __init__(self, clean_dir, noise_dir, rir_dir, filterbank, segment_samples=48000, flag: bool = False):
        self.clean_files = sorted(glob.glob(f"{clean_dir}/**/*.wav", recursive=True))
        self.noise_files = sorted(glob.glob(f"{noise_dir}/**/*.wav", recursive=True))

        if rir_dir is not None:
            self.rir_files = sorted(glob.glob(f"{rir_dir}/**/*.wav", recursive=True))
        else:
            self.rir_files = []

        self.segment_samples = segment_samples
        self.filterbank = filterbank
        self.target_dB_FS = -25

        # Random volume variation (+/- 10dB) 
        # => +10 simulates a user who is shouting or holding a microphone very close to the mounth
        # => -10 simulates a user who is whispering, or using a smart speaker placed on a table across a room
        self.target_db_FS_floating_value = 10

        # 50 ms threshold for early reflections
        self.time_early = 0.05

        self.snr_levels = [-5.0, 0.0, 5.0, 10.0, 15.0, 20.0]
        self.flag = flag

    def __len__(self):
        return len(self.clean_files)

    def _load_and_crop(self, path, rng, target_sr=16000, target_samples=48000):
        # Read directly from the path!
        wav_np, sr = sf.read(path, dtype='float32')
        wav = torch.from_numpy(wav_np).float()
        
        if wav.ndim == 2:
            wav = wav.mean(dim=1)
            
        orig_length = int(target_samples * (sr / target_sr))
        
        # Crop first
        if wav.shape[-1] > orig_length:
            start = rng.randint(0, wav.shape[-1] - orig_length)
            wav = wav[start : start + orig_length]
        else:
            wav = torch.nn.functional.pad(wav, (0, orig_length - wav.shape[-1]))
            
        # Resample second
        if sr != target_sr:
            wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=target_sr)
            
        return wav.unsqueeze(0)

    def _tailor_dB_FS(self, wav, target_dB_FS, eps=1e-6):
        """Normalizes audio to a specific dBFS level"""
        rms = torch.sqrt(torch.mean(wav**2) + eps)
        scalar = 10 ** (target_dB_FS / 20) / rms
        wav = wav * scalar
        return wav, rms, scalar

    def _is_clipped(self, wav):
        """Check if audio is clipping"""
        return torch.max(torch.abs(wav)) > 0.99

    def _apply_rir_and_target(self, clean_y, rir_wav, sr=16000):
        """Split RIR into full reverb (input) and early reflections (target)"""
        T0 = int(self.time_early * sr)
        T1 = 480   # Smooth transition window
        len_rir = rir_wav.shape[-1]
        device = rir_wav.device

        # 1. Full Reverberation (What the microphone hear)
        clean_y_reverb = torchaudio.functional.fftconvolve(clean_y, rir_wav)
        clean_y_reverb = clean_y_reverb[:, :clean_y.shape[-1]]

        # 2. Early Reflections only (What the model should output)
        if len_rir > (T0 + T1):
            Rd = 200.0
            alpha = 0.4

            # Decay Component
            in_slope_decay = torch.arange(start=1, end=len_rir - T0 + 1, step=1, device=device, dtype=torch.float32)
            slope_decay = 10 ** ((-3.0 * in_slope_decay) / Rd)
            decay = torch.cat((torch.ones(T0, device=device), slope_decay), dim=0)

            # Attenuated Component (Cosine smoothing)
            in_slope_att = torch.arange(start=1, end=T1 + 1, step=1, device=device, dtype=torch.float32)
            # The cosine transition curve
            slope_att = (1 + alpha) / 2 + (1 - alpha) * torch.cos(torch.pi * in_slope_att / T1) / 2
            const = alpha * torch.ones(len_rir - T1 - T0, device=device)
            attenuated = torch.cat((torch.ones(T0, device=device), slope_att, const), dim=0)

            # Combine them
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

        clean_target = torchaudio.functional.fftconvolve(clean_y, rir_shorten)
        clean_target = clean_target[:, :clean_y.shape[-1]]

        return clean_y_reverb, clean_target

    def snr_mix(self, clean_y, noise_y, snr, rir_wav, rng, eps=1e-6, sr=16000):
        """Advanced mixing with rigorous dBFS normalization"""
        if rir_wav is not None:
            clean_y_reverb, clean_target = self._apply_rir_and_target(clean_y, rir_wav, sr)
        else:
            clean_y_reverb = clean_y
            clean_target = clean_y

        # Normalize noth to the exact same target dBFS to establish a baseline
        clean_y_reverb, clean_reverb_rms, _ = self._tailor_dB_FS(clean_y_reverb, self.target_dB_FS, eps)
        noise_y, noise_rms, _ = self._tailor_dB_FS(noise_y, self.target_dB_FS, eps)

        # Scale noise to match the requested SNR
        snr_scalar = clean_reverb_rms / (10 ** (snr / 20)) / (noise_rms + eps)
        noise_y = noise_y * snr_scalar
        noisy_y = clean_y_reverb + noise_y

        # Randomly select a final target RMS in dBFS (simulating different microphone gains)
        noisy_target_dB_FS = rng.randint(
            self.target_dB_FS - self.target_db_FS_floating_value,
            self.target_dB_FS + self.target_db_FS_floating_value
        )
        noisy_y, _, noisy_scalar = self._tailor_dB_FS(noisy_y, noisy_target_dB_FS, eps)

        # Apply the exact same final scalar to the target so the model learns the correct output volume
        clean_target = clean_target * noisy_scalar

        if self._is_clipped(noisy_y):
            noisy_y_scalar = torch.max(torch.abs(noisy_y)) / (0.99 - eps)
            noisy_y = noisy_y / noisy_y_scalar
            clean_target = clean_target / noisy_y_scalar

        return noisy_y, clean_target
    
    def __getitem__(self, idx):
        if self.flag:
            rng = random.Random(42 + idx)
        else:
            rng = random.Random()
        
        clean_wav = self._load_and_crop(self.clean_files[idx], rng, target_samples=self.segment_samples)

        # Apply RIR (Reverberation) 50% of the time
        rir_wav = None
        if len(self.rir_files) > 0:
            rir_idx = rng.randint(0, len(self.rir_files) - 1)
            rir_wav = self._load_and_crop(self.rir_files[rir_idx], rng, target_samples=16000)

        """Create complex noise mixture (up to 5 noise signals)"""
        noise_mixture = torch.zeros_like(clean_wav)
        num_noises = rng.randint(1, 5)

        for _ in range(num_noises):
            n_idx = rng.randint(0, len(self.noise_files) - 1)
            n_wav = self._load_and_crop(self.noise_files[n_idx], rng, target_samples=self.segment_samples)
            noise_mixture += n_wav

        """Advanced SNR Mixing and Dereverberation Targeting"""
        target_snr_db = rng.choice(self.snr_levels)
        noisy_wav, clean_target = self.snr_mix(clean_wav, noise_mixture, target_snr_db, rir_wav, rng)

        return {
            "noisy_wav": noisy_wav.squeeze(),    # Shape: [T]
            "clean_target": clean_target.squeeze() # Shape: [T]
        }