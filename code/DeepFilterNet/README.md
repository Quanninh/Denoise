# DualFilter / DeepFilterNet: Stage 1 ERB Enhancement Engine

A clean, modular PyTorch implementation of **DeepFilterNet Stage 1 (ERB Perceptual Envelope Filtering)** designed for real-time, low-latency, and computationally efficient speech enhancement and dereverberation.

---

## 📑 Table of Contents
- [Overview](#overview)
- [Directory Structure](#directory-structure)
- [Kaggle Dataset Sources](#kaggle-dataset-sources)
- [Environment Setup & Installation](#environment-setup--installation)
  - [1. Install Anaconda / Miniconda](#1-install-anaconda--miniconda)
  - [2. Create a Python $\ge 3.9$ Environment](#2-create-a-python--39-environment)
  - [3. Install Dependencies from `requirements.txt`](#3-install-dependencies-from-requirementstxt)
- [How to Run the Code](#how-to-run-the-code)
  - [Option 1: Python Modular Scripts (Local / Server)](#option-1-python-modular-scripts-local--server)
    - [A. Audio Enhancement (Inference)](#a-audio-enhancement-inference)
    - [B. Model Training](#b-model-training)
    - [C. Objective Metric Evaluation (PESQ, STOI, SI-SDR)](#c-objective-metric-evaluation-pesq-stoi-si-sdr)
  - [Option 2: Interactive Notebook via `model.ipynb` (Kaggle / Colab)](#option-2-interactive-notebook-via-modelipynb-kaggle--colab)
- [Module Breakdown](#module-breakdown)
  - [1. Digital Signal Processing (`dsp.py`)](#1-digital-signal-processing-dsppy)
  - [2. Dynamic Data Generator (`dataset_generator.py`)](#2-dynamic-data-generator-dataset_generatorpy)
  - [3. Loss Functions & Objectives (`loss.py`)](#3-loss-functions--objectives-losspy)
  - [4. Neural Network Architecture (`model/`)](#4-neural-network-architecture-model)
- [Acoustic & DSP Foundations](#acoustic--dsp-foundations)
- [Benchmark Results (VoiceBank + DEMAND)](#benchmark-results-voicebank--demand)
- [Pretrained Checkpoints](#pretrained-checkpoints)
- [References](#references)

---

## Overview

Speech enhancement on embedded hardware and edge devices requires high audio fidelity under strict memory and computational constraints. **DeepFilterNet Stage 1** solves broadband noise suppression by mapping audio into human auditory Equivalent Rectangular Bandwidth (**ERB**) bands and learning smooth, real-valued spectral gain masks.

### Key Highlights
- **Ultra-Low Complexity:** Only **0.68M parameters** and **0.17 GMACs/s** (170 MMACs/s), easily deployable on mobile DSPs and microcontrollers.
- **Auditory-Matched Resolution:** 32 ERB frequency bands matching human cochlear frequency selectivity.
- **Causal & Low-Latency:** Asymmetric separable convolutions with bounded lookahead ($\le 2$ frames, $< 16\text{ ms}$).
- **High Perceptual Naturalness:** Achieves high speech preservation (**CSIG = 3.499**, **COVL = 2.783**), completely eliminating musical noise and phase artifacts.

---

## Directory Structure

```text
code/
├── README.md                  # This documentation
├── requirements.txt           # Python dependencies
├── dsp.py                     # STFT, iSTFT, ERB filterbanks, and spectral synthesis
├── dataset_generator.py       # On-the-fly multi-noise mixing & RIR dereverberation dataset
├── loss.py                    # Multi-objective loss suite (Spectral, IAM ERB mask, Multi-Res)
├── model.ipynb                # Full implementation
├── checkpoint/
│   └── epoch_022.ckpt         # Pretrained model checkpoint (22 epochs)
└── model/
    ├── DeepFilterNetDNN.py    # Top-level Stage 1 PyTorch Module (Encoder + Decoder)
    ├── ERBEncoder.py          # Separable Conv2D downsampler + Grouped GRU bottleneck
    ├── ERBDecoder.py          # Separable Transpose Conv2D upsampler + skip connections
    └── Layer.py               # Custom layers (SeparableConv2d, GroupedGRU, ChannelShuffle)
```

---

## Kaggle Dataset Sources

All datasets used for training and benchmarking in this project are hosted on Kaggle under user **`quanninhhoang`**. If you are running on Kaggle or downloading via the Kaggle API, use these exact dataset identifiers:

| Dataset | Kaggle Handle / Identifier | In-Notebook Mounting Path | Description |
|:---|:---|:---|:---|
| **Clean Speech** | `quanninhhoang/dns-cleanspeech-dataset` | `/kaggle/input/datasets/quanninhhoang/dns-cleanspeech-dataset` | Full-band clean speech recordings split into `train/`, `val/`, and `test/` |
| **Noise Corpus** | `quanninhhoang/dns-noise-dataset` | `/kaggle/input/datasets/quanninhhoang/dns-noise-dataset` | Diverse noise types (babble, traffic, office, etc.) in `train/`, `val/`, `test/` |
| **Impulse Responses (RIR)** | `quanninhhoang/dns-impulse-dataset` | `/kaggle/input/datasets/quanninhhoang/dns-impulse-dataset` | Simulated & real room impulse responses split into `train/` and `val/` |
| **VoiceBank + DEMAND Test** | `quanninhhoang/voicebank-demand` | `/kaggle/input/datasets/quanninhhoang/voicebank-demand` | Official test set containing `clean_testset_wav/` and `noisy_testset_wav/` |


### How to Add Datasets in Kaggle:
1. In your Kaggle notebook, click **+ Add Input** in the top-right sidebar.
2. Search for `quanninhhoang` (or paste the dataset slug, e.g., `quanninhhoang/dns-cleanspeech-dataset`).
3. Click **Add** to attach each dataset directly into `/kaggle/input/...`.

### Downloading Locally via Kaggle CLI:
```bash
kaggle datasets download -d quanninhhoang/dns-cleanspeech-dataset --unzip -p data/clean
kaggle datasets download -d quanninhhoang/dns-noise-dataset --unzip -p data/noise
kaggle datasets download -d quanninhhoang/dns-impulse-dataset --unzip -p data/rir
kaggle datasets download -d quanninhhoang/voicebank-demand --unzip -p data/voicebank
```

---

## Environment Setup & Installation

### 1. Install Anaconda / Miniconda
If Conda is not installed:
- **macOS / Linux:** Download and install [Miniconda](https://docs.conda.io/en/latest/miniconda.html).
- **Windows:** Download the [Miniconda Windows Installer](https://docs.conda.io/en/latest/miniconda.html).

Verify installation:
```bash
conda --version
```

---

### 2. Create a Python $\ge 3.9$ Environment
We recommend **Python 3.10** for optimal compatibility with PyTorch, torchaudio, and metric libraries:

```bash
# 1. Create a new isolated environment named 'deepfilter'
conda create -n deepfilter python=3.10 -y

# 2. Activate the environment
conda activate deepfilter
```

*(To exit the environment: `conda deactivate`)*

---

### 3. Install Dependencies from `requirements.txt`

Navigate to the `code/` directory:
```bash
cd code/
```

#### A. Install PyTorch
- **For GPU (CUDA 12.1 - Recommended for Training):**
  ```bash
  pip install torch>=2.0.0 torchaudio>=2.0.0 --index-url https://download.pytorch.org/whl/cu121
  ```
- **For macOS (Apple Silicon / MPS) or CPU-only:**
  ```bash
  pip install torch>=2.0.0 torchaudio>=2.0.0
  ```

#### B. Install Remaining Dependencies
```bash
pip install -r requirements.txt
```

#### C. Verify the Installation
```bash
python -c "import torch, torchaudio, soundfile, pesq, pystoi; print('All libraries imported successfully! CUDA available:', torch.cuda.is_available())"
```

---

## How to Run the Code

### Option 1: Python Modular Scripts (Local / Server)

#### A. Audio Enhancement (Inference)
Denoise an audio file using the pretrained checkpoint `checkpoint/epoch_022.ckpt`:

```python
import torch
import soundfile as sf
from dsp import load_mono, stft_magnitude, spec_to_wav, make_erb_filterbank, erb_synthesis_matrix, apply_erb_gains
from model.DeepFilterNetDNN import DeepFilterNetDNN

# 1. Select device
device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

# 2. Initialize DSP Filterbank & Synthesis Matrix
filterbank = make_erb_filterbank(sample_rate=16000, n_fft=512, erb_bins=32).to(device)
synthesis_matrix = erb_synthesis_matrix(filterbank).to(device)

# 3. Load Model & Pretrained Checkpoint
model = DeepFilterNetDNN(erb_bins=32, channels=64, hidden_size=512, groups=8).to(device)
checkpoint = torch.load("checkpoint/epoch_022.ckpt", map_location=device, weights_only=False)
state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
model.load_state_dict(state_dict)
model.eval()

# 4. Load & Process Audio (16 kHz mono)
input_path = "path/to/noisy.wav"
noisy_wav, sr = load_mono(input_path, target_sr=16000)
noisy_wav = noisy_wav.unsqueeze(0).to(device)  # Shape: [1, T_samples]

with torch.no_grad():
    # STFT -> [1, T, F]
    spec = stft_magnitude(noisy_wav, device=device)
    
    # Compute ERB energy features: [1, 1, T, 32]
    power = spec.abs().square()
    erb_feat = (power @ filterbank.T).unsqueeze(1)
    
    # Model Forward Pass -> Predicted Gains [1, 1, T, 32]
    erb_gains = model(erb_feat)
    
    # Synthesize Enhanced Spectrogram & Waveform
    enh_spec = apply_erb_gains(spec, erb_gains, synthesis_matrix)
    enh_wav = spec_to_wav(enh_spec)  # Shape: [1, T_samples]

# 5. Save Enhanced Audio
output_path = "enhanced.wav"
sf.write(output_path, enh_wav.squeeze().cpu().numpy(), 16000)
print(f"Enhanced audio saved to {output_path}")
```

---

#### B. Model Training
Train Stage 1 on your clean speech and noise directories:

```python
import torch
from torch.utils.data import DataLoader
from dsp import make_erb_filterbank, stft_magnitude, erb_synthesis_matrix, apply_erb_gains
from dataset_generator import DynamicMixingDataset
from loss import CombinedLoss
from model.DeepFilterNetDNN import DeepFilterNetDNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Filterbank & Matrices
filterbank = make_erb_filterbank(sample_rate=16000, n_fft=512, erb_bins=32).to(device)
synthesis_matrix = erb_synthesis_matrix(filterbank).to(device)

# 2. Dataset & Loader
dataset = DynamicMixingDataset(
    clean_dir="data/clean",
    noise_dir="data/noise",
    rir_dir="data/rir",       # Optional RIR directory
    filterbank=filterbank.cpu(),
    segment_samples=48000,    # 3-second segments
)
train_loader = DataLoader(dataset, batch_size=16, shuffle=True, drop_last=True, num_workers=4)

# 3. Model, Loss, Optimizer
model = DeepFilterNetDNN(erb_bins=32, channels=64, hidden_size=512, groups=8).to(device)
criterion = CombinedLoss(filterbank=filterbank, lambda_mask=0.5, lambda_stage1=1.0, lambda_mrsl=0.2).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

# 4. Training Loop
model.train()
for epoch in range(1, 26):
    total_loss = 0.0
    for batch in train_loader:
        noisy_wav = batch["noisy_wav"].to(device)
        clean_target = batch["clean_target"].to(device)

        # STFT
        input_spec = stft_magnitude(noisy_wav, device=device)
        target_spec = stft_magnitude(clean_target, device=device)

        # ERB Features
        power = input_spec.abs().square()
        erb_feat = (power @ filterbank.T).unsqueeze(1)

        # Forward
        optimizer.zero_grad(set_to_none=True)
        pred_gains = model(erb_feat)
        stage1_spec = apply_erb_gains(input_spec, pred_gains, synthesis_matrix)

        # Backward & Step
        loss = criterion(stage1_spec, target_spec, input_spec, pred_gains)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    scheduler.step(avg_loss)
    print(f"Epoch {epoch:02d} | Loss: {avg_loss:.6f}")

    # Save Checkpoint
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }, f"checkpoint/epoch_{epoch:03d}.ckpt")
```

---

#### C. Objective Metric Evaluation (PESQ, STOI, SI-SDR)
Compute standard objective scores on enhanced audio against the clean reference:

```python
import numpy as np
from pesq import pesq
import pystoi

def compute_metrics(clean_wav: np.ndarray, deg_wav: np.ndarray, sr: int = 16000):
    min_len = min(len(clean_wav), len(deg_wav))
    c, d = clean_wav[:min_len], deg_wav[:min_len]

    # STOI
    stoi_score = pystoi.stoi(c, d, sr, extended=False)

    # PESQ Wideband (1.0 - 4.5)
    c_clip = np.clip(c.astype(np.float32), -1.0, 1.0)
    d_clip = np.clip(d.astype(np.float32), -1.0, 1.0)
    pesq_score = pesq(sr, c_clip, d_clip, "wb")

    # SI-SDR (Scale-Invariant Signal-to-Distortion Ratio)
    ref = c - np.mean(c)
    est = d - np.mean(d)
    alpha = np.sum(est * ref) / (np.sum(ref ** 2) + 1e-8)
    e_target = alpha * ref
    e_res = est - e_target
    sisdr_score = 10 * np.log10((np.sum(e_target ** 2) + 1e-8) / (np.sum(e_res ** 2) + 1e-8))

    return {"PESQ": pesq_score, "STOI": stoi_score, "SI-SDR": sisdr_score}
```

---

### Option 2: Interactive Notebook via `model.ipynb` (Kaggle / Colab)

If you prefer an interactive workflow with live loss plots and in-browser audio playback, use **`model.ipynb`** in the root workspace.

#### Step-by-Step Kaggle Workflow:
1. **Upload Notebook:** Open Kaggle $\to$ *Create* $\to$ *New Notebook* $\to$ *File* $\to$ *Import Notebook* $\to$ upload `model.ipynb`.
2. **Attach Datasets:** In the right sidebar, click **Add Input** and attach the datasets listed in the [Kaggle Dataset Sources](#kaggle-dataset-sources) table:
   - `quanninhhoang/dns-cleanspeech-dataset`
   - `quanninhhoang/dns-noise-dataset`
   - `quanninhhoang/dns-impulse-dataset`
   - `quanninhhoang/voicebank-demand`
   - `quanninhhoang/checkpoint`
3. **Turn On GPU & Internet:**
   - In the sidebar, set **Accelerator** to **GPU P100** or **GPU T4 x2**.
   - Ensure **Internet** is toggled **ON** (needed for `pip install pesq pystoi`).
4. **Run Cells Sequentially:**
   - **Cell 0–2 (Setup):** Installs `pesq`, `pystoi`, `soundfile`, and `pysepm`.
   - **Cell 33–36 (Signal Processing):** Defines STFT, iSTFT, and the 32 ERB band filterbank matrices.
   - **Cell 40–43 (Loss Suite):** Initializes `EnhancedSpectralLoss`, `ERBMaskLoss`, and `MultiResMagnitudeLoss`.
   - **Cell 47–49 (Model Architecture):** Instantiates `ERBEncoder`, `ERBDecoder`, and top-level `DeepFilterNetDNN`.
   - **Cell 60–64 (Dataloader):** Sets up `DynamicMixingDataset` reading directly from `/kaggle/input/...`.
   - **Cell 79 (Training Loop):** Executes `train_model(...)` with real-time epoch timers and saves checkpoints to `/kaggle/working/erb_checkpoints/`.
   - **Cell 97–103 (VoiceBank Evaluation):** Evaluates the model on the official VoiceBank+DEMAND test set, generating comparative tables for PESQ, STOI, and SI-SDR.
   - **Cell 94 (Audio Listening):** Play enhanced speech directly in the notebook using `IPython.display.Audio`.

---

## Module Breakdown

### 1. Digital Signal Processing (`dsp.py`)
- **`load_mono(path, target_sr=16000)`**: Loads mono/stereo audio, averages channels to mono, and resamples to 16 kHz.
- **`stft_magnitude(wav, device, ...)`**: Computes complex STFT spectrogram of shape `[B, T, F]` ($N_{\text{fft}}=512$, $H=128$, $f_s=16\text{ kHz}$).
- **`spec_to_wav(spec, ...)`**: Transposes and synthesizes complex spectrogram back to time-domain waveform using `torch.istft`.
- **`make_erb_filterbank(sample_rate, n_fft, erb_bins, ...)`**: Constructs a triangular auditory filterbank matrix $\mathbf{\Psi} \in \mathbb{R}^{E \times F}$ across the ERB scale.
- **`erb_synthesis_matrix(filterbank, eps=1e-8)`**: Computes energy-normalized synthesis matrix $\mathbf{\Phi} \in \mathbb{R}^{F \times E}$ to map ERB gains back into linear FFT frequency bins:
  $$\mathbf{\Phi} = \frac{\mathbf{\Psi}^T}{\sum_e \mathbf{\Psi}_{e, f} + \epsilon}$$
- **`apply_erb_gains(input_spec, gains, synthesis_matrix)`**: Interpolates predicted ERB gains `[B, 1, T, E]` to full linear spectrum `[B, T, F]` and applies spectral masking:
  $$Y(t, f) = X(t, f) \odot \left( \mathbf{G}_{\text{erb}}(t) \cdot \mathbf{\Phi}^T \right)$$

---

### 2. Dynamic Data Generator (`dataset_generator.py`)
Implements `DynamicMixingDataset` to synthesize diverse acoustic conditions on-the-fly:
- **Multi-Source Noise Mixing:** Randomly samples and accumulates 1 to 5 independent noise sources per utterance.
- **Wide SNR Distribution:** Samples SNR from $\{-5.0, 0.0, 5.0, 10.0, 20.0, 40.0\}\text{ dB}$.
- **RIR Acoustic Decomposition (Dereverberation Target):** Splits Room Impulse Responses (RIRs) into early reflections ($\le 50\text{ ms}$) and late reverberation ($> 50\text{ ms}$, decay slope $\alpha = 0.4, R_d = 200$). The target waveform $s(t)$ contains only direct sound and early reflections.
- **Dynamic dBFS Normalization:** Standardizes base level to $-25\text{ dBFS}$ with random variations of $\pm 10\text{ dBFS}$ and applies clipping guards.

---

### 3. Loss Functions & Objectives (`loss.py`)
- **`EnhancedSpectralLoss`**: Magnitude loss with power compression ($\gamma = 0.3$) and asymmetric underestimation penalty ($w = 2.0$ when $|Y| < |S|$) to prevent consonant clipping.
- **`ERBMaskLoss`**: Supervises predicted ERB gains against the Ideal Amplitude Mask:
  $$M_{\text{IAM}}(t, e) = \min\left(1.0, \sqrt{\frac{P_S(t, e)}{P_X(t, e) + \epsilon}}\right)$$
  Penalized with $L_2 + 10 \cdot L_4$ norm for fast, outlier-free convergence.
- **`MultiResMagnitudeLoss`**: Evaluates synthesized time-domain waveforms across multiple STFT resolutions ($N_{\text{fft}} \in \{256, 512, 1024\}$).
- **`CombinedLoss`**: Composite loss:
  $$\mathcal{L}_{\text{total}} = 0.5 \cdot \mathcal{L}_{\text{mask}} + 1.0 \cdot \mathcal{L}_{\text{spec}} + 0.2 \cdot \mathcal{L}_{\text{mrsl}}$$

---

### 4. Neural Network Architecture (`model/`)

```
                 ERB Features [B, 1, T, 32]
                             │
                             ▼
                 ┌───────────────────────┐
                 │  SeparableConv2d (x0) │ ──┐
                 └───────────┬───────────┘   │
                             ▼               │
                 ┌───────────────────────┐   │
                 │  SeparableConv2d (x1) │ ──┼──┐
                 └───────────┬───────────┘   │  │
                             ▼               │  │
                 ┌───────────────────────┐   │  │
                 │  SeparableConv2d (x2) │ ──┼──┼──┐
                 └───────────┬───────────┘   │  │  │
                             ▼               │  │  │ Skip
                 ┌───────────────────────┐   │  │  │ Connections
                 │  SeparableConv2d (x3) │ ──┼──┼──┼──┐
                 └───────────┬───────────┘   │  │  │  │
                             ▼               │  │  │  │
                 ┌───────────────────────┐   │  │  │  │
                 │ GroupedLinear (g=8)   │   │  │  │  │
                 └───────────┬───────────┘   │  │  │  │
                             ▼               │  │  │  │
                 ┌───────────────────────┐   │  │  │  │
                 │ GroupedGRUStack (L=3) │   │  │  │  │
                 └───────────┬───────────┘   │  │  │  │
                             ▼               │  │  │  │
                 ┌───────────────────────┐   │  │  │  │
                 │ GroupedLinear Bottlen.│   │  │  │  │
                 └───────────┬───────────┘   │  │  │  │
                             ▼               │  │  │  │
                     + PConv(x3) ◄───────────┘  │  │  │
                             ▼                  │  │  │
                 ┌───────────────────────┐      │  │  │
                 │  SeparableTConv2d     │      │  │  │
                 └───────────┬───────────┘      │  │  │
                             ▼                  │  │  │
                     + PConv(x2) ◄──────────────┘  │  │
                             ▼                     │  │
                 ┌───────────────────────┐         │  │
                 │  SeparableTConv2d     │         │  │
                 └───────────┬───────────┘         │  │
                             ▼                     │  │
                     + PConv(x1) ◄─────────────────┘  │
                             ▼                        │
                 ┌───────────────────────┐            │
                 │  SeparableTConv2d     │            │
                 └───────────┬───────────┘            │
                             ▼                        │
                     + PConv(x0) ◄────────────────────┘
                             ▼
                 ┌───────────────────────┐
                 │  Final Conv (No Norm) │
                 └───────────┬───────────┘
                             ▼
                 ┌───────────────────────┐
                 │   Sigmoid Activation  │
                 └───────────┬───────────┘
                             ▼
                 ERB Gains [B, 1, T, 32] ∈ [0, 1]
```

- **Separable Convolutions:** Depthwise ($3 \times 2$) + pointwise ($1 \times 1$) reduces compute by $> 75\%$.
- **Grouped GRU & Linear (`groups=8`):** Slices 512 hidden channels into 8 sub-vectors with `channel_shuffle`, reducing recurrent compute by $8\times$.
- **Unbounded Linear Logits before Sigmoid:** Final projection convolution uses `use_norm=False, act=None`, feeding directly into `nn.Sigmoid()` to avoid the ReLU $\ge 0.5$ gain trap.

---

## Acoustic & DSP Foundations

| Parameter | Value | Rationale |
|:---|:---|:---|
| **Sampling Rate ($f_s$)** | 16,000 Hz | Standard wideband telephony & speech recognition |
| **STFT Window Size ($N_{\text{fft}}$)** | 512 (32 ms) | Balances time and harmonic resolution |
| **Hop Length ($H$)** | 128 (8 ms) | 75% overlap, smooth frame transitions |
| **Window Function** | Periodic Hann | Minimal spectral leakage |
| **ERB Bands ($E$)** | 32 | Follows human auditory filter width |
| **Algorithmic Lookahead** | 2 frames (16 ms) | Real-time interactive communication capable |

### ERB Band Equations
$$\text{ERB}(f) = 21.4 \cdot \log_{10}(1.0 + 0.00437 \cdot f)$$
$$f(\text{ERB}) = \frac{10^{\frac{\text{ERB}}{21.4}} - 1.0}{0.00437}$$

---

## Benchmark Results (VoiceBank + DEMAND)

Evaluation on the standard **VoiceBank + DEMAND** test set:

| Model Configuration | Params (M) | MACs (G) | PESQ (WB) | STOI | SI-SDR (dB) | CSIG | CBAK | COVL |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Noisy Baseline** | — | — | 1.974 | 0.921 | 8.45 | 3.359 | 2.445 | 2.640 |
| **DeepFilterNet (Full: Stage 1 + 2)** | 2.30 | 0.41 | **2.349** | **0.930** | **15.91** | 3.192 | **3.013** | 2.754 |
| **DeepFilterNet (Stage 1 ERB Only)** | **0.68** | **0.17** | 2.109 | 0.911 | 9.39 | **3.499**  | 2.433 | **2.783**  |

---

## Pretrained Checkpoints

- **`code/checkpoint/epoch_022.ckpt`**:
  - Checkpoint at epoch 22.
  - Trained on DNS Challenge 4 clean & noise corpora with synthetic dynamic SNR mixing and early-reflection RIR dereverberation targets.
  - Reproduces the benchmark metrics reported above.

---

## References

1. **DeepFilterNet**: *H. Schröter, A. Rosenkranz, A. Maier et al., "DeepFilterNet: A Low Complexity Speech Enhancement Framework for Full-Band Audio using Deep Filtering"*, ICASSP 2022.
2. **DeepFilterNet2**: *H. Schröter et al., "DeepFilterNet2: Towards Real-Time Speech Enhancement on Embedded Devices for Full-Band Audio"*, IEEE/ACM TASLP 2023.
3. **VoiceBank + DEMAND Dataset**: *C. Valentini-Botinhao et al., "Investigating RNN-based speech enhancement methods for noise-robust Text-to-Speech"*, SSW 2016.
