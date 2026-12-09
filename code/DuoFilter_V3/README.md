# DuoFilter

Ultra-Lightweight Subband Dilated-Recurrent Speech Enhancement and Dereverberation Architecture.

---

## 1. The Use of Each File

The codebase is organized into modular components covering neural network architecture, acoustic transforms, data generation, training, and evaluation:

* **`DuoFilter.py`**
  Implements the complete DuoFilter architecture. It integrates the psychoacoustic ERB front-end, Subband Feature Extraction (SFE), causal depthwise-separable encoder-decoder stages, the Asymmetric Dilated Convolutional Bottleneck (ADCB) with a causal temporal GRU, and Subband Magnitude Decoupled Masking (SM-DM) output synthesis.

* **`ERBFilterBank.py`**
  Implements the Equivalent Rectangular Bandwidth (ERB) filterbank based on the Glasberg & Moore psychoacoustic scale. Provides forward Band Merging (BM, mapping 257 linear STFT bins to 128 subbands) and inverse Band Splitting (BS, mapping 128 subbands back to 257 linear bins), along with differentiable STFT (`wav_to_stft` with `center=True, pad_mode="constant"` for causal streaming parity) and iSTFT (`stft_to_wav`) functions.

* **`Layer.py`**
  Contains low-level causal convolutional layers:
  - `CausalDepthwiseConv2d`: Depthwise 2D convolution with past temporal padding for zero lookahead, `BatchNorm2d`, and Mish activation.
  - `CausalDepthwiseConvTranspose2d`: Causal depthwise transposed 2D convolution with `BatchNorm2d` and Mish activation for frequency upsampling.
  - `PConv2d`: Pointwise (1x1) convolution with `BatchNorm2d` and Mish activation.
  - `get_groups`: Utility to compute valid group sizes for `GroupNorm` (retained for backward compatibility).

* **`EMANorm.py`**
  Implements `CausalEmaNorm`, a causal exponential moving average feature normalizer across the time dimension to stabilize recurrent and deep representations without leaking future frame statistics.

* **`loss.py`**
  Implements `MultiResolutionNormLoss`, combining:
  1. Asymmetric focal magnitude loss with inside-norm power compression ($c=0.3$) and frequency pre-emphasis $w(f)$.
  2. Inside-norm stabilized complex spectral loss.
  3. Multi-resolution waveform spectral loss across multiple FFT resolutions (256, 512, 1024).

* **`dataset_generator.py`**
  Defines `DynamicMixingDataset`, an on-the-fly speech synthesis and dynamic mixing pipeline. It combines clean speech, multi-noise mixtures (1 to 5 random noises), room impulse responses (RIRs) split into direct-path early reflections vs. late reverberation, continuous uniform SNR mixing ($-5$ dB to $+15$ dB), secondary interfering talkers, floating microphone gain, and anti-clipping headroom scaling.

* **`data_loader.py`**
  Implements:
  - `VirtualEpochSampler`: An infinite ring-buffer sampler that emits a precise target count of samples per epoch.
  - `get_dataloaders`: Factory function constructing training and deterministic validation `DataLoader` instances with pinned memory and persistent worker processes.

* **`train.py`**
  Implements `train_model`, the primary training execution engine. Manages mixed-precision (AMP) forward passes, gradient accumulation across micro-batches, gradient clipping, validation evaluation, learning rate scheduling, periodic checkpointing, best-model tracking, and audio hour budget termination.

* **`evaluate.py`**
  Implements `evaluate_model`, the validation loop utility that calculates the loss on validation DataLoaders during training using `MultiResolutionNormLoss`.

* **`eval_voicebank.py`**
  Standalone VoiceBank+DEMAND test set evaluation script and speech metrics suite:
  - Objective speech quality and intelligibility metrics: PESQ (Wideband), STOI, SI-SDR, CSIG, CBAK, and COVL.
  - Complexity profiling via `print_model_complexity` (trainable parameters and MACs per 1 second of 16 kHz audio).
  - `evaluate_vctk_demand`: Automated benchmark harness that runs full evaluation over clean and noisy paired test audio datasets.

* **`main.py`**
  The top-level training entry point. Configures audio and training hyperparameters, computes virtual epoch budget parameters, builds the model and loss function, initializes data loaders, and launches the training process.

* **`__init__.py`**
  Package initializer exposing public classes and helper functions for external imports.

* **`requirements.txt`**
  Lists external Python dependencies required for model execution, signal processing, and metric computation.

---

## 2. How to Run It

### Environment Setup

Install required Python packages:

```bash
pip install -r requirements.txt
pip install pesq pystoi thop
pip install https://github.com/schmiph2/pysepm/archive/master.zip
```

### Dataset Structure

Ensure training and validation audio directories contain 16 kHz `.wav` files:

```text
datasets/
├── clean_speech/
│   ├── train/
│   └── val/
├── noise/
│   ├── train/
│   └── val/
├── rir/
│   ├── train/
│   └── val/
└── voicebank_demand/
    ├── clean_testset_wav/
    └── noisy_testset_wav/
```

Configure directory paths in `main.py` or pass them directly to `get_dataloaders`.

### Training

To start training with default hyperparameters and the virtual epoch budget:

```bash
python main.py
```

Checkpoints will be saved periodically into the designated checkpoint directory:
- `epoch_{NNN}.ckpt`: Periodic virtual epoch snapshot containing model state, optimizer state, scheduler state, scaler state, global step, and cumulative audio hours.
- `best_model.ckpt`: Checkpoint corresponding to the lowest recorded validation loss.

### Resuming Training

#### Option A: Via Command Line (`main.py`)

You can resume training directly from any periodic checkpoint (`epoch_{NNN}.ckpt`) or `best_model.ckpt` by supplying the `--resume` flag:

```bash
# Resume from the best validation checkpoint
python main.py --resume /kaggle/working/checkpoints/best_model.ckpt

# Or resume from a specific virtual epoch snapshot
python main.py --resume /kaggle/working/checkpoints/epoch_015.ckpt
```

`main.py` will automatically:
1. Restore model weights (`model_state_dict`).
2. Restore optimizer momentum states (`optimizer_state_dict`).
3. Restore learning rate scheduler states (`scheduler_state_dict`).
4. Restore mixed-precision AMP GradScaler loss scales (`scaler_state_dict`).
5. Restore the global step cursor (`global_step`), cumulative audio hours (`cumulative_audio_hours`), current virtual epoch (`virtual_epoch`), and the true minimum validation loss (`best_val_loss`).

---

#### Option B: Programmatically in Python / Jupyter Notebook

To resume training inside custom scripts or interactive notebooks, load the checkpoint payload and pass the restoration variables into `train_model`:

```python
import torch
from code.DuoFilter import DuoFilter, MultiResolutionNormLoss, train_model, get_dataloaders

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint_path = "/kaggle/working/checkpoints/best_model.ckpt"

# 1. Initialize architecture, loss criterion, and optimizer
model = DuoFilter(beta=2.0, use_sm_dm=True).to(device)
criterion = MultiResolutionNormLoss().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, min_lr=1e-6)

# 2. Load Checkpoint and Restore States
ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

model.load_state_dict(ckpt["model_state_dict"])
optimizer.load_state_dict(ckpt["optimizer_state_dict"])
if ckpt.get("scheduler_state_dict"):
    scheduler.load_state_dict(ckpt["scheduler_state_dict"])

# 3. Resume Virtual Epoch Training Loop
history = train_model(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    optimizer=optimizer,
    scheduler=scheduler,
    criterion=criterion,
    total_virtual_epochs=47,
    checkpoint_dir="/kaggle/working/checkpoints",
    device=device,
    best_val_loss=ckpt.get("best_val_loss", float("inf")),
    start_virtual_epoch=ckpt.get("virtual_epoch", 0),
    initial_global_step=ckpt.get("global_step", 0),
    initial_audio_hours=ckpt.get("cumulative_audio_hours", 0.0),
    initial_scaler_state_dict=ckpt.get("scaler_state_dict"),
    target_audio_hours=10000.0
)
```

### Evaluation on VoiceBank+DEMAND

To evaluate a trained checkpoint on the standard VoiceBank+DEMAND test set:

```bash
python eval_voicebank.py
```

This will output:
1. Total trainable parameter count and GMACs per 1 second of 16 kHz audio.
2. Comparative results table:

| Metric | Noisy | Enhanced | Delta (Δ) |
| :--- | :--- | :--- | :--- |
| **PESQ** | 1.970 | *eval* | *gain* |
| **STOI** | 0.921 | *eval* | *gain* |
| **SI-SDR** | 8.42 dB | *eval* | *gain* |
| **CSIG** | 3.350 | *eval* | *gain* |
| **CBAK** | 2.440 | *eval* | *gain* |
| **COVL** | 2.630 | *eval* | *gain* |

---

## 3. Logic of the Virtual Epoch Approach

### Background and Motivation

In conventional deep learning pipelines, an "epoch" is defined as a single complete pass over a static dataset stored on disk. However, in modern dynamic speech enhancement pipelines:
- Every training sample is dynamically synthesized on the fly: clean speech files are randomly cropped, pitch/speed perturbed, combined with randomly chosen noise files at continuously sampled SNRs ($-5$ to $+15$ dB), convolved with room impulse responses, and augmented with random microphone gains.
- As a consequence, physical files on disk never produce the same training example twice. Tying epoch boundaries to the number of raw `.wav` files on disk is arbitrary and causes validation and checkpointing schedules to vary wildly depending solely on how many files were downloaded.

The **Virtual Epoch approach** decouples training progression from the raw file count and re-anchors it to an exact **cumulative audio exposure budget** (e.g. 10,000 hours of speech).

### The Ring-Buffer Sampler (`VirtualEpochSampler`)

To implement virtual epochs without loading the entire dataset into memory or resetting workers:
1. `VirtualEpochSampler` maintains an internal index pool representing all available physical clean files `[0, 1, ..., N - 1]`.
2. The index pool is randomly shuffled once at initialization using a fixed seed.
3. An internal cursor tracks the current position. When `iter(sampler)` is invoked, it yields exactly `samples_per_virtual_epoch` indices.
4. If the cursor exceeds the physical dataset size $N$, the index pool is reshuffled and the cursor wraps back to 0.
5. The cursor is persistent across virtual epochs, ensuring uniform data coverage without repeatedly restarting from index 0 at the start of each epoch.

### Mathematical Derivation (10,000-Hour Audio Budget)

The training hyperparameters and virtual epoch dimensions are mathematically derived as follows:

1. **Segment Duration**:
   $$\text{segment\_seconds} = \frac{48{,}000\text{ samples}}{16{,}000\text{ Hz}} = 3.0\text{ seconds}$$

2. **Effective Batch Size via Gradient Accumulation**:
   $$\text{effective\_batch\_size} = \text{physical\_batch\_size } (64) \times \text{grad\_accum\_steps } (4) = 256$$

3. **Audio Processed Per Optimizer Step**:
   $$\text{audio\_seconds\_per\_step} = 256 \times 3.0\text{ s} = 768.0\text{ s}$$
   $$\text{audio\_hours\_per\_step} = \frac{768.0}{3600} \approx 0.21333\text{ hours/step}$$

4. **Total Target Budget & Optimizer Steps**:
   $$\text{total\_audio\_seconds} = 10{,}000\text{ hours} \times 3600\text{ s/hour} = 36{,}000{,}000\text{ seconds}$$
   $$\text{total\_optimizer\_steps} = \left\lceil \frac{36{,}000{,}000}{768.0} \right\rceil = 46{,}875\text{ steps}$$

5. **Virtual Epoch Decomposition**:
   - Setting a fixed cadence of $\text{steps\_per\_virtual\_epoch} = 1{,}000\text{ optimizer steps}$:
   $$\text{samples\_per\_virtual\_epoch} = 1{,}000 \times 256 = 256{,}000\text{ samples}$$
   $$\text{micro\_batches\_per\_epoch} = \frac{256{,}000}{64} = 4{,}000\text{ micro-batches}$$
   $$\text{hours\_per\_virtual\_epoch} = 1{,}000 \times 0.21333\text{ h} \approx 213.33\text{ audio hours}$$
   $$\text{total\_virtual\_epochs} = \left\lceil \frac{46{,}875}{1{,}000} \right\rceil = 47\text{ virtual epochs}$$

### Key Operational Benefits

* **Predictable Cadence**: Validation loss calculation, learning rate adjustments (`ReduceLROnPlateau`), and checkpoint saving occur at consistent intervals (every 213.33 hours of audio exposure).
* **Reproducibility**: Training budgets can be compared across different dataset splits and disk sizes under identical total speech exposure.
* **Hardware Efficiency**: Gradient accumulation maintains an effective batch size of 256 on memory-constrained GPUs (such as 16 GB GPUs) with zero overhead.
