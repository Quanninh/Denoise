# DeepFilterNet2: Data Augmentation & Distortion Simulation Guide

This technical reference documents the on-the-fly audio augmentation and distortion modeling pipeline introduced in **DeepFilterNet2** (*Schröter et al., 2022*). It covers physical motivation, digital signal processing (DSP) foundations, mathematical formulations, and implementation patterns for PyTorch training pipelines.

---

## 1. Architectural Paradigm: Augmentations vs. Distortions

In conventional speech enhancement (SE), models are trained by merely superimposing background noise on clean speech. DeepFilterNet2 bifurcates data preparation into two conceptually distinct transformations:

```mermaid
flowchart TD
    subgraph S["Source Audio"]
        CleanSpeech["Clean Speech s(t)"]
        NoisePool["Noise Pool n(t)"]
        RIRPool["RIR Database h(t)"]
    end

    subgraph A["Augmentations (Invariance Training)"]
        direction TB
        Biquad["2nd-Order Biquad Filter"]
        EQ["Parametric Equalizer"]
        Resample["Pitch / Speed Resampling"]
        Gain["Level Normalization & Floating dBFS"]
    end

    subgraph D["Distortions (Restoration Tasks)"]
        direction TB
        RIRDecay["Reverberation Tail (Late Reverb)"]
        Clipping["Amplitude Saturation / Clipping"]
    end

    CleanSpeech --> A
    A -->|"Filtered Speech s'(t)"| GroundTruth["Ground Truth Target y(t)"]
    A -->|"Filtered Speech s'(t)"| D
    
    NoisePool --> NoiseAug["Colored Noise / Interfering Talkers"]
    NoiseAug --> NoiseSum["Mixed Noise n'(t)"]

    D -->|"Distorted Speech s_dist(t)"| Mixer["Acoustic Summation"]
    NoiseSum --> Mixer
    Mixer -->|"Noisy Input x(t)"| ModelInput["Model Input x(t)"]

    classDef source fill:#f9f9f9,stroke:#333,stroke-width:1px;
    classDef aug fill:#e1f5fe,stroke:#0288d1,stroke-width:2px;
    classDef dist fill:#fff3e0,stroke:#f57c00,stroke-width:2px;
    classDef out fill:#e8f5e9,stroke:#388e3c,stroke-width:2px;
    class CleanSpeech,NoisePool,RIRPool source;
    class Biquad,EQ,Resample,Gain,NoiseAug aug;
    class RIRDecay,Clipping dist;
    class GroundTruth,ModelInput out;
```

* **Augmentations**: Applied to clean speech and carried over to the training target. The network is trained to be **invariant** to these variations (e.g., microphone frequency response, room tone, speaker pitch).
* **Distortions**: Applied **only** to the input mixture $x(t)$, leaving the clean reference target $s(t)$ pristine. The network is forced to learn an **inverse operator** to reconstruct lost acoustic information (e.g., declipping, dereverberation).

---

## 2. Technical Deep-Dive of Techniques

### 2.1 2nd-Order Biquad Filtering

#### Physical Motivation
Consumer microphones (e.g., inside smartphones, laptops, smart speakers) are housed behind protective grilles, acoustic meshes, and narrow port cavities. These mechanical structures induce Helmholtz resonances, high-frequency roll-offs, and sharp spectral notches. Second-order biquad filtering dynamically simulates arbitrary acoustic transfer functions.

#### DSP Formulation
A biquad filter is a second-order Infinite Impulse Response (IIR) filter. In the $z$-domain, its transfer function is:

$$H(z) = \frac{b_0 + b_1 z^{-1} + b_2 z^{-2}}{a_0 + a_1 z^{-1} + a_2 z^{-2}}$$

Normalized with $a_0 = 1$, its time-domain difference equation is:

$$y[n] = b_0 x[n] + b_1 x[n-1] + b_2 x[n-2] - a_1 y[n-1] - a_2 y[n-2]$$

To ensure stability during training, filter poles $p_{1,2}$ must lie strictly inside the unit circle on the complex $z$-plane ($|p_{1,2}| < 1$).

#### Application
* **Category**: Augmentation.
* **Target Impact**: Filter is applied to clean speech, and the filtered signal becomes the target.
* **Benefit**: Prevents the complex deep filter from interpreting stationary hardware resonances or transducer colorations as noise.

---

### 2.2 Declipping (Non-Linear Peak Restoration)

#### Physical Motivation
When acoustic pressure exceeds the maximum voltage boundary of an Analog-to-Digital Converter (ADC), the signal saturates at Full Scale ($\pm 1.0$ or $0\text{ dBFS}$). In the time domain, peaks flatten into plateaus; in the frequency domain, this produces severe high-frequency harmonic splattering.

```
Linear (Clean) Peak:                   Clipped (Saturated) Waveform:
         /\                                     ───────  Threshold θ
        /  \                                   /       \
   ────/────\────                         ────/─────────\────
      /      \                               /           \
     /        \/                            /             \───── -Threshold θ
```

#### DSP Formulation
For a normalized signal $x[n]$ and clipping threshold $\theta \in (0, 1)$:

$$x_{\text{clip}}[n] = \mathrm{clip}(x[n], -\theta, \theta) = \begin{cases}
\theta, & x[n] > \theta \\
x[n], & -\theta \le x[n] \le \theta \\
-\theta, & x[n] < -\theta
\end{cases}$$

In DeepFilterNet2, clipping distortion is randomly sampled to yield a Signal-to-Distortion Ratio (SDR) between **$0\text{ dB}$ and $20\text{ dB}$**:
$$\text{SDR} = 10 \log_{10} \left( \frac{\sum_n s^2[n]}{\sum_n (s[n] - x_{\text{clip}}[n])^2} \right)$$

#### Application
* **Category**: Distortion.
* **Target Impact**: Applied **only** to the noisy mixture. The target remains the unclipped, dynamic original signal $s[n]$.
* **Benefit**: DeepFilterNet's Stage 2 (complex deep filtering) predicts linear filter coefficients across adjacent frames, extrapolating missing harmonic peaks and resolving saturated time-domain samples.

---

### 2.3 Equalizer Augmentation (Parametric EQ)

#### Physical Motivation
Human speakers exhibit wide variance in spectral balance (e.g., bass-heavy proximity effect vs. sibilant, thin voices). Audio equipment also frequently applies static equalizations (loudness curves, low-cut rumble filters).

#### DSP Formulation
DeepFilterNet cascades three parametric filter types:
1. **Low-Shelf Filter**: Boosts or attenuates all frequencies below cutoff $f_L$ by gain $G_L$.
2. **Peaking (Bell) Filter**: Centered at frequency $f_0$ with quality factor $Q = \frac{f_0}{\Delta f}$ and gain $G_0$:
   $$H_{\text{peak}}(s) = \frac{s^2 + \left(\frac{A}{Q}\right) s + 1}{s^2 + \left(\frac{1}{A \cdot Q}\right) s + 1}, \quad A = 10^{\frac{G_0}{40}}$$
3. **High-Shelf Filter**: Modifies high frequencies above $f_H$ by gain $G_H$.

Randomizing $f_0 \in [100\text{ Hz}, 8000\text{ Hz}]$, $Q \in [0.5, 3.0]$, and $G \in [-12\text{ dB}, +12\text{ dB}]$ ensures extensive spectral coverage.

#### Application
* **Category**: Augmentation.
* **Target Impact**: Equalization is applied to clean speech prior to mixing, and preserved in the ground truth target.

---

### 2.4 Resampling (Speed & Pitch Perturbation)

#### Physical Motivation
Models trained on static speech corpora often overfit to the finite fundamental frequencies ($f_0$) and formant structures of the training speakers. 

#### DSP Formulation
Resampling by a scaling factor $\alpha = \frac{f_{\text{target}}}{f_{\text{source}}} \in [0.85, 1.15]$ alters playback speed and shifts pitch by:
$$\Delta \text{cents} = 1200 \log_2(\alpha)$$

In discrete signal processing, continuous reconstruction and re-evaluation is implemented via polyphase filter banks or sinc interpolation:
$$x_{\text{resampled}}[m] = \sum_{n} x[n] \cdot \mathrm{sinc}\left(\frac{m}{\alpha} - n\right)$$

#### Application
* **Category**: Augmentation.
* **Target Impact**: Applied directly to the source speech file before time-window cropping.
* **Benefit**: Forces the deep filtering lookahead frames to dynamically learn comb-filtering across arbitrary, continuous pitch values.

---

### 2.5 Interfering Talkers (Cocktail Party Simulation)

#### Physical Motivation
In shared offices, public transit, and restaurants, the dominant degradation is often secondary human speech rather than stationary background noise. Conventional SE models frequently fail here because background speech possesses the same harmonic periodicity as the target talker.

#### DSP Formulation
A primary speaker $s_1(t)$ is assigned as the target. A secondary speech sample $s_2(t)$ from another speaker is sampled from the dataset and injected into the noise mixture:

$$x(t) = s_1(t) + 10^{-\frac{\mathrm{SIR}}{20}} \cdot \frac{\mathrm{RMS}(s_1)}{\mathrm{RMS}(s_2)} s_2(t) + n_{\text{ambient}}(t)$$

The Signal-to-Interference Ratio ($\mathrm{SIR}$) is sampled across $[-5\text{ dB}, +10\text{ dB}]$.

#### Application
* **Category**: Noise Mixture.
* **Target Impact**: $s_2(t)$ is strictly excluded from the ground truth target.
* **Benefit**: Trains the network to track the dominant speech stream, rejecting non-target harmonic energy.

---

### 2.6 Colored Noise Injection

#### Physical Motivation
Ambient physical noise is rarely white (flat power across all frequencies). Most natural environments exhibit power decay characteristics:

| Noise Color | Power Spectral Density (PSD) $S(f)$ | Spectral Slope | Acoustic Analogy |
| :--- | :---: | :---: | :--- |
| **White** | $\text{const}$ | $0\text{ dB / octave}$ | Thermal noise, hiss |
| **Pink** | $\propto 1/f$ | $-3\text{ dB / octave}$ | Rainfall, wind, crowded dining halls |
| **Brown (Red)**| $\propto 1/f^2$ | $-6\text{ dB / octave}$ | Heavy traffic rumble, air conditioning, distant thunder |
| **Blue** | $\propto f$ | $+3\text{ dB / octave}$ | High-pressure gas leaks, acoustic spray |

```
PSD (dB)
  ^
  | \ (Brown: -6 dB/oct)
  |   \
  |     \ (Pink: -3 dB/oct)
  |───────\─────────────────── (White: 0 dB/oct)
  |         \     /
  |           \  / (Blue: +3 dB/oct)
  +────────────────────────────> Frequency (log scale)
```

#### DSP Formulation
Colored noise is generated by filtering Gaussian white noise $w[n] \sim \mathcal{N}(0, \sigma^2)$ using an IIR or FIR filter that matches the target power law $S(f) \propto f^{-\gamma}$:
* **Pink noise**: $\gamma = 1$. Implemented via Paul Kellet’s economy filter method (summing first-order IIR filters):
  $$y[n] = b_0 w[n] + b_1 w[n-1] + \dots - a_1 y[n-1] - \dots$$
* **Brown noise**: $\gamma = 2$. Implemented via a leaky integrator:
  $$y[n] = 0.99 \cdot y[n-1] + 0.1 \cdot w[n]$$

#### Application
* **Category**: Augmentation.
* **Target Impact**: Injected into the ambient noise mixture $n(t)$; target is unaffected.
* **Benefit**: Fills frequency gaps in recorded noise databases, ensuring robust noise estimation across the full frequency spectrum.

---

## 3. PyTorch Implementation Reference

Below is a reference implementation showing how to integrate these techniques into a PyTorch `Dataset` (`dataset_generator.py`):

```python
import torch
import torchaudio
import random
import math

class AudioAugmentationPipeline:
    """
    On-the-fly augmentation and distortion pipeline matching DeepFilterNet2.
    """
    def __init__(self, sample_rate: int = 16000):
        self.sr = sample_rate

    def apply_biquad(self, wav: torch.Tensor) -> torch.Tensor:
        """Random 2nd-order biquad filter (mic resonance simulation)."""
        center_freq = random.uniform(200, self.sr // 2 - 500)
        q = random.uniform(0.5, 2.0)
        gain_db = random.uniform(-8.0, 8.0)
        return torchaudio.functional.equalizer_biquad(
            wav, sample_rate=self.sr, center_freq=center_freq, gain=gain_db, Q=q
        )

    def apply_resampling(self, wav: torch.Tensor) -> torch.Tensor:
        """Random pitch and speed perturbation."""
        speed_factor = random.uniform(0.9, 1.1)
        orig_len = wav.shape[-1]
        virtual_sr = int(self.sr * speed_factor)
        perturbed = torchaudio.functional.resample(wav, orig_freq=self.sr, new_freq=virtual_sr)
        return torchaudio.functional.resample(perturbed, orig_freq=virtual_sr, new_freq=self.sr)

    def apply_colored_noise(self, length: int) -> torch.Tensor:
        """Synthesize random pink or brown colored noise."""
        noise_type = random.choice(["pink", "brown", "white"])
        white = torch.randn(1, length)
        if noise_type == "white":
            return white
        elif noise_type == "brown":
            # Leaky integrator for -6 dB/octave
            brown = torch.zeros_like(white)
            val = 0.0
            for i in range(length):
                val = 0.99 * val + 0.1 * white[0, i].item()
                brown[0, i] = val
            return brown / (torch.max(torch.abs(brown)) + 1e-7)
        else: # Pink noise (approximation via 3-pole filter)
            b0, b1, b2 = 0.049922035, -0.095993537, 0.050612699
            a1, a2 = -1.494779224, 0.499850024
            return torchaudio.functional.biquad(white, 1.0, a1, a2, b0, b1, b2)

    def apply_clipping_distortion(self, noisy_wav: torch.Tensor, p: float = 0.3) -> torch.Tensor:
        """
        Applies synthetic non-linear clipping to the input ONLY.
        Clean target must NOT receive this transform.
        """
        if random.random() < p:
            clip_val = random.uniform(0.5, 0.85)
            # Hard clip and normalize to dynamic ceiling
            return torch.clamp(noisy_wav, -clip_val, clip_val) / clip_val
        return noisy_wav
```

---

## 4. Summary Matrix

| Technique | Mode | Mathematical Basis | Applied Target? | Primary Purpose |
| :--- | :--- | :--- | :---: | :--- |
| **2nd-Order Biquad** | Augmentation | IIR Difference Eq / Poles & Zeros | **Yes** | Transducer / grill resonance invariance |
| **Declipping** | **Distortion** | Amplitude clamping ($\theta \in [0.5, 0.85]$) | **No** | Harmonic peak restoration & declipping |
| **Parametric EQ** | Augmentation | Shelving & Peaking Biquads | **Yes** | Vocal timbre & tone-control robustness |
| **Resampling** | Augmentation | Polyphase Sinc Interpolation | **Yes** | Pitch / harmonic structure invariance |
| **Interfering Talker**| Noise Mix | Secondary speaker mixing at target SIR | **No** | Rejection of competing background speech |
| **Colored Noise** | Augmentation | $1/f^\gamma$ spectral filtering | **No** | Full-spectrum ambient noise generalization |
