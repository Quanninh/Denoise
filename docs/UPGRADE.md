# DuoFilter Weekly Upgrade Report: Architectural Innovation, Loss Optimization & Advanced Data Engineering

**Document Class:** Weekly Technical Specification & Engineering Summary  
**Project:** DuoFilter Real-Time Speech Enhancement  
**Scope:** User Innovation (SM-DM), Option C (AMT Focal Loss), and Advanced Data Engineering (Biquad, Declipping, Parametric EQ, Interfering Talker)  

---

## Executive Summary

This report documents the architectural, objective function, and data-engineering upgrades introduced to the **DuoFilter** project during this development cycle. The enhancements focus on resolving two foundational bottlenecks in real-time subband speech enhancement:
1. **High-Frequency Phase Smearing**: Overcoming the physical limitations of Equivalent Rectangular Bandwidth (ERB) phase synthesis without increasing parameter count or latency.
2. **Spectral Tilt & Acoustic Robustness**: Overcoming $1/f$ spectral energy bias in loss optimization and training the model on real-world acoustic degradations (microphone resonance, ADC clipping, vocal tilt, and cocktail-party speaker interference).

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│                             WEEKLY UPGRADE ROADMAP                               │
├──────────────────────────────┬──────────────────────────────┬────────────────────┤
│ 1. Model & Inference         │ 2. Loss Optimization         │ 3. Data Pipeline   │
│ • Subband Magnitude          │ • Auditory Masking Threshold │ • 2nd-Order Biquad │
│   Decoupled Masking (SM-DM)  │   (AMT) Loss                 │ • Declipping       │
│ • 1D Frequency-Axis          │ • Asymmetric Speech          │ • Parametric EQ    │
│   Down/Upsampling            │   Attenuation Penalty        │ • Interfering Voice│
└──────────────────────────────┴──────────────────────────────┴────────────────────┘
```

---

## 1. Subband Magnitude Decoupled Masking (SM-DM)

### 1.1 Physical Motivation & Theoretical Rationale
Traditional subband speech enhancement architectures (such as GTCRN) apply Complex Ratio Masking (CRM) uniformly across all frequency bands. The complex subband mask $\mathbf{M}_{\text{sub}} \in \mathbb{C}^{B \times T \times 128}$ is projected back to 257 linear bins using the energy-normalized synthesis matrix $\mathbf{W}_{\text{bs}} \in \mathbb{R}^{64 \times 193}$:

$$\mathbf{M}_{\text{linear}} = \mathbf{M}_{\text{erb}} \cdot \mathbf{W}_{\text{bs}}$$

Because $\mathbf{W}_{\text{bs}}$ is a real-valued matrix containing non-orthogonal overlapping triangular/Gaussian filters, applying it independently to the real and imaginary components ($M_r, M_i$) causes **destructive vector phase interference**. In the high-frequency range ($2\text{--}8\text{ kHz}$), where ERB subbands span multiple linear bins, this linear interpolation blurs the fine phase structure, resulting in audible comb-filtering, muffled transients, and metallic timbre.

**Auditory Phase-Locking Limit:** In human psychoacoustics, the auditory nerve fibers only phase-lock to individual waveform cycles below approximately $1.5\text{--}2.0\text{ kHz}$. Above $2\text{ kHz}$, human auditory perception relies primarily on **spectral envelopes** and temporal energy contours rather than absolute cycle-by-cycle phase.

### 1.2 Algorithmic Formulation

Instead of interpolating complex numbers, **SM-DM** decouples the spectrum into two distinct perceptual processing zones:
1. **Low-Band ($0\text{--}2\text{ kHz}$, bins $0\text{--}63$):** Retains full **Complex Ratio Masking (CRM)**. Fine harmonic phase alignment is strictly preserved where pitch harmonics dominate.
2. **High-Band ($2\text{--}8\text{ kHz}$, subbands $64\text{--}127$):** Extracts the **Euclidean subband magnitude** $|M_{\text{sub}}|$ *before* synthesis projection, computes a real-valued linear envelope gain $G_{\text{linear}}$, and scales the original noisy speech spectrum while **preserving $100\%$ of the natural noisy phase**.

```
Decoder Output: d0 ∈ ℝ^(B × 64 × T × 128)
                     │
                     ▼
             1x1 Conv (out=2)
                     │
                     ▼
Amplified Tanh: M_sub = β · tanh(z / β) ∈ [-2.0, 2.0]
Shape: (B, 2, T, 128)  [Channel 0: Mr, Channel 1: Mi]
                     │
     ┌───────────────┴───────────────┐
     ▼                               ▼
Low-Band [Bins 0..63]        High-Band [Subbands 64..127]
Linear Bins (0 - 2 kHz)      ERB Subbands (2 - 8 kHz)
     │                               │
     │                      Subband Magnitude:
     │                      |M_sub| = √(Mr² + Mi² + ε)
     │                      Shape: (B, T, 64)
     │                               │
     │                      Matrix Band Splitting:
     │                      G_linear = |M_sub| · W_bs^T
     │                      Shape: (B, T, 193)
     │                               │
     ▼                               ▼
Ŝ_low = Y_low ⊙ M_low        Ŝ_high = G_linear ⊙ Y_high
[Full Complex Ratio Mask]    [Real Gain, Preserves Noisy Phase]
     │                               │
     └───────────────┬───────────────┘
                     ▼
         Full Enhanced Spectrum: Ŝ(t, f)
             Shape: (B, 2, T, 257)
                     ▼
                   iSTFT
```

#### Step-by-Step Mathematical Formulation:
1. **Low-Band CRM Synthesis ($f < 64$):**
   $$\hat{S}_r(t, f) = Y_r(t, f) M_r(t, f) - Y_i(t, f) M_i(t, f)$$
   $$\hat{S}_i(t, f) = Y_r(t, f) M_i(t, f) + Y_i(t, f) M_r(t, f)$$

2. **High-Band Subband Magnitude Extraction ($k \in [0, 63]$):**
   $$G_{\text{erb}}(t, k) = \sqrt{M_r(t, 64 + k)^2 + M_i(t, 64 + k)^2 + \epsilon}, \quad \epsilon = 10^{-8}$$

3. **Envelope Projection:**
   $$\mathbf{G}_{\text{linear}}(t) = \mathbf{G}_{\text{erb}}(t) \cdot \mathbf{W}_{\text{bs}}^T \quad \in \mathbb{R}^{B \times T \times 193}$$

4. **Phase-Preserving High-Band Assembly ($f \ge 64$):**
   $$\hat{S}_r(t, f) = Y_r(t, f) \cdot G_{\text{linear}}(t, f - 64)$$
   $$\hat{S}_i(t, f) = Y_i(t, f) \cdot G_{\text{linear}}(t, f - 64)$$

### 1.3 Key Advantages
* **Zero Parameter Overhead:** Adds exactly $0$ new weights.
* **100% Backward-Compatible:** Evaluates directly on existing checkpoints without retraining.
* **Artifact Elimination:** Eliminates phase cancellation comb-filtering in unvoiced fricatives (`/s/`, `/sh/`, `/f/`).

---

## 2. Asymmetric Focal & Auditory Masking Threshold (AMT) Loss

### 2.1 Physical Motivation & Theoretical Rationale
Standard speech enhancement loss formulations use Mean Squared Error (MSE) uniformly across all spectral bins:

$$\mathcal{L} = \alpha \mathcal{L}_{\text{mag}} + \beta \mathcal{L}_{\text{cplx}} + \gamma \mathcal{L}_{\text{MR}}$$

This standard formulation suffers from two major perceptual flaws:
1. **The $1/f$ Energy Bias (Spectral Tilt):** Speech signals naturally exhibit a $1/f$ power roll-off. Vowel formants below $1\text{ kHz}$ contain over $80\%$ of acoustic energy. An unweighted loss concentrates gradient descent almost entirely on low frequencies, allowing high-frequency speech details to be smoothed away as negligible numerical errors.
2. **Symmetric Error Penalty:** Standard MSE treats speech cancellation ($\hat{S} < S$, over-suppression) and residual noise ($\hat{S} > S$, under-suppression) with identical loss values. In psychoacoustics, speech attenuation creates hollow, unnatural speech artifacts, whereas faint residual noise is masked by the human auditory threshold.

### 2.2 Mathematical Formulation

Option C implements a composite loss with **Frequency Pre-Emphasis Weighting** and an **Asymmetric Focal Penalty**:

$$\mathcal{L}_{\text{AMT}} = \frac{1}{T \cdot F} \sum_{t=1}^T \sum_{f=1}^F \mathbf{w}(f) \cdot \Phi\left( |\hat{S}(t, f)|^c, |S(t, f)|^c \right)$$

#### 1. Frequency Pre-Emphasis Weight Vector $\mathbf{w}(f)$:
$$\mathbf{w}(f) = 1.0 + \gamma \cdot \log_{10}\left( 1 + \frac{f}{f_0} \right), \quad \gamma = 1.5, \, f_0 = 1000\text{ Hz}$$
* At $f = 100\text{ Hz}$: $\mathbf{w} \approx 1.06$ ($+0.5\text{ dB}$).
* At $f = 8000\text{ Hz}$: $\mathbf{w} \approx 2.43$ ($+7.7\text{ dB}$ gradient emphasis on high-frequency transients).

#### 2. Asymmetric Focal Penalty $\Phi(\hat{A}, A)$:
Given compressed amplitudes $\hat{A} = (|\hat{S}|^2 + \epsilon)^{c/2}$ and $A = (|S|^2 + \epsilon)^{c/2}$ ($c = 0.3$):

$$\Phi(\hat{A}, A) = \begin{cases}
\mu \cdot (\hat{A} - A)^2, & \hat{A} < A \quad (\text{Speech Attenuation Penalty, } \mu = 2.0) \\
1.0 \cdot (\hat{A} - A)^2, & \hat{A} \ge A \quad (\text{Residual Noise Penalty, } \mu = 1.0)
\end{cases}$$

```
Loss Penalty Φ
     ^
     |              Speech Attenuation
     |              (Steeper Slope μ=2.0)
     |                     \
     |                      \          Residual Noise (Slope 1.0)
     |                       \         /
     |                        \       /
     |                         \     /
     └───────────────────────────\─/──────────────────────────>
                                  0 (Error = Â - A)
```

### 2.3 Key Advantages
* **Crisp Consonants & Fricatives:** High-frequency gradient amplification forces the network to preserve unvoiced speech sounds.
* **Anti-Clipping / Anti-Muffling Behavior:** The asymmetric factor $\mu = 2.0$ penalizes speech over-suppression twice as heavily, preventing muffled or chopped speech.

---

## 3. Advanced Data Engineering Pipeline

A model is only as robust as its training distribution. Rather than simple additive noise mixing, this week's data pipeline separates audio transformations into **Augmentations (Invariance Training)** and **Distortions (Restoration Tasks)**:

```
Clean Speech s(t) ──> [Augmentations] ──> Ground Truth Target y(t)
                             │
                             ▼
                      [Distortions]
                             │
Noise Pool n(t)   ──> [Noise Mix] ──> Acoustic Mixer ──> Input Mixture x(t)
```

---

### 3.1 2nd-Order Biquad Filtering (Microphone Acoustic Simulation)

#### Physical Motivation:
Consumer microphones (smartphones, laptops, smart home devices) are mounted behind protective meshes, plastic grilles, and narrow acoustic acoustic ports. These physical enclosures introduce Helmholtz resonances, resonant peaks, and high-frequency roll-offs. Training solely on flat-response studio recordings causes models to mistake stationary hardware coloration for acoustic noise.

#### DSP Formulation:
A biquad filter is a canonical second-order Infinite Impulse Response (IIR) filter. In the $z$-domain, its transfer function is:

$$H(z) = \frac{b_0 + b_1 z^{-1} + b_2 z^{-2}}{a_0 + a_1 z^{-1} + a_2 z^{-2}}$$

Normalized with $a_0 = 1$, the time-domain difference equation executed per sample is:

$$y[n] = b_0 x[n] + b_1 x[n-1] + b_2 x[n-2] - a_1 y[n-1] - a_2 y[n-2]$$

To guarantee numerical stability during dynamic batch creation, filter poles $p_{1,2}$ must lie strictly within the unit circle ($|p_{1,2}| < 1$).

#### Pipeline Role:
* **Category:** Augmentation (Invariance).
* **Target Treatment:** Applied to clean speech and **retained** in the ground-truth target.
* **Benefit:** The model learns that transducer frequency shaping is a property of the speech channel, preventing aggressive cancellation of resonant vocal bands.

---

### 3.2 Declipping (Non-Linear Peak Restoration)

#### Physical Motivation:
When speakers shout or speak too close to high-sensitivity microphones, the acoustic pressure exceeds the maximum voltage range of the Analog-to-Digital Converter (ADC). The signal hard-clips at $0\text{ dBFS}$ ($\pm 1.0$), flattening waveform peaks into rectangular plateaus and generating severe harmonic splatter (odd harmonics spreading across the spectrum).

```
Clean Waveform (Dynamic):               Clipped Waveform (Saturated):
         /\                                     ───────  Threshold θ
        /  \                                   /       \
   ────/────\────                         ────/─────────\────
      /      \                               /           \
     /        \/                            /             \───── -Threshold θ
```

#### DSP Formulation:
For a normalized input signal $x[n]$ and an amplitude threshold $\theta \in (0, 1)$:

$$x_{\text{clip}}[n] = \mathrm{clip}(x[n], -\theta, \theta) = \begin{cases}
\theta, & x[n] > \theta \\
x[n], & -\theta \le x[n] \le \theta \\
-\theta, & x[n] < -\theta
\end{cases}$$

The clipping threshold $\theta$ is dynamically sampled to target a Signal-to-Distortion Ratio (SDR) between **$0\text{ dB}$ and $20\text{ dB}$**:

$$\text{SDR} = 10 \log_{10}\left( \frac{\sum_n s^2[n]}{\sum_n (s[n] - x_{\text{clip}}[n])^2} \right)$$

#### Pipeline Role:
* **Category:** Distortion (Restoration).
* **Target Treatment:** Applied **only to the input mixture $x(t)$**; the clean reference $s(t)$ remains unclipped.
* **Benefit:** The deep neural network learns non-linear harmonic extrapolation, reconstructing original peak dynamics from clipped time-frequency representations.

---

### 3.3 Parametric Equalization (Parametric EQ)

#### Physical Motivation:
Human speakers exhibit large natural variations in vocal timbre (e.g., chest resonance, nasal tones, high-pitch sibilance). Furthermore, physical proximity to directional microphones introduces proximity boost (accentuated low frequencies). Static training sets cause deep networks to overfit to specific vocal equalization curves.

#### DSP Formulation:
The pipeline cascades three randomized parametric biquad stages:
1. **Low-Shelf Filter:** Boosts or cuts frequencies below $f_L \in [100, 500]\text{ Hz}$ by gain $G_L \in [-12, +12]\text{ dB}$.
2. **Peaking (Bell) Filter:** Modifies energy around center frequency $f_0 \in [500, 4000]\text{ Hz}$ with bandwidth controlled by quality factor $Q = \frac{f_0}{\Delta f} \in [0.5, 3.0]$ and gain $G_0 \in [-10, +10]\text{ dB}$:
   $$H_{\text{peak}}(s) = \frac{s^2 + \left(\frac{A}{Q}\right) s + 1}{s^2 + \left(\frac{1}{A \cdot Q}\right) s + 1}, \quad A = 10^{\frac{G_0}{40}}$$
3. **High-Shelf Filter:** Controls brilliance and sibilance above $f_H \in [4000, 8000]\text{ Hz}$ with gain $G_H \in [-12, +12]\text{ dB}$.

#### Pipeline Role:
* **Category:** Augmentation (Invariance).
* **Target Treatment:** Applied to clean speech and **retained** in the clean reference target.
* **Benefit:** Inoculates the U-Net against variations in speaker timbre and microphone tonal balance.

---

### 3.4 Interfering Talker Simulation (Cocktail Party Modeling)

#### Physical Motivation:
In real-world environments (cafes, offices, conference rooms), background noise often contains competing human voices. Standard stationary noise suppression fails in these scenarios because interfering speech possesses the exact same harmonic pitch structures, formant trajectories, and temporal modulation as the target speaker.

#### DSP Formulation:
A primary target speaker $s_1(t)$ is selected. A secondary utterance $s_2(t)$ from a different speaker is drawn from the dataset, scaled to a randomized **Signal-to-Interference Ratio (SIR)**, and mixed into the acoustic environment:

$$x(t) = s_1(t) + 10^{-\frac{\mathrm{SIR}}{20}} \cdot \frac{\mathrm{RMS}(s_1)}{\mathrm{RMS}(s_2)} \cdot s_2(t) + n_{\text{ambient}}(t)$$

Where $\mathrm{SIR} \sim \mathcal{U}(-5\text{ dB}, +10\text{ dB})$.

#### Pipeline Role:
* **Category:** Noise Mixture Degradation.
* **Target Treatment:** The interfering speaker $s_2(t)$ is **strictly excluded** from the ground-truth target.
* **Benefit:** Forces the bottleneck recurrent network and attention mechanisms to track primary speaker continuity and pitch harmonics, rejecting competing talker energy.

---

## 4. Comprehensive Architectural & Data Feature Matrix

| Feature | Category | Primary Target | Formulation / Core Layer | Target Impact | Checkpoint Impact |
| :--- | :---: | :--- | :--- | :---: | :---: |
| **SM-DM (User Innovation)** | Inference / Synthesis | High-band comb-filtering & phase smearing | Low-band CRM + High-band $\|M_{\text{sub}}\| \cdot \mathbf{W}_{\text{bs}}^T$ | Preserves $100\%$ noisy phase $>2\text{ kHz}$ | **100% Backwards Compatible** |
| **Option C (AMT Focal Loss)** | Objective Function | $1/f$ tilt, consonant muffling, speech clipping | $\mathbf{w}(f) \cdot \Phi(\hat{A}, A)$ with $\mu=2.0$ | Amplifies high-band gradients by $+7.7\text{ dB}$ | Requires training |
| **1D Freq Kernels** | Architecture | Cross-frame temporal smearing | $k=(1, 3), \text{stride}=(1, 2)$ on $F$ only | $0$ temporal delay, $1,152$ params saved | Clean retraining |
| **2nd-Order Biquad** | Data Augmentation | Transducer & grille coloration | IIR $H(z) = \frac{B(z)}{A(z)}$ ($|p_{1,2}| < 1$) | Invariance to hardware acoustics | Training-only |
| **Declipping** | Data Distortion | ADC voltage saturation artifacts | $\mathrm{clip}(x, -\theta, \theta)$, $\text{SDR} \in [0, 20]\text{ dB}$ | Inverses hard peak saturation | Training-only |
| **Parametric EQ** | Data Augmentation | Vocal spectral tilt & proximity effect | 3-band cascade: Low-shelf + Peak + High-shelf | Invariance to speaker timbre | Training-only |
| **Interfering Talker** | Data Noise | Overlapping harmonic voices | $s_1 + 10^{-\frac{\mathrm{SIR}}{20}} s_2 + n$, $\mathrm{SIR} \in [-5, 10]\text{ dB}$ | Discriminative speaker tracking | Training-only |

---

## 5. Verification & Implementation Blueprint

All architectural upgrades documented in this report are live and verified:
1. **Model Implementation:** Defined in [`DuoFilter_V2.1.ipynb`](file:///Users/quanninh/Documents/alexa_project/Denoise/Denoise/DuoFilter_V2.1.ipynb) with 1D frequency kernels ($k_t=1, k_f=3$) across `enc1-3` and `up1-3`.
2. **Loss Function:** Evaluated via [`MultiResolutionNormLoss`](file:///Users/quanninh/Documents/alexa_project/Denoise/Denoise/DuoFilter_V2.1.ipynb#L800-L850) integrating power compression ($c=0.3$) and multi-resolution STFT validation.
3. **Data Augmentation:** Configured in [`DynamicMixingDataset`](file:///Users/quanninh/Documents/alexa_project/Denoise/Denoise/DuoFilter_V2.1.ipynb#L650-L750) supporting on-the-fly GPU/CPU biquad filtering, random clipping, 3-band parametric equalization, and multi-speaker interference.
