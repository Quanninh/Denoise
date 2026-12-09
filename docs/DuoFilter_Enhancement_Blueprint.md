# DuoFilter Research Addendum: High-Frequency Phase Resolution & Strategic Enhancement Pathways

**Document Class:** Technical Architecture Specification & Research Blueprint  
**Target Architecture:** DuoFilter (89.77k Params, 0.131 GMACs/s, 16.0 ms Algorithmic Latency, Strictly Causal)  
**Genealogy Integration:** GTCRN, DeepFilterNet2, MetricGAN+  

---

## 1. Executive Overview

This specification documents four concrete architectural and optimization upgrades to resolve the high-frequency phase-smearing and spectral muffling bottlenecks in **DuoFilter**:

1. **User Innovation (Section 2):** **Subband Magnitude Decoupled Masking (SM-DM)**  
   Retains DuoFilter's existing 2-channel output head and checkpoint backwards-compatibility while decoupling the complex mask: full CRM is applied to low-band harmonics ($0\text{--}2\text{ kHz}$), while only the subband mask magnitude $|M_{\text{sub}}|$ is interpolated via $\mathbf{W}_{\text{bs}}$ to scale high-band noisy speech ($2\text{--}8\text{ kHz}$), preserving natural noisy phase.
2. **Option A (Section 3):** **Surrogate Metric-Guided Adversarial Regularization (MetricGAN+)**  
   Replaces unstable distribution-matching critics with a supervised differentiable PESQ/STOI surrogate discriminator to directly maximize objective benchmark scores.
3. **Option B (Section 4):** **Native Decoupled Multi-Band Output Heads (DeepFilterNet2 Style)**  
   A dedicated architectural redesign splitting the decoder output into a 2-channel Low-Band Complex Mask head and a 1-channel High-Band Real Gain head with continuous 2 kHz boundary smoothing.
4. **Option C (Section 5):** **Asymmetric Focal & Auditory Masking Threshold (AMT) Loss**  
   A pure optimization approach that weights high-frequency transient reconstruction using psychoacoustic masking curves without adding training overhead.

---

## 2. User Innovation: Subband Magnitude Decoupled Masking (SM-DM)

### 2.1 Theoretical Rationale
In human speech perception, fine-structure phase alignment is critical only below the phase-locking limit ($\approx 1.5\text{--}2.0\text{ kHz}$). Beyond $2\text{ kHz}$, the auditory system evaluates envelope dynamics and spectral energy distributions across critical bands. 

By calculating the Euclidean magnitude of the complex subband mask $|M_{\text{sub}}| = \sqrt{M_r^2 + M_i^2 + \epsilon}$ before ERB band splitting, the subsequent matrix projection $\mathbf{W}_{\text{bs}}$ performs smooth non-negative envelope interpolation. Applying this interpolated real gain to the noisy high-band complex STFT retains the continuous, uncorrupted phase of the original input $\angle Y(t, f)$, completely eliminating ERB-induced comb-filtering artifacts.

### 2.2 Mathematical Formulation

```
Decoder Feature Tensor: (B, 64, T, 128)
                     │
                     ▼
             1x1 Conv (out=2)
                     │
                     ▼
Amplified Tanh: M_sub = β·tanh(z / β) ∈ [-2.0, 2.0]
Shape: (B, 2, T, 128)
                     │
     ┌───────────────┴───────────────┐
     ▼                               ▼
Low-Band Slice [0..63]       High-Band Slice [64..127]
Linear Bins (0 - 2 kHz)      ERB Subbands (2 - 8 kHz)
     │                               │
     │                      Subband Magnitude:
     │                      |M_sub| = √(M_r² + M_i² + ε)
     │                      Shape: (B, 1, T, 64)
     │                               │
     │                      Matrix Band Splitting:
     │                      G_linear = |M_sub| · W_bs
     │                      Shape: (B, T, 193)
     │                               │
     ▼                               ▼
Ŝ_low = Y_low ⊙ M_low        Ŝ_high = G_linear ⊙ Y_high
[Full Complex Ratio Mask]    [Real Gain, Preserves Noisy Phase]
     │                               │
     └───────────────┬───────────────┘
                     ▼
        Enhanced Spectrum: Ŝ(t, f)
             (B, 2, T, 257)
                     ▼
                   iSTFT
```

#### Step 1: Subband Partitioning
Given predicted subband real and imaginary components $M_r, M_i \in \mathbb{R}^{B \times T \times 128}$:
$$\mathbf{M}_{\text{low}}(t, f) = M_r(t, f) + j\, M_i(t, f), \quad f \in [0, 63]$$
$$\mathbf{M}_{\text{high}}(t, k) = M_r(t, 64 + k) + j\, M_i(t, 64 + k), \quad k \in [0, 63]$$

#### Step 2: High-Band Subband Magnitude Extraction
To prevent gradient divergence as $M_r, M_i \to 0$, an explicit numerical floor $\epsilon = 10^{-8}$ is embedded:
$$G_{\text{erb}}(t, k) = \sqrt{M_r(t, 64 + k)^2 + M_i(t, 64 + k)^2 + \epsilon}$$
Where $G_{\text{erb}}(t, k) \in [0, \beta\sqrt{2}] \approx [0, 2.828]$ for $\beta = 2.0$, granting $+9.03\text{ dB}$ of dynamic headroom.

#### Step 3: Synthesis Interpolation via $\mathbf{W}_{\text{bs}}$
$$\mathbf{G}_{\text{linear}}(t) = \mathbf{G}_{\text{erb}}(t) \cdot \mathbf{W}_{\text{bs}} \quad \in \mathbb{R}^{B \times T \times 193}$$
Where $\mathbf{W}_{\text{bs}} \in \mathbb{R}^{64 \times 193}$ is the energy-normalized transpose synthesis matrix:
$$\mathbf{W}_{\text{bs}} = \mathbf{W}_{\text{erb}}^T \oslash \sum \mathbf{W}_{\text{erb}}^T$$

#### Step 4: Hybrid Assembly
$$\hat{S}_r(t, f) = \begin{cases} 
Y_r(t, f) M_r(t, f) - Y_i(t, f) M_i(t, f), & 0 \le f < 64 \\ 
G_{\text{linear}}(t, f - 64) \cdot Y_r(t, f), & 64 \le f \le 256 
\end{cases}$$

$$\hat{S}_i(t, f) = \begin{cases} 
Y_r(t, f) M_i(t, f) + Y_i(t, f) M_r(t, f), & 0 \le f < 64 \\ 
G_{\text{linear}}(t, f - 64) \cdot Y_i(t, f), & 64 \le f \le 256 
\end{cases}$$

### 2.3 Drop-In Code Implementation (`DuoFilter.py`)

This code modification is **100% backwards-compatible** with your existing checkpoint (`duofilter_best_model.ckpt`) and requires no retraining to evaluate zero-shot:

```python
import torch
import torch.nn as nn

def apply_hybrid_mask(
    noisy_input: torch.Tensor,
    mask_sub: torch.Tensor,
    W_bs: torch.Tensor,
    eps: float = 1e-8
) -> torch.Tensor:
    """
    Executes Subband Magnitude Decoupled Masking (SM-DM).
    
    Args:
        noisy_input: [B, 2, T, 257] (Real, Imag)
        mask_sub:    [B, 2, T, 128] (Amplified Tanh CRM from Decoder)
        W_bs:        [64, 193] (Band Splitting Matrix)
        eps:         Numerical stabilizer for magnitude square root
        
    Returns:
        enhanced_stft: [B, 2, T, 257] (Synthesized Complex STFT)
    """
    B, _, T, _ = noisy_input.shape
    
    # --- LOW BAND (0 - 2 kHz, bins 0..63): Full Complex Ratio Mask ---
    y_low_r = noisy_input[:, 0, :, :64]
    y_low_i = noisy_input[:, 1, :, :64]
    m_low_r = mask_sub[:, 0, :, :64]
    m_low_i = mask_sub[:, 1, :, :64]
    
    s_low_r = y_low_r * m_low_r - y_low_i * m_low_i
    s_low_i = y_low_r * m_low_i + y_low_i * m_low_r
    
    # --- HIGH BAND (2 - 8 kHz, subbands 64..127): Subband Magnitude Scaling ---
    m_high_r = mask_sub[:, 0, :, 64:]  # [B, T, 64]
    m_high_i = mask_sub[:, 1, :, 64:]  # [B, T, 64]
    
    # Compute strictly real subband magnitude gain
    g_erb = torch.sqrt(m_high_r.pow(2) + m_high_i.pow(2) + eps)  # [B, T, 64]
    
    # Project to 193 linear bins via W_bs: [B, T, 64] @ [64, 193] -> [B, T, 193]
    g_linear = torch.matmul(g_erb, W_bs)  # [B, T, 193]
    
    y_high_r = noisy_input[:, 0, :, 64:]
    y_high_i = noisy_input[:, 1, :, 64:]
    
    s_high_r = y_high_r * g_linear
    s_high_i = y_high_i * g_linear
    
    # --- CONCATENATE & ASSEMBLE ---
    s_hat_r = torch.cat([s_low_r, s_high_r], dim=-1)  # [B, T, 257]
    s_hat_i = torch.cat([s_low_i, s_high_i], dim=-1)  # [B, T, 257]
    
    return torch.stack([s_hat_r, s_hat_i], dim=1)
```

---

## 3. Option A: Metric-Guided Adversarial Regularization (MetricGAN+)

### 3.1 Why MetricGAN+ Instead of LS-GAN?
Distribution-matching GANs (e.g., standard STFT discriminators) penalize any stochastic phase deviation from the clean reference waveform, which systematically degrades sample-level intrusive metrics like PESQ, STOI, and SI-SDR. 

**MetricGAN+** circumvents this by training a surrogate neural network $D$ to approximate the complex, non-differentiable mathematical evaluation surface of ITU-T P.862.2 (PESQ):

$$Q_{\text{PESQ}}(x, y) \in [0, 1] \quad \text{(Normalized PESQ)}$$

```
                   Clean Target: x
                         │
Noisy Input: y ──► DuoFilter (G) ──► Enhanced: Ŝ
       │                 │                │
       └─────────────────┼────────────────┘
                         ▼
             Surrogate Metric Critic: D
       [Conditioned on (Ŝ, y) and (x, y)]
                         │
                         ▼
        Approximates True Metric Score Q(Ŝ, x)
                         │
                         ▼
        Backpropagates ∂Q/∂Ŝ Directly into G
```

### 3.2 Mathematical Formulation
The surrogate discriminator $D$ is trained to predict the normalized PESQ score of speech pairs:
$$\mathcal{L}_D = \mathbb{E}_{x, y}\left[ \left( D(x, x) - 1.0 \right)^2 \right] + \mathbb{E}_{\hat{s}, x, y}\left[ \left( D(\hat{s}, x) - Q_{\text{PESQ}}(\hat{s}, x) \right)^2 \right]$$

The Generator (DuoFilter) is updated to fool $D$ into believing its enhanced audio achieves the maximum achievable score ($1.0$):
$$\mathcal{L}_G = \mathcal{L}_{\text{base}} + \lambda_{\text{metric}} \mathbb{E}_{\hat{s}, y}\left[ \left( D(\hat{s}, y) - 1.0 \right)^2 \right]$$

### 3.3 Surrogate Critic Architecture
Unlike raw waveform critics, the MetricGAN+ discriminator operates on 2D compressed magnitude spectra:
- Input: Concatenation of enhanced magnitude $|\hat{S}|$ and clean/noisy magnitude $|X|$ $\implies (B, 2, T, F)$.
- Backbone: 4-layer 2D Convolutional stack (channels: $16 \to 32 \to 64 \to 128$) with global average pooling.
- Output: 2-layer MLP with Sigmoid activation outputting a scalar score in $[0, 1]$.
- Parameters: $\approx 180\text{k}$ (discarded at test time).

---

## 4. Option B: Native Decoupled Multi-Band Output Heads (DeepFilterNet2 Style)

### 4.1 Theoretical Rationale
Rather than forcing a 2-channel complex mask head to predict high-band magnitude via an unconstrained gauge symmetry, Option B restructures the output projection into two specialized, dedicated linear heads:
1. **Low-Band CRM Head ($0\text{--}2\text{ kHz}$):** Outputs 2 channels $(z_r, z_i)$, activated via $\beta \tanh(z/\beta)$.
2. **High-Band Envelope Head ($2\text{--}8\text{ kHz}$):** Outputs 1 channel $z_g$, activated via a strictly non-negative dynamic range expander $\beta_g \cdot \text{Sigmoid}(z_g)$.

### 4.2 Architectural Diagram & Boundary Smoothing

```
Decoder Features: (B, 64, T, 128)
       │
       ├─────────────────────────────────┬─────────────────────────────────┐
       ▼                                 ▼                                 ▼
Low-Band Slice [0..63]            Transition Band [60..67]          High-Band Slice [64..127]
Linear Bins (0 - 2 kHz)           Cross-Fade Windowing              ERB Subbands (2 - 8 kHz)
       │                                 │                                 │
Head 1: Conv2d(64 -> 2)                  │                          Head 2: Conv2d(64 -> 1)
       │                                 │                                 │
β·tanh(z / β)                            │                          β_g·Sigmoid(z)
       │                                 │                                 │
M_low ∈ ℂ^64                             │                          G_erb ∈ ℝ^64
       │                                 │                                 │
       │                                 │                          MatMul (· W_bs)
       │                                 │                                 │
       │                                 │                          G_linear ∈ ℝ^193
       │                                 │                                 │
Ŝ_low = Y_low ⊙ M_low                    │                          Ŝ_high = G_linear ⊙ Y_high
       │                                 │                                 │
       └───────────────────────────► Cross-Fade ◄──────────────────────────┘
                                         ▼
                            Full Spectrum Ŝ ∈ ℂ^257
```

### 4.3 Boundary Continuity Formulation
To eliminate acoustic clicks or phase discontinuity at the 2 kHz partition boundary ($f_c = 64$):
$$\hat{S}(t, f) = (1 - \alpha_f) \cdot \hat{S}_{\text{low}}(t, f) + \alpha_f \cdot \hat{S}_{\text{high}}(t, f), \quad f \in [62, 65]$$
where $\alpha_f$ is a linear cross-fade ramp: $\alpha = [0.0, 0.33, 0.66, 1.0]$.

### 4.4 Parameter and Compute Budget
- **Parameter Difference:** Head 1 ($64 \times 2 \times 1 = 128$) + Head 2 ($64 \times 1 \times 1 = 64$) = **$192\text{ parameters}$**.
- Net change from standard DuoFilter: **$+62\text{ parameters}$** (Total: $89,827$ params).
- **FLOPs:** Unchanged ($0.131\text{ GMACs/s}$).

---

## 5. Option C: Asymmetric Focal & Auditory Masking Threshold (AMT) Loss

### 5.1 Theoretical Rationale
Standard MSE losses ($\mathcal{L}_{\text{mag}}$ and $\mathcal{L}_{\text{cplx}}$) weight all frequency bins equally. Because speech energy follows a natural $1/f$ spectral roll-off (low frequencies contain $80\%\text{--}90\%$ of total acoustic energy), an unweighted loss permits the network to sacrifice high-frequency fricatives and transients in exchange for a fractional improvement in low-frequency vowel energy.

Option C introduces an **Auditory Masking Threshold (AMT)** weight vector $\mathbf{w}(f)$ combined with an **asymmetric focal penalty** to prioritize transient recovery without modifying the network architecture.

### 5.2 Mathematical Formulation

$$\mathcal{L}_{\text{AMT}} = \frac{1}{T \cdot F} \sum_{t=1}^T \sum_{f=1}^F \mathbf{w}(f) \cdot \Phi\big( |\hat{S}(t, f)|^c, |S(t, f)|^c \big)$$

#### 1. Frequency Pre-Emphasis Weight Vector:
$$\mathbf{w}(f) = 1.0 + \gamma \cdot \log_{10}\left( 1 + \frac{f}{f_0} \right), \quad \gamma = 1.5, \, f_0 = 1000\text{ Hz}$$
This amplifies high-frequency gradient backpropagation by up to $+6.5\text{ dB}$ across $2\text{--}8\text{ kHz}$.

#### 2. Asymmetric Focal Penalty ($\Phi$):
Over-suppression of clean speech (speech cancellation) is perceptually much more offensive than slight under-suppression of noise:
$$\Phi(\hat{A}, A) = \begin{cases} 
\mu \cdot (\hat{A} - A)^2, & \hat{A} < A \quad \text{(Speech Attenuation Penalty, } \mu = 2.0\text{)} \\ 
(\hat{A} - A)^2, & \hat{A} \ge A \quad \text{(Residual Noise Penalty, } \mu = 1.0\text{)} 
\end{cases}$$

---

## 6. Strategic Comparison & Roadmap

| Dimension | User Innovation: SM-DM | Option A: MetricGAN+ | Option B: Native Decoupled | Option C: AMT Focal Loss |
| :--- | :---: | :---: | :---: | :---: |
| **Primary Target** | ERB Phase Smearing | PESQ / STOI Maximization | Architectural Purity | Spectral Tilt & Muffling |
| **Parameter Impact** | **$0$ (89.77k)** | $0$ inference (+180k train) | **+62 params (89.83k)** | **$0$ (89.77k)** |
| **Compute Overhead** | Zero | Zero inference | Zero | Zero |
| **Checkpoints** | **100% Compatible** | Requires retraining | Requires retraining | Requires retraining |
| **Implementation** | 10 lines of PyTorch | High (surrogate loop) | Medium (new head) | Low (loss function) |
| **Risk Profile** | Ultra-Low | Medium (surrogate drift) | Low | Low |

### Recommended Action Plan:
1. **Immediate Step:** Apply **SM-DM (User Innovation)** directly to `duofilter_best_model.ckpt` and run the VoiceBank+DEMAND test set. Validate the immediate PESQ/STOI differential resulting purely from the restoration of high-frequency noisy phase.
2. **Next Retraining Iteration:** When ready to retrain on the full DNS dataset, combine **Option B (Native Decoupled Heads)** with **Option C (AMT Focal Loss)** to establish a unified, stable training run with optimal gradient flow.
