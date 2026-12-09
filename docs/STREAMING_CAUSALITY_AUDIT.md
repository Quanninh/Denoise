# DuoFilter V3 — Streaming Causality & Train/Inference Mismatch Audit

## 1. Executive Summary

This document records causality issues identified in `DuoFilter_V3` when moving from full-utterance offline training/evaluation to low-latency, frame-by-frame real-time streaming (e.g., streaming 16 ms hops into Vosk ASR).

| # | Issue | Location | Severity (Frame-by-Frame Streaming) | Retraining Required? |
| :--- | :--- | :--- | :---: | :---: |
| **1** | **4D `nn.GroupNorm` normalizes across the full time axis `T`** | `Layer.py`, `DuoFilter.py` | **High (Critical)** | **Yes** |
| **2** | **`wav_to_stft` uses `center=True` with default `pad_mode="reflect"`** | `ERBFilterBank.py` | **Low (Boundary only: first/last 16 ms)** | **No (Optional)** |

---

## 2. Issue 1 (Critical): Non-Causal 4D `nn.GroupNorm` Across Time Axis `T`

### Affected Locations
* `code/DuoFilter_V3/model/Layer.py`
  * `CausalDepthwiseConv2d` (line 37): `nn.GroupNorm(...)` applied to `(B, C, T, F)`
  * `CausalDepthwiseConvTranspose2d` (line 70): `nn.GroupNorm(...)` applied to `(B, C, T, F)`
  * `PConv2d` (line 93): `nn.GroupNorm(...)` applied to `(B, C, T, F)`
* `code/DuoFilter_V3/model/DuoFilter.py`
  * `CausalConvGLU` (line 80, line 97): `nn.GroupNorm(...)` applied to `(B, C, T, F)`

*(Note: `ADCB` in `DuoFilter.py` lines 50, 56, 68 already reshapes `(B, C, T, F) -> (B*T, C, F)` before calling `nn.GroupNorm`, so `ADCB` is **already strictly frame-wise causal**.)*

### Root Cause
In PyTorch, `nn.GroupNorm(num_groups=G, num_channels=C)` computes the mean $\mu$ and variance $\sigma^2$ over **all spatial/temporal dimensions** after `C`.

When passed a 4D spectrogram tensor of shape `(B, C, T, F)`:
$$\mu_{b,g},\; \sigma^2_{b,g} = \text{Stats over } \left(\frac{C}{G},\; T,\; F\right)$$

1. **Future-frame leakage during training:** Because statistics are averaged over the entire utterance length $T$, frame $t$ depends on future frames $t+1, \dots, T-1$.
2. **Severe train/inference mismatch during streaming (`T = 1`):**
   * During training (e.g., 3–10 s clips, $T \approx 200\text{–}600$), `GroupNorm` normalizes each channel group against the utterance-level energy distribution (mixing speech and silence frames).
   * During frame-by-frame streaming ($T = 1$), `GroupNorm` can only compute statistics over `(C/G, 1, F)` (a single 16 ms frame). Silent or noise-only frames get rescaled to unit variance, causing **noise pumping, gain instability, and degraded PESQ / ASR (Vosk) accuracy**.

### When a Fix Is Required
* **Offline or long-chunk inference (e.g., 1–2 s buffered segments):** Not strictly required; performance stays close to training.
* **True low-latency streaming (`T = 1` frame per 16 ms hop):** **Must be fixed** before deployment.

### Recommended Fixes (Requires Retraining)

#### Option A: Frame-Wise `GroupNorm` (Drop-in, Zero Extra Parameters)
Apply `GroupNorm` independently per time frame by folding `T` into `B` (matching the existing pattern in `ADCB`):

```python
class FramewiseGroupNorm(nn.Module):
    """Strictly causal per-frame GroupNorm over (C/G, F) for 4D (B, C, T, F) tensors."""
    def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.gn = nn.GroupNorm(num_groups=num_groups, num_channels=num_channels, eps=eps, affine=affine)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T, F = x.shape
        x_bt = x.permute(0, 2, 1, 3).reshape(B * T, C, F)
        out = self.gn(x_bt)
        return out.view(B, T, C, F).permute(0, 2, 1, 3).contiguous()
```
* **Pros:** Strictly causal, batch-size independent, identical output for `T = 1` streaming and full-utterance inference.

#### Option B: `nn.BatchNorm2d` (Best for Edge/CPU Inference Speed)
* **Pros:** At inference (`model.eval()`), `BatchNorm2d` uses frozen running statistics (`running_mean`, `running_var`), making it **100% causal** with zero `T=1` vs. offline mismatch. It can also be folded/fused directly into adjacent `Conv2d` weights during ONNX/TFLite export for zero runtime overhead.
* **Cons:** Requires sufficiently diverse mini-batches during training so running statistics generalize well across SNRs and input gains.

---

## 3. Issue 2 (Low Severity): `center=True` in `wav_to_stft`

### Location
* `code/DuoFilter_V3/model/ERBFilterBank.py` (lines 68–81):
  ```python
  spec = torch.stft(
      wav,
      n_fft=512,
      hop_length=256,
      win_length=512,
      window=window,
      center=True,
      return_complex=True,
  )
  ```

### Technical Analysis (Clarifying the Misconception)
A common concern is that `center=True` leaks future frame $t+1$ throughout the entire utterance and breaks streaming. **This is false for all interior frames ($t \ge 1$):**

* With `n_fft = 512`, `hop_length = 256`, and `center=True`, PyTorch pads `256` samples on the left and `256` samples on the right.
* For every interior frame $t \ge 1$, frame $t$ covers original waveform samples `[256(t-1) .. 256t + 255]` — a **512-sample sliding window** identical to a causal streaming ring buffer (`center=False`), shifted by exactly 1 frame index:
  * `center=True` frame $t=1$ = `x[0 .. 511]` $\equiv$ streaming frame $0$
  * `center=True` frame $t=2$ = `x[256 .. 767]` $\equiv$ streaming frame $1$
* This represents a standard, strictly causal **1-hop (16 ms) framing delay** (32 ms total STFT+iSTFT window), **not** future-frame leakage.

### Actual Impact (Minor Boundary Mismatch Only)
* PyTorch's default `center=True` uses `pad_mode="reflect"`, which mirrors `x[1..256]` into the left pad at `t = 0` and mirrors the tail at `t = T - 1`.
* In real-time streaming, the initial buffer is zero-initialized (`[0..0, x[0..255]]`), so `pad_mode="reflect"` introduces a small mismatch **only on the first 16 ms (`t = 0`) and last 16 ms** of the stream.

### Recommended Handling
* **Do NOT blindly set `center=False`:** With a square-root Hann window (zero at window boundaries), `torch.istft(..., center=False)` will typically raise a **NOLA (Nonzero Overlap-Add)** error.
* **Action needed:**
  * **Existing checkpoints:** No fix or retraining needed.
  * **Future retraining (optional 1-line cleanup):** Keep `center=True` and explicitly set `pad_mode="constant"` (zero-padding) in `torch.stft` for exact 1:1 parity with a zero-initialized streaming buffer even on `t = 0`.

---

## 4. Streaming Deployment Checklist (for Vosk Integration)

To run `DuoFilter_V3` strictly frame-by-frame (`T = 1`, 16 ms hop at 16 kHz) with bit-exact parity to offline evaluation:

1. **Replace 4D `GroupNorm`** in `Layer.py` and `CausalConvGLU` with `FramewiseGroupNorm` or `BatchNorm2d` (and retrain).
2. **Maintain streaming state buffers across hops:**
   * **STFT / iSTFT:** 512-sample input ring buffer (update every 256 samples) + 256-sample overlap-add (OLA) tail buffer.
   * **`enc0` (`CausalSeparableConv2d`, `kt=3`):** 2-frame causal conv history buffer of shape `(B, 9, 2, 128)`.
   * **`ADCB_Temporal_Bottleneck.time_gru`:** Persistent GRU hidden state `h` of shape `(1, B * 16, 64)`.
   * **`CausalConvGLU.dwconv` (`kt=3`):** 2-frame causal conv history buffer of shape `(B, 64, 2, 16)`.
   * **`CausalEmaNorm` (if `use_ema_norm=True`):** Persistent running `(mean, var)` tensors of shape `(B, 3, 128)`.
3. **Optional:** Set `pad_mode="constant"` in `wav_to_stft` if retraining.
