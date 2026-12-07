# Milestone 10B: Synthetic denoising comparison

This experiment compares three stationary spectral denoising methods on synthetic
mono signals with known clean references, additive noise, and active intervals.
The objective is to reduce background noise while preserving waveform shape,
timing, and weak harmonics. The results inform integration into Simulok 0.2.0.

## 1. Files and reproduction

| File | Purpose |
| --- | --- |
| [01_denoising_validation.ipynb](01_denoising_validation.ipynb) | Checks unit-gain STFT reconstruction, noise-frame selection, and noise profile shape and validity. |
| [02_denoising_comparison.ipynb](02_denoising_comparison.ipynb) | Validates the synthetic inputs and metrics, runs the comparison, and includes visual and listening examples. |
| [denoising.py](denoising.py) | STFT and inverse STFT, noise-frame selection, noise profile estimation, and spectral gains. |
| [synthetic_signals.py](synthetic_signals.py) | Clean references, activity masks, and reproducible noise at target SNRs. |
| [metrics.py](metrics.py) | Noise attenuation, signal fidelity, and timing metrics. |
| [results/denoising_results.csv](results/denoising_results.csv) | Saved results with 744 rows and 20 columns. |

Use the existing Simulok development environment and a Jupyter frontend with
the Simulok kernel. The saved run used Python 3.11.18. The notebooks use NumPy,
SciPy, Matplotlib, and IPython from the existing environment.

1. Set the notebook working directory to `experiments/denoising/` so that the
   local Python modules resolve and the output path is relative to this directory.
2. Run notebook 01 from top to bottom for the validation checks. Then run
   notebook 02 from top to bottom for the comparison. Both notebooks generate
   their own inputs.
3. Notebook 02 rewrites `results/denoising_results.csv` in section 7.3.
   Read the saved CSV to inspect the existing measurements. Processing times
   can vary by machine and run.

## 2. Experimental configuration

| Item | Setting |
| --- | --- |
| Sampling and STFT | 48 kHz mono, 1,024-sample Hann window and FFT, 256-sample hop (75% overlap) |
| Reference signals | S01: 3 kHz AM tone. S02: the same tone with harmonics. S03: 1.5–4 kHz AM linear chirp. S04: the same chirp with harmonics. |
| Pulse structure | Three 0.2 s pulses in each 2 s waveform, with different raised-cosine attack and release durations |
| Weak harmonics | H2 at −20 dB and H3 at −40 dB in relative amplitude |
| Noise and input SNR | White Gaussian and approximately $1/f$ pink noise, scaled to 10, 20, or 30 dB SNR over active samples |
| Random seeds | 42–46 |
| Compared settings | Three methods at maximum attenuation limits of 6 and 12 dB |

The 120 noisy inputs ($4 \times 2 \times 3 \times 5$) and four noise-free
controls each use six method/limit combinations. The CSV contains 720 noisy
runs and 24 controls. Each combination uses the same input and noise profile
within a given condition. Noise-free controls use unit gain.

## 3. Spectral methods

Let $X_{km}$ be the complex STFT coefficient at frequency bin $k$ and frame
$m$, and let $P=|X_{km}|^2$. The stationary noise estimate $N_k$ is the mean
of $|X_{km}|^2$ over eligible frames. A frame is eligible only if its entire
window lies inside the original recording and outside the active intervals
expanded by 10 ms on both sides. This excludes artificial zeros from both
boundary extension and additional end padding, which could bias the profile
downward, and reduces signal leakage into the estimate.

| Method | Amplitude gain before clipping |
| --- | --- |
| Stationary soft spectral gating | Apply the logistic sigmoid to $(R_{\mathrm{dB}}-T)/s$, where $R_{\mathrm{dB}}=10\log_{10}(P/N_k)$, threshold $T=3$ dB, and softness $s=2$ dB. |
| Spectral Wiener filtering | Estimate clean power $S=\max(P-N_k,0)$ and use $S/(S+N_k)$. |
| Power spectral subtraction | Estimate clean power $S=\max(P-\alpha N_k,0)$ and use $\sqrt{S/P}$, with subtraction factor $\alpha=1.0$. |

The implementation uses positive numerical floors where needed. Each real
gain is clipped to $[10^{-A/20},1]$ for maximum attenuation $A$ in decibels,
then multiplied into the complex STFT before inversion. The gain preserves
coefficient phase. There is no additional time or frequency smoothing.

## 4. Evaluation metrics

The notebook estimates a gain mask from the noisy mixture and applies that
same mask to the mixture, clean reference, additive noise, and isolated
harmonics. With the mask held fixed, the processed clean signal and residual
noise sum to the denoised mixture. This yields separate measures of noise
reduction and signal distortion.

- **Noise reduction.** Active and inactive attenuation compare input and
  residual noise energy using $10\log_{10}(E_\mathrm{in}/E_\mathrm{out})$.
  SI-SDR improvement is output minus input zero-mean scale-invariant SDR
  against the clean reference.
- **Signal fidelity.** Waveform distortion is the error L2 norm divided by
  the clean reference norm, expressed as a percentage. Other metrics measure
  the change in the central 90% spectral energy bandwidth, active Hilbert
  envelope correlation, active RMS change in dB, and global cross-correlation
  lag in samples. Harmonic energy change is measured separately for H1–H3
  on S02 and S04. Negative values indicate attenuation.
- **Processing time.** The reported time includes the shared mixture
  analysis and the method's gain calculation and reconstruction. Reference
  reconstructions and metric calculations are excluded.

## 5. Main results

Each row summarizes 120 noisy runs. Values are medians except for maximum
distortion. The H3 median uses the 60 runs with harmonic references.

| Method | Limit (dB) | Active attenuation (dB) | Inactive attenuation (dB) | SI-SDR gain (dB) | Distortion, median / max (%) | H3 change (dB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Soft spectral gating | 6 | 4.38 | 4.54 | 4.48 | 0.171 / 1.382 | −2.54 |
| Soft spectral gating | 12 | 5.85 | 6.05 | 5.99 | 0.220 / 1.739 | −3.08 |
| Wiener | 6 | 4.67 | 4.83 | 4.75 | 0.194 / 1.751 | −3.11 |
| Wiener | 12 | 6.26 | 6.49 | 6.40 | 0.231 / 2.072 | −3.72 |
| Power spectral subtraction | 6 | 3.47 | 3.56 | 3.54 | 0.143 / 1.251 | −2.09 |
| Power spectral subtraction | 12 | 4.35 | 4.42 | 4.41 | 0.187 / 1.586 | −2.48 |

Wiener produced the greatest median noise attenuation and SI-SDR improvement
at both limits. Power spectral subtraction had the lowest waveform distortion
and the least median H3 attenuation at both limits. Gating had the least
median H2 attenuation. At 12 dB, gating fell below the preliminary −3 dB H3
preservation criterion in 30 of 60 harmonic runs. Across all 24 noise-free
controls, maximum distortion was approximately $2.10\times10^{-14}$% and
measured global lag was zero.

The separate exploratory comparison used one S04 white-noise mixture at
10 dB SNR. Increasing the gating limit from 12 to 24 dB raised active noise
attenuation from 5.92 to 6.42 dB and increased H3 loss from 8.93 to 10.91 dB.
The 18 and 24 dB settings were outside the factorial comparison and the CSV.

## 6. Integration decisions and limitations

- Integrate all three methods into Simulok 0.2.0. Denoising remains disabled
  by default. When enabled, default to stationary soft spectral gating
  with a configurable maximum attenuation of 12 dB.
- Use a gating threshold of 3 dB, softness of 2 dB, and a spectral
  subtraction factor of 1.0. Keep the full-window exclusion of padded
  frames and frames overlapping the expanded active intervals. Use
  the existing dependencies and apply no additional smoothing.
- The selected default balances noise reduction with signal preservation
  on this test set. Weak harmonics can still be attenuated, and musical
  noise may become audible at stronger settings. The stationary estimate
  requires eligible noise-only frames and depends on accurate activity
  annotations.
- The synthetic signals and noise conditions cover a limited range.
  Natural recordings, nonstationary noise, individual attack preservation,
  acoustic localization, and individual identification remain unvalidated.
