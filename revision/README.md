# Codes of the revised manuscript

Optimized implementation of ModIDL and the eleven identification methods used for comparison. All of them use the records in `../data`, the acceleration of the table as input (except SSI), and the six floor accelerations as output (the ARX, RARX, TVARX, and OKID-ERA methods use their first two principal components). ModIDL also fits the displacements, which are obtained by double integration of the accelerations.

```bash
cd revision
pip install -r requirements.txt
python modidl_jax.py --record ICA140          # baseline: 3 to 18 min per record on one thread of a desktop CPU
python slope_error.py runs/ICA140_base_nm2_hd64_phismooth0.2_cnn1_s0.npz
python sweep_methods.py ICA140 DSI360         # DSI with a window of 3.6 s
python figures.py                             # figures from the series in results/
python table1.py run 4                        # all the runs of the sensitivity analysis, 4 at the same time
python table1.py                              # summary of the available runs
```

Records: `CNP100`, `LAC100`, `SP100`, `ICA50`, `ICA100`, `ICA140`.

| File | Content |
|---|---|
| `modidl_jax.py` | ModIDL (JAX): smoothness term of the mode shapes and options of the sensitivity analysis |
| `slope_error.py` | NRMSE and error of the slope of the isolation loop for ModIDL |
| `sdof.py` | SDOF system with an exact tangent stiffness: generation of the records, evaluation of ModIDL, and imposed tangent frequency (instructions in the file) |
| `ltv.py` | Linear system with known time-varying frequencies and damping ratios: generation of the records and errors of the identified parameters |
| `direct_displacement.py` | Integrated displacement of the isolation layer, and error of ModIDL, against the unprocessed GPS positions of the foundation and the transducer of the table (public in DesignSafe) |
| `figures.py` | Responses, frequencies, damping ratios, mode shapes, isolation loops, and tangent stiffness |
| `table1.py` | Sensitivity analysis: runs and summary table |
| `results/` | Identified parameters and reconstructed responses of the six records: baseline configuration, seed 0 |
| `sweep_methods.py` | Other methods with several window or memory lengths, same error |
| `subspace.py`, `okid.py` | DSI (also used by RSI with a forgetting factor) and OKID-ERA |
| `sfdd.py` | SFDD and STSFDD |
| `frequency_domain.py` | STTF, wavelet FRF, SSI, segmented ARX, TVARX with B-splines |
| `common.py`, `loop.py`, `data.py` | Choice of modes, reconstruction of the loop, records |

Mean NRMSE of the six levels (standard deviation over the six records in parentheses), three runs per record:

| Configuration | Acceleration | Displacement | Runs with a frequency at its limit |
|---|---|---|---|
| Baseline: two modes, hd = 64 | 0.072 (0.019) | 0.067 (0.020) | 0 of 18 |
| Weight ratio = 0% (`--rat 0`) | 0.071 (0.018) | 0.187 (0.077) | 0 of 18 |
| Weight ratio = 5% | 0.075 (0.018) | 0.108 (0.043) | 0 of 18 |
| Weight ratio = 10% | 0.071 (0.016) | 0.078 (0.012) | 1 of 18 |
| Weight ratio = 15% | 0.072 (0.020) | 0.077 (0.019) | 0 of 18 |
| Weight ratio = 40% | 0.067 (0.017) | 0.052 (0.017) | 0 of 18 |
| Weight ratio = 80% | 0.072 (0.015) | 0.050 (0.016) | 1 of 18 |
| hd = 32 (`--hd 32`) | 0.095 (0.024) | 0.090 (0.018) | 0 of 18 |
| hd = 128 (`--hd 128`) | 0.062 (0.025) | 0.047 (0.024) | 3 of 18 |
| Three modes (`--nm 3`) | 0.069 (0.015) | 0.066 (0.016) | 7 of 18 |
| Three modes, hd = 128 (`--nm 3 --hd 128`) | 0.056 (0.011) | 0.040 (0.008) | 15 of 18 |

A lower error does not imply a better identification: in some configurations, a frequency can stay at the limit of its range. Check it before using the identified parameters (column `at limit` of `table1.py`).

| Method | `FAMILY` |
|---|---|
| DSI | `DSI` |
| OKID-ERA | `OKID` |
| STSFDD | `STSFDD` |
| RSI | `RSI` |
| RARX, TVARX (moving least squares) | `ARX` |
| Segmented ARX, TVARX (B-splines) | `SEG` |
| STTF | `STTF` |
| Wavelet FRF | `CWT` |
| SSI | `SSI` |

Notes
- The global norm of the gradient is limited to 1 in all the runs (`--clip`). With the limit of the first submission (500), some runs of LAC100 did not converge.
- The loss uses the squared error of each window divided by the variance of the measured signal.
- The channels of the ICA records are stored in the opposite order in `../data`; `data.py` corrects it.
- Results change slightly between runs and computers because of rounding. Seeds are set with `--seed`.

## Meaning of the identified parameters

The identified frequency and damping ratio are equivalent instantaneous modal parameters. They are related to the tangent stiffness and to the dissipated energy, but they are not the values that an eigenvalue analysis of the tangent system would give at each time step. The tangent stiffness is the slope of the reconstructed hysteretic loop, computed after a 5 Hz low-pass filter and without the reversals. `sdof.py` verifies this with a system whose tangent stiffness is known. When the response is governed by the linear modal equation, the identified parameters are the properties of the system, as verified with `ltv.py`.

The options `--ranges 0.8` (or `1.2`) and `--f0 0.5,2.5` of `modidl_jax.py` change the frequency ranges and the initial frequencies. The other methods can also be applied to the numerical systems (e.g., `python sweep_methods.py sint_SP100o DSI360`).

The option `--nodes 10` of `modidl_jax.py` replaces the networks by free values every 0.1 s.
