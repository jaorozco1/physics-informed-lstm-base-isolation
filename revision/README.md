# Codes of the revised manuscript

Optimized implementation of ModIDL and the eleven identification methods used for comparison. All of them use the records in `../data`, the acceleration of the table as input (except SSI), and the six floor accelerations as output (the ARX, RARX, TVARX, and OKID-ERA methods use their first two principal components). ModIDL also fits the displacements, which are obtained by double integration of the accelerations.

```bash
cd revision
pip install -r requirements.txt
python modidl_jax.py --record ICA140          # baseline: 2.5 to 12 min per record on a desktop CPU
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
| Baseline: two modes, hd = 64 | 0.085 (0.039) | 0.074 (0.039) | 0 of 18 |
| Weight ratio = 0% (`--rat 0`) | 0.133 (0.117) | 0.411 (0.620) | 3 of 18 |
| Weight ratio = 5% | 0.099 (0.067) | 0.185 (0.232) | 2 of 18 |
| Weight ratio = 10% | 0.089 (0.042) | 0.087 (0.034) | 1 of 18 |
| Weight ratio = 15% | 0.082 (0.033) | 0.077 (0.033) | 1 of 18 |
| Weight ratio = 40% | 0.080 (0.030) | 0.057 (0.031) | 1 of 18 |
| Weight ratio = 80% | 0.074 (0.026) | 0.041 (0.021) | 0 of 18 |
| hd = 32 (`--hd 32`) | 0.107 (0.030) | 0.097 (0.038) | 0 of 18 |
| hd = 128 (`--hd 128`) | 0.148 (0.140) | 0.145 (0.206) | 6 of 18 |
| Three modes, hd = 128, clipping of 1 (`--nm 3 --hd 128 --clip 1`) | 0.056 (0.011) | 0.040 (0.008) | 15 of 18 |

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
- The loss uses the squared error of each window divided by the variance of the measured signal.
- The channels of the ICA records are stored in the opposite order in `../data`; `data.py` corrects it.
- Results change slightly between runs and computers because of rounding. Seeds are set with `--seed`.

## Meaning of the identified parameters

The identified frequency and damping ratio are equivalent instantaneous modal parameters. They are related to the tangent stiffness and to the dissipated energy, but they are not the values that an eigenvalue analysis of the tangent system would give at each time step. The tangent stiffness is the slope of the reconstructed hysteretic loop, computed after a 5 Hz low-pass filter and without the reversals. `sdof.py` verifies this with a system whose tangent stiffness is known.

The option `--nodes 10` of `modidl_jax.py` replaces the networks by free values every 0.1 s.
