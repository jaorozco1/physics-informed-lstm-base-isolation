# Codes of the revised manuscript

Optimized implementation of ModIDL and the eleven identification methods used for comparison. All of them use the records in `../data`, the acceleration of the table as input (except SSI), and the six floor accelerations as output. ModIDL also fits the displacements, which are obtained by double integration of the accelerations.

```bash
cd revision
pip install -r requirements.txt
python modidl_jax.py --record ICA140          # baseline: 2.5 to 12 min per record on a desktop CPU
python slope_error.py runs/ICA140_base_nm2_hd64_phismooth0.2_cnn1_s0.npz
python sweep_methods.py ICA140 DSI360         # DSI with a window of 3.6 s
```

Records: `CNP100`, `LAC100`, `SP100`, `ICA50`, `ICA100`, `ICA140`.

| File | Content |
|---|---|
| `modidl_jax.py` | ModIDL (JAX): smoothness term of the mode shapes and options of the sensitivity analysis |
| `slope_error.py` | NRMSE and error of the slope of the isolation loop for ModIDL |
| `sweep_methods.py` | Other methods with several window or memory lengths, same error |
| `subspace.py`, `okid.py` | DSI (also used by RSI with a forgetting factor) and OKID-ERA |
| `sfdd.py` | SFDD and STSFDD |
| `frequency_domain.py` | STTF, wavelet FRF, SSI, segmented ARX, TVARX with B-splines |
| `common.py`, `loop.py`, `data.py` | Choice of modes, reconstruction of the loop, records |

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
