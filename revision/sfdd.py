"""Seismic Frequency Domain Decomposition (SFDD) and its short-time extension (STSFDD).

Python port of Hernández, Pinto, Bazaes, Orozco & Astroza, "Seismic Frequency Domain
Decomposition (SFDD) and its applications for disaggregated modal time-frequency
representations" (in press). Step and equation numbers refer to that article.

The FRF is estimated with a MISO ARX model per output (na = nb = order, nk = 0, least squares).

    1  FRF matrix H(w), No x Ni, by ARX
    2  equivalent CMIF matrix  G(w) = H H^H                         (Eq.3)
    3  SVD of G; sqrt of its singular values = singular values of H  (Eq.4)
    4  peaks of SV1 (and SV2 for closely spaced modes) -> f_n, complex shapes -> real (Eqs.5-8)
    5  per-input SV = |H(:,i)|                                       (Eqs.9-10)
    6  influence vector r_i from H(:,i) at low frequency             (Eq.11, "legacy")
    7  participation factors Gamma and seismic-normalized shapes Gamma*phi (Eqs.12-21)
    +  refinement (Eq.23): fit H(:,i)(w) = r_i + sum_n phi_n Gamma_ni T_n(w) on bands around each
       mode plus a low band; Gamma and r linear (variable projection), (f, xi) bounded nonlinear LS.

Outputs must be ABSOLUTE accelerations and inputs ground accelerations, same units. Hz, ratio.
"""
import os
# OpenBLAS with many threads makes the ~600x600 eigh used by the ARX solve ~300x slower (11 s vs
# 0.04 s on a 32-core machine). Cap it unless the caller already chose; must precede numpy.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks


# --------------------------------------------------------------------------------- step 1 ------
def _lagmat(x, K, first_lag, K0):
    """Columns x[t-first_lag-k], k = 0..K-1, for rows t = K0 .. N-1."""
    idx = np.arange(K0, len(x))[:, None] - (first_lag + np.arange(K))[None, :]
    return x[idx]


class ARXSweep:
    """MISO ARX per output: A(q) y_d = sum_i B_i(q) u_i, deg A = order, order taps in each B_i, nk = 0.

    Normal-equation blocks are built once for the largest order and sub-selected for smaller ones,
    so an order sweep costs one Gram matrix per output. All orders use rows t >= K_max."""

    def __init__(self, y, u, K_max, rcond=1e-12):
        self.No, self.Ni, self.K_max, self.rcond = y.shape[1], u.shape[1], K_max, rcond
        self.sy, self.su = y.std(0) + 1e-30, u.std(0) + 1e-30     # conditioning; undone in frf()
        y, u = y / self.sy, u / self.su
        U = np.hstack([_lagmat(u[:, i], K_max, 0, K_max) for i in range(self.Ni)])
        self.G, self.b = [], []
        for d in range(self.No):
            Phi = np.hstack([-_lagmat(y[:, d], K_max, 1, K_max), U])
            self.G.append(Phi.T @ Phi)
            self.b.append(Phi.T @ y[K_max:, d])

    def coeffs(self, K):
        if getattr(self, "_cache", (None,))[0] == K:
            return self._cache[1]
        self._cache = (K, self._coeffs(K))
        return self._cache[1]

    def _coeffs(self, K):
        Km = self.K_max
        c = np.concatenate([np.arange(K)] + [Km + i * Km + np.arange(K) for i in range(self.Ni)])
        a = np.zeros((self.No, K)); b = np.zeros((self.No, self.Ni, K))
        for d in range(self.No):
            w, V = np.linalg.eigh(self.G[d][np.ix_(c, c)])
            keep = w > self.rcond * w.max()                          # truncated-SVD solve
            th = V[:, keep] @ ((V[:, keep].T @ self.b[d][c]) / w[keep])
            a[d], b[d] = th[:K], th[K:].reshape(self.Ni, K)
        return a, b

    def frf(self, K, freq, Fs):
        """H (L, No, Ni) at freq [Hz]."""
        a, b = self.coeffs(K)
        z = np.exp(-2j * np.pi * np.asarray(freq)[:, None] / Fs * np.arange(K + 1)[None, :])
        A = 1 + z[:, 1:] @ a.T
        H = np.einsum("lk,dik->ldi", z[:, :K], b) / A[:, :, None]
        return H * (self.sy[None, :, None] / self.su[None, None, :])


# ----------------------------------------------------------------------------- steps 2-6 -------
def real_shape(v):
    """Eqs.6-8: rotate so the largest-amplitude component has zero phase, keep the real part."""
    return np.real(v * np.exp(-1j * np.angle(v[np.argmax(np.abs(v))])))


def mac(a, b):
    return np.abs(np.vdot(a, b)) ** 2 / (np.vdot(a, a).real * np.vdot(b, b).real + 1e-300)


def cmif(H):
    """Steps 2-3: singular values (L, Ni) and vectors (L, No, Ni) of H; SV_j(G) = S_j(H)^2."""
    U, S, _ = np.linalg.svd(H, full_matrices=False)
    return S, U


def detect_peaks(freq, H, fmin, fmax, prom_db=1.5, sv2_db=10.0, mac_dup=0.8, df_dup=0.01, min_ratio=0.02,
                 f_dup=0.005):
    """Step 4 candidates: SV1 peaks, plus SV2 peaks within sv2_db of SV1 (closely spaced modes,
    SV2's vector at the same bin), plus peaks of each per-input SV (step 5). Peaks below
    min_ratio of the in-band SV1 maximum are ignored. Duplicates
    (|df|/f < f_dup, or |df|/f < df_dup and MAC > mac_dup) keep the strongest."""
    S, U = cmif(H)
    band = (freq >= fmin) & (freq <= fmax)
    floor = min_ratio * S[band, 0].max()
    curves = [(S[:, j], U[:, :, j]) for j in range(S.shape[1])]
    curves += [(np.linalg.norm(H[:, :, i], axis=1), H[:, :, i]) for i in range(H.shape[2])]
    cand = []
    for j, (s, vec) in enumerate(curves):
        sdb = 20 * np.log10(s + 1e-300)
        for p in find_peaks(sdb, prominence=prom_db)[0]:
            if not band[p] or s[p] < floor or (j == 1 and sdb[p] < 20 * np.log10(S[p, 0]) - sv2_db):
                continue
            cand.append((s[p], freq[p], real_shape(vec[p]), p, j))
    cand.sort(key=lambda c: -c[0])
    kept = []
    for c in cand:
        if all(not (abs(c[1] - k[1]) / k[1] < f_dup or (abs(c[1] - k[1]) / k[1] < df_dup and mac(c[2], k[2]) > mac_dup))
               for k in kept):
            kept.append(c)
    kept.sort(key=lambda c: c[1])
    if not kept:
        return np.zeros(0), np.zeros((H.shape[1], 0)), np.zeros(0)
    f = np.array([c[1] for c in kept])
    phi = np.array([c[2] / np.linalg.norm(c[2]) for c in kept]).T
    xi0 = np.array([halfpower_xi(freq, curves[c[4]][0], c[3]) for c in kept])
    return f, phi, xi0


def halfpower_xi(freq, s, p):
    """Initial damping, half-power bandwidth of one SV curve at bin p (7th step)."""
    lvl = s[p] / np.sqrt(2); i = j = p
    while i > 0 and s[i] > lvl: i -= 1
    while j < len(s) - 1 and s[j] > lvl: j += 1
    return float(np.clip((freq[j] - freq[i]) / (2 * freq[p]), 0.003, 0.2))


def influence_vector(H, freq, band):
    """Step 6 (Eq.11): real part of H(:,i) averaged over a quasi-static band, (No, Ni)."""
    sel = (freq >= band[0]) & (freq <= band[1])
    return np.real(H[sel].mean(0))


# ----------------------------------------------------------------------- step 7 + refinement ---
def T_abs(w, f, xi):
    """Modal FRF of an absolute-acceleration output per unit Gamma*phi: W^2/(wn^2 - W^2 + 2j xi wn W)."""
    W = 2 * np.pi * w[:, None]; wn = 2 * np.pi * f[None, :]
    return W ** 2 / (wn ** 2 - W ** 2 + 2j * xi[None, :] * wn * W)


def refine(Hfun, f0, xi0, phi, band_r, k_xi=6.0, delta_min=0.05, lim_f=0.02, lim_xi=(0.25, 4.0),
           xi_abs=(0.001, 0.25), free_shapes=True, npts=60, nlow=30):
    """Eq.23 by variable projection. Hfun(w) -> (L, No, Ni). Returns refined f, xi, Gamma, phi, r.

    Bands and bounds: half-width max(k_xi*xi, delta_min)*f
    around each mode, f within +-lim_f of its initial value, xi within lim_xi times its initial
    value and inside xi_abs. With free_shapes the residue vector Gamma_ni*phi_n
    is a free real vector per mode and input; phi_n and Gamma_n are then its rank-1 factors.
    Otherwise phi stays at the peak-picked shape and only Gamma is linear."""
    N = len(f0)
    w = np.unique(np.concatenate([np.linspace(*band_r, nlow)] +
                                 [np.linspace(f * (1 - max(k_xi * x, delta_min)), f * (1 + max(k_xi * x, delta_min)), npts)
                                  for f, x in zip(f0, xi0)]))
    w = w[w > 0]
    Hm = Hfun(w); L, No, Ni = Hm.shape
    sc = np.abs(Hm).reshape(-1, Ni).max(0) + 1e-30                  # per-input scale of the residual
    Hs = Hm / sc[None, None, :]

    if free_shapes:
        # Every (output, input) pair has the same design [T_1..T_N, 1] and its own real unknowns
        # (residues Gamma_ni*phi_dn and r_di): one least-squares solve with No*Ni right-hand sides.
        Yf = Hs.reshape(L, No * Ni)
        Yf = np.vstack([Yf.real, Yf.imag])

        def linear(x):
            C = np.concatenate([T_abs(w, x[:N], x[N:]), np.ones((L, 1))], axis=1)
            A = np.vstack([C.real, C.imag])
            th = np.linalg.lstsq(A, Yf, rcond=None)[0]                # (N+1, No*Ni)
            return th, (A @ th - Yf).ravel()
    else:
        Yx = [np.concatenate([Hs[:, :, i].ravel().real, Hs[:, :, i].ravel().imag]) for i in range(Ni)]
        E = np.tile(np.eye(No), (L, 1))

        def linear(x):
            T = T_abs(w, x[:N], x[N:])
            C = np.concatenate([(T[:, None, :] * phi[None]).reshape(L * No, N), E], axis=1)
            A = np.vstack([C.real, C.imag])
            th = [np.linalg.lstsq(A, y, rcond=None)[0] for y in Yx]
            return th, np.concatenate([A @ t - y for t, y in zip(th, Yx)])

    lo = np.concatenate([f0 * (1 - lim_f), np.maximum(xi0 * lim_xi[0], xi_abs[0])])
    hi = np.concatenate([f0 * (1 + lim_f), np.minimum(xi0 * lim_xi[1], xi_abs[1])])
    hi = np.maximum(hi, lo * 1.001)
    x0 = np.clip(np.concatenate([f0, xi0]), lo * 1.0001, hi * 0.9999)
    sol = least_squares(lambda x: linear(x)[1], x0, bounds=(lo, hi), method="trf", x_scale="jac",
                        max_nfev=40 * (2 * N + 1), xtol=1e-6)
    th, res = linear(sol.x)
    if free_shapes:
        th = th.reshape(N + 1, No, Ni) * sc[None, None, :]
        r = th[N]                                                    # (No, Ni)
        phi_o, Gam = np.zeros((No, N)), np.zeros((N, Ni))
        for n in range(N):                                           # residue (No, Ni) = phi Gamma^T
            Uu, s, Vt = np.linalg.svd(th[n], full_matrices=False)
            phi_o[:, n], Gam[n] = Uu[:, 0], s[0] * Vt[0]
        nrmse = np.linalg.norm(res) / np.linalg.norm(Yf)
    else:
        th = [t * s for t, s in zip(th, sc)]
        r = np.array([t[N:] for t in th]).T
        phi_o, Gam = phi, np.array([t[:N] for t in th]).T
        nrmse = np.linalg.norm(res) / np.linalg.norm(np.concatenate(Yx))
    on_b = np.isclose(sol.x, lo, rtol=1e-4) | np.isclose(sol.x, hi, rtol=1e-4)
    return sol.x[:N], sol.x[N:], Gam, phi_o, r, float(nrmse), on_b[:N]


def sfdd_one(Hfun, freq, fmin, fmax, band_r, prom_db=1.5, xi_max=0.25, xi0_max=0.12, free_shapes=True,
             merge_rel=0.01, lim_f=0.02):
    """Steps 1-7 + Eq.23 for one FRF. A mode whose refined f ends on its +-lim_f bound is dropped
    (it is chasing a neighbour, not a peak). merge_rel: peaks closer than this (relative) with
    MAC > 0.8 are one mode; 0.01 reproduces the validated low-amplitude case, ~0.05 suits short nonlinear records whose SV peaks split into sub-peaks.
    xi0_max: peaks whose half-power damping exceeds it are not modes; raise it
    for damaged or soil-coupled buildings, whose modes are broad. lim_f: the Eq.23 fit keeps f within
    +-lim_f of the peak; a broad peak's summit can sit further from its pole."""
    H = Hfun(freq)
    f0, phi, xi0 = detect_peaks(freq, H, fmin, fmax, prom_db=prom_db, df_dup=merge_rel)
    keep = xi0 <= xi0_max
    f0, phi, xi0 = f0[keep], phi[:, keep], xi0[keep]
    if len(f0) == 0:
        return None
    for _ in range(4):
        f, xi, Gam, phi_r, r, nrmse, onb = refine(Hfun, f0, xi0, phi, band_r, free_shapes=free_shapes, lim_f=lim_f)
        # two poles fitted onto one peak (|df|/f < 0.5 %, tol_f_dup) cancel each other with
        # large opposite residues; drop the one with the larger residue and refit
        o = np.argsort(f); close = np.where(np.diff(f[o]) / f[o][:-1] < 0.005)[0]
        if not len(close):
            break
        a, b = o[close[0]], o[close[0] + 1]
        drop = b if np.linalg.norm(Gam[a]) <= np.linalg.norm(Gam[b]) else a
        f0, phi, xi0 = np.delete(f0, drop), np.delete(phi, drop, axis=1), np.delete(xi0, drop)
    phi = phi_r
    ok = (xi < xi_max) & ~onb
    phi, Gam = phi[:, ok], Gam[ok]
    s = np.sign(phi[np.argmax(np.abs(phi), 0), np.arange(phi.shape[1])]); s[s == 0] = 1
    return dict(f=f[ok], xi=xi[ok], phi=phi * s, Gamma=Gam * s[:, None], r=r, nrmse=nrmse,
                r_legacy=influence_vector(H, freq, band_r))


# ------------------------------------------------------------------- order sweep / stability ---
def sfdd(y, u, Fs, orders=range(50, 305, 5), fmin=0.5, fmax=20.0, df=0.002, band_r=(0.4, 1.2),
         tol=(0.03, 0.10, 0.10), c_frec=0.03, c_mac=0.15, Nmin=15, prom_db=1.5, merge_rel=0.01, xi0_max=0.12,
         lim_f=0.02, verbose=True):
    """SFDD over a sweep of ARX orders, stability diagram and median summary over stable orders.

    y (N, No) absolute accelerations, u (N, Ni) ground accelerations.
    tol = (df/f, dxi/xi, 1-MAC) between consecutive orders. Stable
    poles are clustered across orders (|df|/f < c_frec, 1-MAC < c_mac); a cluster present in
    >= Nmin orders is reported, with medians of f, xi, Gamma and phi over its orders."""
    orders = list(orders)
    freq = np.arange(0, fmax * 1.05, df)
    sw = ARXSweep(y, u, max(orders))
    per = []
    for K in orders:
        R = sfdd_one(lambda w: sw.frf(K, w, Fs), freq, fmin, fmax, band_r, prom_db=prom_db, merge_rel=merge_rel,
                     xi0_max=xi0_max, lim_f=lim_f)
        per.append(R)
        if verbose:
            print(f"  order {K:4d}: {0 if R is None else len(R['f']):2d} poles"
                  + ("" if R is None else f", Eq.23 NRMSE {R['nrmse']:.3f}"), flush=True)
    stable = []
    for o in range(1, len(per)):
        A, B = per[o], per[o - 1]
        if A is None or B is None:
            continue
        for k in range(len(A["f"])):
            if any(abs(A["f"][k] - B["f"][q]) / B["f"][q] < tol[0]
                   and abs(A["xi"][k] - B["xi"][q]) / B["xi"][q] < tol[1]
                   and 1 - mac(A["phi"][:, k], B["phi"][:, q]) < tol[2] for q in range(len(B["f"]))):
                stable.append((o, k))
    clusters = []
    for o, k in sorted(stable, key=lambda p: per[p[0]]["f"][p[1]]):
        P = per[o]
        for c in clusters:
            fc = np.median([per[a]["f"][b] for a, b in c])
            if (abs(P["f"][k] - fc) / fc < c_frec and o not in {a for a, _ in c}
                    and 1 - mac(P["phi"][:, k], per[c[0][0]]["phi"][:, c[0][1]]) < c_mac):
                c.append((o, k)); break
        else:
            clusters.append([(o, k)])
    rows = []
    for c in clusters:
        if len(c) < Nmin:
            continue
        fs = np.array([per[a]["f"][b] for a, b in c]); xs = np.array([per[a]["xi"][b] for a, b in c])
        ph = np.array([per[a]["phi"][:, b] for a, b in c]); gm = np.array([per[a]["Gamma"][b] for a, b in c])
        s = np.sign(ph @ ph[0]); s[s == 0] = 1
        p = np.median(ph * s[:, None], 0)
        rows.append(dict(f=np.median(fs), xi=np.median(xs), N=len(c), sf=fs.std() / fs.mean(),
                         sxi=xs.std() / xs.mean(), phi=p / np.linalg.norm(p), Gamma=np.median(gm * s[:, None], 0)))
    rows.sort(key=lambda r: r["f"])
    out = {k: np.array([r[k] for r in rows]) for k in ("f", "xi", "N", "sf", "sxi")}
    out["phi"] = np.array([r["phi"] for r in rows]).T if rows else np.zeros((y.shape[1], 0))
    out["Gamma"] = np.array([r["Gamma"] for r in rows]) if rows else np.zeros((0, u.shape[1]))
    out["Phi_norm"] = out["phi"][:, :, None] * out["Gamma"][None]
    valid = [R for R in per if R is not None]
    out["r"] = np.median([R["r"] for R in valid], 0)
    out["r_legacy"] = np.median([R["r_legacy"] for R in valid], 0)
    out["orders"], out["per_order"] = np.array(orders), per
    return out


# ------------------------------------------------------------------------------ STSFDD ---------
def _st_window(args):
    y, u, Fs, order, freq, fmin, fmax, band_r, prom_db, merge_rel, xi0_max, lim_f = args
    try:
        sw = ARXSweep(y, u, order)
        return sfdd_one(lambda w: sw.frf(order, w, Fs), freq, fmin, fmax, band_r, prom_db=prom_db,
                        merge_rel=merge_rel, xi0_max=xi0_max, lim_f=lim_f)
    except Exception:
        return None


def stsfdd(y, u, Fs, Tvent=9.0, t_step=0.05, order=125, fmin=1.0, fmax=11.0, band_r=(0.4, 1.0),
           prom_db=1.5, df=0.002, merge_rel=0.01, xi0_max=0.12, lim_f=0.02, workers=None):
    """Short-time SFDD (sec. 4): single-order SFDD on moving windows. Track with `track_modes`."""
    from multiprocessing import Pool
    nw, ns = int(round(Tvent * Fs)), int(round(t_step * Fs))
    starts = list(range(0, y.shape[0] - nw + 1, ns))
    freq = np.arange(0, fmax * 1.05, df)
    jobs = [(y[s:s + nw], u[s:s + nw], Fs, order, freq, fmin, fmax, band_r, prom_db, merge_rel, xi0_max, lim_f)
            for s in starts]
    with Pool(workers) as P:
        win = P.map(_st_window, jobs, chunksize=4)
    return dict(t=np.array([(s + nw / 2) / Fs for s in starts]), win=win, Tvent=Tvent, t_step=t_step, order=order)


def track_modes(ST, f_ref, phi_ref=None, critf=0.10, crit_mac=0.5):
    """Per window and mode, the candidate with |f - f_prev|/f_prev < critf
    and MAC > crit_mac against the previous or the reference shape, taking the highest MAC."""
    f_ref = np.asarray(f_ref, float); M, T = len(f_ref), len(ST["t"])
    f, xi = np.full((T, M), np.nan), np.full((T, M), np.nan)
    f_prev = f_ref.copy()
    ph_ref = [None] * M if phi_ref is None else [phi_ref[:, m] for m in range(M)]
    ph_prev = list(ph_ref)
    for t, R in enumerate(ST["win"]):
        if R is None:
            continue
        used = set()
        for m in range(M):
            best, bmac = None, crit_mac
            for k in range(len(R["f"])):
                if k in used or abs(R["f"][k] - f_prev[m]) / f_prev[m] >= critf:
                    continue
                refs = [p for p in (ph_prev[m], ph_ref[m]) if p is not None]
                mm = max(mac(R["phi"][:, k], p) for p in refs) if refs else 1.0
                if mm > bmac:
                    best, bmac = k, mm
            if best is not None:
                used.add(best)
                f[t, m], xi[t, m] = R["f"][best], R["xi"][best]
                f_prev[m], ph_prev[m] = R["f"][best], R["phi"][:, best]
                if ph_ref[m] is None:
                    ph_ref[m] = R["phi"][:, best]
    return dict(t=ST["t"], f=f, xi=xi, coverage=np.mean(~np.isnan(f), 0))
