"""Spatial-codec LFP drift estimation and Kriging drift correction.

Two independent, composable capabilities (pure NumPy/SciPy, no PyTorch/DREDGE dependency):

1. ``estimate_drift`` — estimates rigid or non-rigid vertical probe drift [µm] directly from
   an ``lfpack`` archive's per-chunk SVD spatial factors ``U_scaled`` (zero wavelet-packet
   decompression). Because the SVD temporal rows ``Vh`` are orthonormal, the chunk-averaged
   energy of any linear spatial operator ``L`` depends only on ``L @ U_scaled``. Same-column
   vertical bipolar RMS (avoiding NP1's checkerboard offset), spatial band-passing (DoG
   20–200 µm), cubic upsampling, and global DREDGE-style cross-correlation + MAP solve
   recover IBL AP drift to ~4 µm median RMSE in ~0.2 s per 1.5 h recording.

2. ``apply_drift`` / ``kriging_weights`` — corrects probe drift using 2-D exponential Kriging
   (the weighted-sum interpolation of pykilosort / iblsorter). Also integrates with
   ``LFPackReader(..., drift=...)`` to warp ``U_scaled`` before wavelet synthesis.

Sign convention
---------------
Matches ONE / IBL ``pykilosort`` ``drift.um``: positive ``um`` means the probe moved toward
larger ``y`` relative to tissue, so tissue landmarks appear at ``y - um`` on the probe and
drift-corrected LFP queries the observed signal at ``y - um``.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from scipy import linalg as la
from scipy.interpolate import RegularGridInterpolator, interp1d
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist


@dataclasses.dataclass
class DriftEstimate:
    """Rigid or non-rigid probe drift trajectory in IBL ``drift.um`` sign convention.

    Attributes
    ----------
    times : ndarray (nt,), float64
        Session-clock timestamps [s], strictly increasing.
    um : ndarray (nt,) or (nt, nd), float32
        Estimated probe displacement [µm]. 1-D for rigid drift; 2-D ``(nt, nd)`` for
        non-rigid drift aligned with ``depths``.
    depths : ndarray (nd,) or None, float32
        Depth anchor positions [µm] for non-rigid drift, or ``None`` for rigid drift.
    """

    times: np.ndarray
    um: np.ndarray
    depths: np.ndarray | None = None

    def __post_init__(self):
        self.times = np.asarray(self.times, dtype=np.float64)
        self.um = np.asarray(self.um, dtype=np.float32)
        if self.times.ndim != 1 or self.times.size == 0:
            raise ValueError(f"times must be a non-empty 1-D array, got shape {self.times.shape}")
        if self.depths is None:
            if self.um.ndim != 1 or self.um.shape[0] != self.times.size:
                raise ValueError(f"rigid um must have shape ({self.times.size},), got {self.um.shape}")
        else:
            self.depths = np.asarray(self.depths, dtype=np.float32).ravel()
            if self.um.ndim != 2 or self.um.shape != (self.times.size, self.depths.size):
                raise ValueError(
                    f"non-rigid um must have shape ({self.times.size}, {self.depths.size}), got {self.um.shape}"
                )

    @property
    def rigid(self) -> bool:
        """True if this estimate is depth-independent (rigid)."""
        return self.depths is None

    def at(self, t, y=None) -> np.ndarray:
        """Evaluate drift [µm] at time(s) ``t`` [s] and (for non-rigid) depth(s) ``y`` [µm].

        Out-of-range ``t`` and ``y`` are clamped to the boundary values. When ``t`` is scalar
        and ``y`` is 1-D ``(nc,)``, returns shape ``(nc,)``. When both ``t`` ``(nt,)`` and
        ``y`` ``(nc,)`` are 1-D, returns the ``(nt, nc)`` grid.
        """
        t_arr = np.asarray(t, dtype=np.float64)
        t_cl = np.clip(t_arr, self.times[0], self.times[-1])
        if self.rigid:
            out = np.interp(t_cl, self.times, self.um).astype(np.float32)
            if y is None:
                return out
            y_arr = np.asarray(y, dtype=np.float32)
            if t_arr.ndim == 0:
                return np.broadcast_to(out, y_arr.shape).copy()
            return np.broadcast_to(out[:, None], (t_arr.size, y_arr.size)).copy()

        if y is None:
            raise ValueError("y (depth in µm) is required to evaluate a non-rigid DriftEstimate")
        y_arr = np.asarray(y, dtype=np.float64)
        y_cl = np.clip(y_arr, float(self.depths[0]), float(self.depths[-1]))
        rgi = RegularGridInterpolator((self.times, self.depths.astype(np.float64)), self.um.astype(np.float64))
        if t_arr.ndim == 0 and y_arr.ndim == 0:
            return np.float32(rgi([[float(t_cl), float(y_cl)]])[0])
        if t_arr.ndim == 0:
            pts = np.column_stack([np.full(y_cl.size, float(t_cl)), y_cl.ravel()])
            return rgi(pts).reshape(y_arr.shape).astype(np.float32)
        if y_arr.ndim == 0:
            pts = np.column_stack([t_cl.ravel(), np.full(t_cl.size, float(y_cl))])
            return rgi(pts).reshape(t_arr.shape).astype(np.float32)
        tt, yy = np.meshgrid(t_cl.ravel(), y_cl.ravel(), indexing="ij")
        return rgi(np.column_stack([tt.ravel(), yy.ravel()])).reshape(t_cl.size, y_cl.size).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Drift estimation from lfpack spatial SVD factors (zero WP decompression)
# ---------------------------------------------------------------------------


def _bipolar_pairs(x: np.ndarray, y: np.ndarray):
    """Same-column adjacent vertical channel pairs ``(i_lo, i_hi)`` grouped by midpoint depth.

    Grouping by rounded lateral ``x`` keeps differences strictly vertical within each column
    (40 µm on NP1's staggered checkerboard, 15 µm on NP2), avoiding alternating lateral offsets.
    """
    x_key = np.round(np.asarray(x, dtype=np.float64), 1)
    y = np.asarray(y, dtype=np.float64)
    lo_list, hi_list, ymid_list = [], [], []
    for xval in np.unique(x_key):
        idx = np.flatnonzero(x_key == xval)
        if idx.size < 2:
            continue
        idx = idx[np.argsort(y[idx])]
        lo_list.append(idx[:-1])
        hi_list.append(idx[1:])
        ymid_list.append(0.5 * (y[idx[:-1]] + y[idx[1:]]))
    if not lo_list:
        raise ValueError("Need at least two channels in the same column to compute vertical bipolar RMS")
    lo = np.concatenate(lo_list)
    hi = np.concatenate(hi_list)
    ymid = np.round(np.concatenate(ymid_list), 2)
    y_unique, inv = np.unique(ymid, return_inverse=True)
    counts = np.bincount(inv).astype(np.float32)
    return lo, hi, y_unique.astype(np.float32), inv, counts


def _codec_bipolar_profile(reader) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract chunk-level same-column bipolar RMS directly from ``U_scaled`` (no WP decode)."""
    geom = reader.geometry_full
    lo, hi, y_unique, inv, counts = _bipolar_pairs(geom["x"], geom["y"])
    n_chunks = reader._n_chunks
    n_y = y_unique.size

    bp_rms = np.zeros((n_y, n_chunks), dtype=np.float32)
    chunk_rms = np.zeros(n_chunks, dtype=np.float32)
    centers = np.zeros(n_chunks, dtype=np.float64)
    pos = 0
    for ci, (u_scaled, ns_c) in enumerate(reader._codec.iter_u_scaled()):
        ns_eff = max(int(ns_c), 1)
        u = u_scaled.astype(np.float32, copy=False)
        chunk_rms[ci] = float(np.median(np.sqrt(np.sum(u**2, axis=1) / ns_eff)))
        diff_e = np.sum((u[hi] - u[lo]) ** 2, axis=1) / ns_eff
        bp_rms[:, ci] = np.sqrt(np.bincount(inv, weights=diff_e, minlength=n_y) / counts)
        centers[ci] = pos + 0.5 * ns_c
        pos += ns_c

    times = np.asarray(reader._sample_to_time(centers), dtype=np.float64)
    med = float(np.median(chunk_rms))
    valid = chunk_rms > 0.1 * med if med > 0 else np.ones(n_chunks, dtype=bool)
    return times, y_unique, bp_rms, valid


def _make_windows(y: np.ndarray, rigid: bool, win_step_um: float, win_scale_um: float):
    """Build rigid or Gaussian non-rigid depth windows ``(B, D)`` and centers ``(B,)``."""
    if rigid:
        return np.ones((1, y.size), dtype=np.float32), np.array([float(np.mean(y))], dtype=np.float32)
    y0, y1 = float(y[0]), float(y[-1])
    margin = min(0.5 * win_scale_um, 0.25 * (y1 - y0))
    if y1 - y0 <= 2 * margin:
        centers = np.array([0.5 * (y0 + y1)], dtype=np.float32)
    else:
        n_win = max(1, int(np.floor((y1 - y0 - 2 * margin) / win_step_um)) + 1)
        centers = np.linspace(y0 + margin, y1 - margin, n_win, dtype=np.float32)
    sigma = win_scale_um / 2.0
    wins = np.exp(-0.5 * ((y[None, :] - centers[:, None]) / sigma) ** 2).astype(np.float32)
    wins[wins < 1e-5] = 0.0
    return wins, centers


def _xcorr_windows(
    feat: np.ndarray, windows: np.ndarray, bin_um: float, max_disp_um: float
) -> tuple[np.ndarray, np.ndarray]:
    """Pairwise weighted normalized cross-correlation over integer depth lags (pure NumPy)."""
    n_d, n_t = feat.shape
    n_b = windows.shape[0]
    max_lag = max(1, int(max_disp_um // bin_um))
    ds = np.zeros((n_b, n_t, n_t), dtype=np.float32)
    cs = np.full((n_b, n_t, n_t), -np.inf, dtype=np.float32)

    for b in range(n_b):
        nz = np.flatnonzero(windows[b] > 0)
        s0, s1 = int(nz[0]), int(nz[-1]) + 1
        w_full = windows[b, s0:s1]
        fa_full = feat[s0:s1]  # (K, T)

        b0 = max(0, s0 - max_lag)
        b1 = min(n_d, s1 + max_lag)
        fb_full = feat[b0:b1]  # (M, T)
        k_len, m_len = fa_full.shape[0], fb_full.shape[0]
        # lag l shifts template a relative to b: a[i] matches b[i + (s0 - b0) + l]
        offset = s0 - b0
        c_best = cs[b]
        d_best = ds[b]

        for lag in range(-max_lag, max_lag + 1):
            sh = offset + lag
            a_lo = max(0, -sh)
            a_hi = min(k_len, m_len - sh)
            if a_hi - a_lo < 4:
                continue
            w = w_full[a_lo:a_hi, None]
            w_sum = float(w.sum())
            if w_sum <= 0:
                continue
            wn = w / w_sum

            a = fa_full[a_lo:a_hi]
            b_sl = fb_full[a_lo + sh : a_hi + sh]
            ac = a - (wn * a).sum(axis=0, keepdims=True)
            bc = b_sl - (wn * b_sl).sum(axis=0, keepdims=True)
            va = (wn * ac * ac).sum(axis=0, keepdims=True)
            vb = (wn * bc * bc).sum(axis=0, keepdims=True)
            au = np.divide(ac, np.sqrt(va), out=np.zeros_like(ac), where=va > 1e-18)
            bu = np.divide(bc, np.sqrt(vb), out=np.zeros_like(bc), where=vb > 1e-18)

            # C[i, j] = corr(a[:, i], b[:, j]) at shift lag (displacement = -lag * bin_um)
            corr = (wn * au).T @ bu
            better = corr > c_best
            c_best[better] = corr[better]
            d_best[better] = -lag * bin_um

        c_best[~np.isfinite(c_best)] = 0.0
    return ds, cs


def _laplacian(n: int, lambd: float, eps: float, ridge_mask: np.ndarray | None = None) -> np.ndarray:
    """Discrete 1-D temporal Laplacian + diagonal ridge (matching DREDGE prior)."""
    diag = np.full(n, lambd + eps, dtype=np.float64) if ridge_mask is None else lambd + eps * ridge_mask
    lap = np.diag(diag)
    lap[0, 0] -= 0.5 * lambd
    lap[-1, -1] -= 0.5 * lambd
    idx = np.arange(n - 1)
    lap[idx, idx + 1] = -0.5 * lambd
    lap[idx + 1, idx] = -0.5 * lambd
    return lap


def _thomas_solve(ds: np.ndarray, us: np.ndarray, lambda_t: float, lambda_s: float, eps: float = 1e-3) -> np.ndarray:
    """Block-tridiagonal MAP displacement solver (DREDGE objective, pure NumPy/SciPy)."""
    ds = np.asarray(ds, dtype=np.float64)
    us = np.asarray(us, dtype=np.float64)
    n_b, n_t, _ = ds.shape

    had_w = (us > 0).any(axis=2).astype(np.float64)
    had_w[~had_w.any(axis=1)] = 1.0

    def _neg_h(u):
        h = -u - u.T
        h[np.diag_indices(n_t)] += u.sum(1) + u.sum(0)
        return h

    def _rhs(u, d):
        ud = u * d
        return ud.sum(1) - ud.sum(0)

    if n_b == 1 or lambda_s == 0:
        p = np.zeros((n_b, n_t), dtype=np.float64)
        for b in range(n_b):
            mat = _laplacian(n_t, lambda_t, eps, had_w[b]) + _neg_h(us[b])
            p[b] = la.solve(mat, _rhs(us[b], ds[b]), assume_a="pos")
        return p

    ls_diag = np.full(n_b, float(lambda_s))
    ls_diag[[0, -1]] = 0.5 * lambda_s
    ls_off = _laplacian(n_t, -0.5 * lambda_s, 0.0)

    gammas, ys = [], []
    for b in range(n_b):
        ab = _laplacian(n_t, lambda_t, eps, had_w[b]) + _laplacian(n_t, ls_diag[b], eps, had_w[b]) + _neg_h(us[b])
        rhs = _rhs(us[b], ds[b])
        if b > 0:
            ab = ab - ls_off @ gammas[b - 1]
            rhs = rhs - ls_off @ ys[b - 1]
        if b < n_b - 1:
            res = la.solve(ab, np.column_stack([ls_off, rhs]))
            gammas.append(res[:, :n_t])
            ys.append(res[:, n_t])
        else:
            ys.append(la.solve(ab, rhs))

    xs = [None] * n_b
    xs[-1] = ys[-1]
    for b in range(n_b - 2, -1, -1):
        xs[b] = ys[b] - gammas[b] @ xs[b + 1]
    return np.vstack(xs)


def estimate_drift(
    source,
    *,
    recording: str | None = None,
    scale: int = 0,
    rigid: bool = True,
    max_disp_um: float = 160.0,
    bin_um: float = 4.0,
    mincorr: float = 0.7,
    lambda_t: float | None = None,
    lambda_s: float = 15.0,
    win_step_um: float = 400.0,
    win_scale_um: float = 800.0,
    smooth_lo_um: float = 20.0,
    smooth_hi_um: float = 200.0,
) -> DriftEstimate:
    """Estimate rigid or non-rigid vertical probe drift directly from ``lfpack`` spatial SVD factors.

    Reads only ``U_scaled`` (zero wavelet-packet decompression).

    Parameters
    ----------
    source : LFPackReader or path-like or file-like
        Open ``LFPackReader``, or an HDF5 path/file-like opened temporarily.
    recording : str or None
        Recording key when *source* is a path/file-like.
    scale : int
        Resolution level when *source* is a path/file-like (default 0).
    rigid : bool
        If True (default), estimate one probe-wide displacement per codec chunk.
        If False, estimate depth-resolved non-rigid drift on Gaussian windows.
    max_disp_um : float
        Maximum pairwise lag searched [µm] (default 160).
    bin_um : float
        Cubic-upsampled depth grid spacing [µm] (default 4).
    mincorr : float
        Minimum pairwise correlation retained in the MAP solve (default 0.7).
    lambda_t : float or None
        Temporal smoothness weight (default 10 rigid, 15 non-rigid).
    lambda_s : float
        Spatial coupling weight across non-rigid depth windows (default 15).
    win_step_um, win_scale_um : float
        Non-rigid Gaussian window spacing and width [µm] (defaults 400, 800).
    smooth_lo_um, smooth_hi_um : float
        Spatial Difference-of-Gaussians band-pass sigmas [µm] on log bipolar RMS
        (defaults 20, 200; set ``smooth_hi_um=0`` to disable high-pass).

    Returns
    -------
    DriftEstimate
        Estimated drift in IBL ``drift.um`` sign convention, centered to zero mean per depth.
    """
    from lfpack._core import LFPackReader

    owns = not isinstance(source, LFPackReader)
    reader = LFPackReader(source, recording=recording, scale=scale) if owns else source
    try:
        times, y_mid, bp_rms, valid = _codec_bipolar_profile(reader)
    finally:
        if owns:
            reader.close()

    if valid.sum() < 2:
        zeros = np.zeros(times.size, dtype=np.float32) if rigid else np.zeros((times.size, 1), dtype=np.float32)
        return DriftEstimate(times=times, um=zeros, depths=None if rigid else np.array([float(np.mean(y_mid))]))

    dy = float(np.median(np.diff(y_mid)))
    log_bp = np.log(bp_rms[:, valid] + 1e-9)
    feat = gaussian_filter1d(log_bp, sigma=smooth_lo_um / dy, axis=0) if smooth_lo_um > 0 else log_bp
    if smooth_hi_um > 0:
        feat = feat - gaussian_filter1d(log_bp, sigma=smooth_hi_um / dy, axis=0)

    y_hi = np.arange(float(y_mid[0]), float(y_mid[-1]) + 1e-6, bin_um, dtype=np.float32)
    f_up = interp1d(y_mid, feat, axis=0, kind="cubic")(y_hi).astype(np.float32)

    windows, win_centers = _make_windows(y_hi, rigid=rigid, win_step_um=win_step_um, win_scale_um=win_scale_um)
    ds, cs = _xcorr_windows(f_up, windows, bin_um=bin_um, max_disp_um=max_disp_um)
    us = np.where(cs >= mincorr, cs * cs, 0.0)
    lt = (10.0 if rigid else 15.0) if lambda_t is None else float(lambda_t)
    # Negate DREDGE tissue displacement to match IBL/ONE drift.um sign convention
    p_valid = -_thomas_solve(ds, us, lambda_t=lt, lambda_s=0.0 if rigid else float(lambda_s))
    p_valid -= p_valid.mean(axis=1, keepdims=True)

    # Interpolate across any muted/saturated chunks back to full chunk timeline
    p_full = np.vstack([np.interp(times, times[valid], p_valid[b]) for b in range(p_valid.shape[0])])
    if rigid:
        return DriftEstimate(times=times, um=p_full[0].astype(np.float32), depths=None)
    return DriftEstimate(times=times, um=p_full.T.astype(np.float32), depths=win_centers)


# ---------------------------------------------------------------------------
# 2. Drift application via 2-D Kriging weighted sum (iblsorter / pykilosort)
# ---------------------------------------------------------------------------


def _as_xy(geometry) -> np.ndarray:
    """Coerce ``{'x': ..., 'y': ...}`` dict or ``(nc, 2)`` array to float64 ``(nc, 2)``."""
    if isinstance(geometry, dict):
        return np.column_stack([geometry["x"], geometry["y"]]).astype(np.float64)
    xy = np.asarray(geometry, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError(f"geometry must be a dict with 'x'/'y' or (nc, 2) array, got shape {xy.shape}")
    return xy


class _KrigingCache:
    """Caches the Cholesky factor of ``K_xx + reg * I`` for repeated shifts on one geometry."""

    def __init__(self, geometry, sigma_um: float = 20.0, p: float = 1.0, reg: float = 1e-6):
        self.xy = _as_xy(geometry)
        self.y_min = float(self.xy[:, 1].min())
        self.y_max = float(self.xy[:, 1].max())
        self.sigma_um = float(sigma_um)
        self.p = float(p)
        kxx = np.exp(-((cdist(self.xy, self.xy) / self.sigma_um) ** self.p))
        kxx[np.diag_indices_from(kxx)] += float(reg)
        self._cho = la.cho_factor(kxx, check_finite=False)

    def weights(self, shift_um, border_mode: str = "clip") -> np.ndarray:
        """Return ``(nc, nc)`` float32 Kriging matrix querying ``y - shift_um``."""
        shift = np.broadcast_to(np.asarray(shift_um, dtype=np.float64), (self.xy.shape[0],))
        if np.all(shift == 0):
            return np.eye(self.xy.shape[0], dtype=np.float32)
        y_q = self.xy[:, 1] - shift
        inside = (y_q >= self.y_min) & (y_q <= self.y_max)
        if border_mode == "clip":
            y_q = np.clip(y_q, self.y_min, self.y_max)
            norm_mask = np.ones_like(inside)
        elif border_mode == "zero":
            norm_mask = inside
        else:
            raise ValueError(f"border_mode must be 'clip' or 'zero', got {border_mode!r}")

        dst = np.column_stack([self.xy[:, 0], y_q])
        kyx = np.exp(-((cdist(dst, self.xy) / self.sigma_um) ** self.p))
        w = la.cho_solve(self._cho, kyx.T, check_finite=False).T
        row_sum = w.sum(axis=1, keepdims=True)
        w = np.divide(w, row_sum, out=np.zeros_like(w), where=(np.abs(row_sum) > 1e-12) & norm_mask[:, None])
        if border_mode == "zero":
            w[~inside] = 0.0
        return w.astype(np.float32)


def kriging_weights(
    geometry,
    shift_um,
    *,
    sigma_um: float = 20.0,
    p: float = 1.0,
    reg: float = 1e-6,
    border_mode: str = "clip",
) -> np.ndarray:
    """Compute the 2-D Kriging spatial interpolation matrix ``W`` (pykilosort / iblsorter).

    For an ``(nc, ns)`` array ``x``, ``W @ x`` shifts channels by ``-shift_um`` along ``y``
    (or ``x @ W.T`` for ``(ns, nc)`` traces). At ``shift_um == 0``, ``W`` is the identity.

    Parameters
    ----------
    geometry : dict or ndarray (nc, 2)
        Probe channel coordinates in µm (``{'x': ..., 'y': ...}`` or ``(nc, 2)``).
    shift_um : float or ndarray (nc,)
        Vertical probe displacement [µm] in IBL ``drift.um`` sign convention.
    sigma_um : float
        Exponential kernel length scale [µm] (default 20).
    p : float
        Kernel exponent (default 1.0, matching pykilosort / SpikeInterface).
    reg : float
        Diagonal Tikhonov regularization on ``K_xx`` (default 1e-6).
    border_mode : {'clip', 'zero'}
        How to handle query depths outside ``[y_min, y_max]`` (default ``'clip'``).

    Returns
    -------
    ndarray (nc, nc), float32
    """
    return _KrigingCache(geometry, sigma_um=sigma_um, p=p, reg=reg).weights(shift_um, border_mode=border_mode)


def apply_drift(
    data: np.ndarray,
    drift: DriftEstimate,
    geometry,
    times: np.ndarray,
    *,
    sigma_um: float = 20.0,
    p: float = 1.0,
    reg: float = 1e-6,
    border_mode: str = "clip",
    chunk_s: float | None = None,
) -> np.ndarray:
    """Apply drift correction to decoded ``(n_samples, n_channels)`` LFP traces via 2-D Kriging.

    Parameters
    ----------
    data : ndarray (ns, nc)
        LFP voltage traces in ``LFPackReader`` / ``spikeglx.Reader`` layout.
    drift : DriftEstimate
        Rigid or non-rigid drift trajectory (from ``estimate_drift`` or ONE ``drift.um``).
    geometry : dict or ndarray (nc, 2)
        Probe channel coordinates in µm.
    times : ndarray (ns,)
        Session-clock timestamps [s] for each row of *data*.
    sigma_um, p, reg, border_mode
        Forwarded to ``kriging_weights``.
    chunk_s : float or None
        Time bin duration [s] over which the Kriging matrix is held constant.
        ``None`` (default) uses the native bins of ``drift.times``.

    Returns
    -------
    ndarray (ns, nc), float32
    """
    data = np.asarray(data, dtype=np.float32)
    times = np.asarray(times, dtype=np.float64)
    if data.ndim != 2 or times.ndim != 1 or data.shape[0] != times.size:
        raise ValueError(f"Expected data (ns, nc) and times (ns,), got {data.shape} and {times.shape}")

    cache = _KrigingCache(geometry, sigma_um=sigma_um, p=p, reg=reg)
    y = cache.xy[:, 1]
    if chunk_s is not None:
        edges = np.arange(times[0], times[-1] + chunk_s, chunk_s)
        bin_centers = 0.5 * (edges[:-1] + edges[1:])
    elif drift.times.size == 1:
        edges = np.array([-np.inf, np.inf])
        bin_centers = drift.times
    else:
        mids = 0.5 * (drift.times[:-1] + drift.times[1:])
        edges = np.concatenate([[-np.inf], mids, [np.inf]])
        bin_centers = drift.times

    bin_ids = np.clip(np.searchsorted(edges, times, side="right") - 1, 0, bin_centers.size - 1)
    out = np.empty_like(data)
    for b in np.unique(bin_ids):
        mask = bin_ids == b
        w = cache.weights(drift.at(float(bin_centers[b]), y), border_mode=border_mode)
        out[mask] = data[mask] @ w.T
    return out
