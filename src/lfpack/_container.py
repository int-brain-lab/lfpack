"""
Flat, random-access HDF5 container for lfpack codec chunks (format version 2).

Format 1 stored every 8 s codec chunk as its own HDF5 group, with a float32 U_scaled
per chunk and ~9.5 kB of HDF5 object overhead.  Format 2 concatenates the chunks into
flat datasets plus a per-chunk table, and stores the spatial factors in one shared
basis per scale, since the spatial subspace of a recording barely moves over a session:

    /<recording>/<scale>/codec/
        chunk_table   (n_chunks,) compound: rank, n_kept, vh_cols, ns_original,
                      ns_extended, left_overlap, cr_svd, cr_wp, cr_total, rmse
        basis         (nc, m) float32   top-m eigenvectors of sum_j U_j U_jᵀ / ‖U_j‖²_F
                      over the chunks' U_scaled (every chunk weighs the same)
        u_values      (sum m * rank,) float16   C_j = Bᵀ U_scaled_j, unit-norm columns,
                      C-order (m, rank)
        u_norms       (sum rank,) float32   column norms of Bᵀ U_scaled_j
        vh_deltas     (sum n_kept,) uint16|uint32  first differences of the flat
                      Vh_hat indices, restarted at every chunk (so the first value of
                      a chunk is its absolute first index)
        vh_values     (sum n_kept,) float32

The decoder uses U_scaled_j ≈ basis @ C_j * u_norms_j.  Offsets are the cumulative sums
of ``m * rank``, ``rank`` and ``n_kept``, so reading one codec chunk touches one or two
HDF5 storage chunks per dataset: random access is kept.  The basis only needs the
U_scaled of every chunk before writing, not a second pass over the data.

At write time, Vh_hat coefficients whose synthesis function is zero over the central
(written) samples are dropped: they only reconstruct guard-band samples that the
decoder trims anyway, so the decoded output is unchanged.
"""

from __future__ import annotations

import functools

import numpy as np
import pywt

FORMAT_VERSION = 2
# Shared spatial basis size: m = 24-48 decode alike on the IBL benchmark, m = 16 loses SNR.
BASIS_SIZE = 32
# Elements per HDF5 storage chunk of the flat datasets (64 kB of float32), about one
# codec chunk's worth of coefficients: a random read decompresses at most a few of them.
_STORAGE_CHUNK = 16384
_CHUNK_TABLE_DTYPE = np.dtype(
    [
        ("rank", np.uint16),
        ("n_kept", np.uint32),
        ("vh_cols", np.uint32),
        ("ns_original", np.int32),
        ("ns_extended", np.int32),
        ("left_overlap", np.int32),
        ("cr_svd", np.float32),
        ("cr_wp", np.float32),
        ("cr_total", np.float32),
        ("rmse", np.float32),
    ]
)


@functools.lru_cache(maxsize=32)
def central_slot_mask(ns_extended, left_overlap, ns_original, wavelet, maxlevel, time_domain=False):
    """
    Flag the Vh_hat columns that contribute to the central (written) samples.

    Parameters
    ----------
    ns_extended : int
        Number of samples the chunk was compressed over (written chunk + guard bands).
    left_overlap : int
        Guard-band samples on the left of the written chunk.
    ns_original : int
        Number of written samples.
    wavelet : str
        Wavelet-packet family used by the codec.
    maxlevel : int
        Wavelet-packet decomposition level used by the codec.
    time_domain : bool
        True when Vh_hat holds time-domain rows (codec run with ``alpha == 0``).

    Returns
    -------
    ndarray of bool, (vh_cols,)
        True where the column's synthesis function is non-zero on
        ``[left_overlap, left_overlap + ns_original)``.  Read-only (cached).
    """
    center = slice(left_overlap, left_overlap + ns_original)
    if time_domain:
        mask = np.zeros(ns_extended, dtype=bool)
        mask[center] = True
    else:
        wp = pywt.WaveletPacket(data=np.zeros(ns_extended), wavelet=wavelet, maxlevel=maxlevel)
        nodes = wp.get_level(maxlevel, "natural")
        sizes = [len(node.data) for node in nodes]
        mask = np.zeros(sum(sizes), dtype=bool)
        j = 0
        # synthesis is linear: coefficient j contributes coeff × (reconstruction of a unit
        # impulse in slot j), so an impulse that is exactly zero on the center can be dropped
        for node, size in zip(nodes, sizes):
            for i in range(size):
                for nd, sz in zip(nodes, sizes):
                    nd.data = np.zeros(sz)
                node.data[i] = 1.0
                mask[j] = np.any(wp.reconstruct(update=False)[:ns_extended][center] != 0)
                j += 1
    mask.flags.writeable = False
    return mask


def shared_basis(u_scaled, basis_size):
    """
    Per-recording spatial basis from the chunks' U_scaled.

    Parameters
    ----------
    u_scaled : sequence of ndarray (nc, rank_j)
        U_scaled (U · s) of every codec chunk.
    basis_size : int
        Number of basis vectors m (clipped to nc).

    Returns
    -------
    ndarray (nc, m), float32
        Orthonormal columns: the top-m eigenvectors of sum_j U_j U_jᵀ / ‖U_j‖²_F, so every
        chunk weighs the same whatever its amplitude.  All-zero (muted) chunks are skipped.
    """
    nc = np.asarray(u_scaled[0]).shape[0]
    gram = np.zeros((nc, nc))
    for u in u_scaled:
        u = np.asarray(u, dtype=np.float64)
        energy = np.sum(u**2)
        if energy > 0:
            gram += u @ u.T / energy
    w, v = np.linalg.eigh(gram)
    return np.ascontiguousarray(v[:, np.argsort(w)[::-1][: min(basis_size, nc)]], dtype=np.float32)


def project_on_basis(u_scaled, basis):
    """
    Spatial coefficients of one chunk in the shared basis.

    Parameters
    ----------
    u_scaled : ndarray (nc, rank)
        U_scaled of the chunk.
    basis : ndarray (nc, m), float32
        Shared basis from ``shared_basis``.

    Returns
    -------
    c : ndarray (m, rank), float16
        Unit-norm columns of Bᵀ U_scaled (zero columns stay zero).
    norms : ndarray (rank,), float32
        Column norms of Bᵀ U_scaled; the decoder uses ``basis @ c * norms``.
    """
    c = basis.astype(np.float64).T @ np.asarray(u_scaled, dtype=np.float64)
    norms = np.linalg.norm(c, axis=0)
    c = np.divide(c, norms, out=np.zeros_like(c), where=norms > 0)
    return c.astype(np.float16), norms.astype(np.float32)


def write_codec(scale_group, results, wavelet, maxlevel, basis_size=BASIS_SIZE):
    """
    Write compressed chunks to ``<scale_group>/codec`` in format 2.

    Parameters
    ----------
    scale_group : h5py.Group
        The ``/<recording>/<scale>`` group; its ``meta`` child gets ``format_version``.
    results : sequence of dict
        One dict per codec chunk, in time order, with keys ``U_scaled`` (nc, r),
        ``vh_indices`` (flat indices into Vh_hat), ``vh_values``, ``vh_shape``,
        ``ns_original``, ``ns_extended``, ``left_overlap``, ``alpha``, ``cr_svd``,
        ``cr_wp``, ``cr_total``, ``rmse``.
    wavelet : str
        Wavelet-packet family used by the codec.
    maxlevel : int
        Wavelet-packet decomposition level used by the codec.
    basis_size : int
        Number of shared spatial basis vectors m (clipped to nc).  The chunk-table ``rmse``
        and ``cr_*`` fields are those of the per-chunk codec, before the projection.
    """
    basis = shared_basis([res["U_scaled"] for res in results], basis_size)
    table = np.zeros(len(results), dtype=_CHUNK_TABLE_DTYPE)
    u_parts, norm_parts, delta_parts, value_parts = [], [], [], []
    for ci, res in enumerate(results):
        rank, vh_cols = (int(x) for x in res["vh_shape"])
        mask = central_slot_mask(
            int(res["ns_extended"]),
            int(res["left_overlap"]),
            int(res["ns_original"]),
            wavelet,
            maxlevel,
            time_domain=float(res["alpha"]) == 0.0,
        )
        idx = np.asarray(res["vh_indices"], dtype=np.int64)
        order = np.argsort(idx, kind="stable")
        idx, values = idx[order], np.asarray(res["vh_values"], dtype=np.float32)[order]
        keep = mask[idx % vh_cols]
        idx, values = idx[keep], values[keep]
        c, norms = project_on_basis(res["U_scaled"], basis)
        u_parts.append(c.ravel())
        norm_parts.append(norms)
        delta_parts.append(np.diff(idx, prepend=0))
        value_parts.append(values)
        table[ci] = (
            rank,
            idx.size,
            vh_cols,
            res["ns_original"],
            res["ns_extended"],
            res["left_overlap"],
            res["cr_svd"],
            res["cr_wp"],
            res["cr_total"],
            res["rmse"],
        )

    deltas = np.concatenate(delta_parts) if delta_parts else np.zeros(0, np.int64)
    delta_dtype = np.uint16 if deltas.size == 0 or deltas.max() <= np.iinfo(np.uint16).max else np.uint32
    cg = scale_group.create_group("codec")
    cg.create_dataset("chunk_table", data=table)
    cg.create_dataset("basis", data=basis)
    for name, parts, dtype in (
        ("u_values", u_parts, np.float16),
        ("u_norms", norm_parts, np.float32),
        ("vh_deltas", [deltas], delta_dtype),
        ("vh_values", value_parts, np.float32),
    ):
        data = np.concatenate(parts).astype(dtype) if parts else np.zeros(0, dtype)
        kw = dict(chunks=(min(_STORAGE_CHUNK, data.size),), compression="gzip", shuffle=True) if data.size else {}
        cg.create_dataset(name, data=data, **kw)
    scale_group["meta"].attrs["format_version"] = FORMAT_VERSION
    scale_group["meta"].attrs["basis_size"] = basis.shape[1]


class CodecReader:
    """
    Random-access reader of the format-2 ``codec`` group of one scale.

    Parameters
    ----------
    scale_group : h5py.Group
        The ``/<recording>/<scale>`` group of an open file.
    """

    def __init__(self, scale_group):
        self._cg = scale_group["codec"]
        self._alpha = float(scale_group["meta"].attrs["alpha"])
        self._epsilon = float(scale_group["meta"].attrs["epsilon"])
        self.table = self._cg["chunk_table"][()]
        rank = self.table["rank"].astype(np.int64)
        self._basis = self._cg["basis"][()]
        self._u_offsets = np.concatenate([[0], np.cumsum(rank * self._basis.shape[1])])
        self._norm_offsets = np.concatenate([[0], np.cumsum(rank)])
        self._vh_offsets = np.concatenate([[0], np.cumsum(self.table["n_kept"].astype(np.int64))])

    def __len__(self):
        return self.table.size

    def iter_u_scaled(self):
        """Yield ``(U_scaled, ns_original)`` for every chunk without reading wavelet coefficients."""
        basis = self._basis
        u_vals = self._cg["u_values"][()]
        u_norms = self._cg["u_norms"][()]
        ranks = self.table["rank"].astype(np.int64)
        ns_orig = self.table["ns_original"].astype(np.int64)
        for ci in range(self.table.size):
            r = int(ranks[ci])
            c = u_vals[self._u_offsets[ci] : self._u_offsets[ci + 1]].reshape(-1, r).astype(np.float32)
            norms = u_norms[self._norm_offsets[ci] : self._norm_offsets[ci + 1]]
            yield (basis @ c) * norms, int(ns_orig[ci])

    def chunk(self, ci):
        """
        Load one codec chunk.

        Parameters
        ----------
        ci : int
            Chunk index.

        Returns
        -------
        dict
            Keyword arguments for ``lfpack.LFPCompressed``.
        """
        row = self.table[ci]
        rank = int(row["rank"])
        c = self._cg["u_values"][self._u_offsets[ci] : self._u_offsets[ci + 1]].reshape(-1, rank)
        norms = self._cg["u_norms"][self._norm_offsets[ci] : self._norm_offsets[ci + 1]]
        u_scaled = (self._basis @ c.astype(np.float32)) * norms
        v0, v1 = self._vh_offsets[ci], self._vh_offsets[ci + 1]
        flat = np.cumsum(self._cg["vh_deltas"][v0:v1], dtype=np.int64)
        Vh_hat = np.zeros((rank, int(row["vh_cols"])), dtype=np.float32)
        Vh_hat.ravel()[flat] = self._cg["vh_values"][v0:v1]
        return dict(
            U_scaled=u_scaled,
            Vh_hat=Vh_hat,
            ns_original=int(row["ns_original"]),
            epsilon=self._epsilon,
            alpha=self._alpha,
            cr_svd=float(row["cr_svd"]),
            cr_wp=float(row["cr_wp"]),
            cr_total=float(row["cr_total"]),
            left_overlap=int(row["left_overlap"]),
            ns_extended=int(row["ns_extended"]),
        )
