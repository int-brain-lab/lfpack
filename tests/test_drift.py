"""Unit tests for lfpack drift estimation (rigid / non-rigid) and Kriging drift application."""

import tempfile
import unittest
from pathlib import Path

import neuropixel
import numpy as np

import lfpack


def _drifting_lfp_h5(tmp_dir, shift_fn, nc=64, n_chunks=12, chunk=256, fs=250.0, mute_chunk=None):
    """Synthesize a multi-chunk NP1-geometry LFP archive with known probe drift ``shift_fn(t, y)``.

    Under IBL ``drift.um`` sign convention, when the probe moves by ``+d`` along ``y``,
    a stationary brain-tissue pattern ``g(y_tissue)`` is sampled at ``y_tissue = y + d``,
    equivalently appearing at ``y_obs = y - d`` on the probe (so querying at ``y - d``
    restores ``g(y)``).
    """
    h_full = neuropixel.trace_header(version=1)
    h = {k: np.asarray(v)[:nc] for k, v in h_full.items()}
    y = h["y"].astype(np.float64)

    # Rich multi-scale stationary spatial anatomy: sharp localized peaks along depth
    rng = np.random.default_rng(42)
    centers = np.linspace(y.min() + 120.0, y.max() - 120.0, 6)
    widths = np.array([35.0, 50.0, 30.0, 45.0, 35.0, 40.0])
    amps = np.array([1.2, 0.9, 1.5, 1.0, 1.3, 0.8])

    def tissue_profile(y_pos):
        # Returns (nc, 6) spatial modes anchored in tissue coordinates
        return np.column_stack([a * np.exp(-0.5 * ((y_pos - c) / w) ** 2) for c, w, a in zip(centers, widths, amps)])

    ns_total = n_chunks * chunk
    data = np.zeros((nc, ns_total), dtype=np.float32)
    t_all = np.arange(ns_total, dtype=np.float64) / fs
    # 6 independent broadband-ish temporal waveforms (orthogonalized per chunk)
    freqs = np.array([3.0, 7.0, 13.0, 21.0, 31.0, 43.0])
    for ci in range(n_chunks):
        if mute_chunk is not None and ci == mute_chunk:
            continue
        s0, s1 = ci * chunk, (ci + 1) * chunk
        t_mid = (s0 + 0.5 * chunk) / fs
        d_um = shift_fn(t_mid, y)
        # Stationary tissue pattern evaluated at probe position y_tissue = y + d_um
        modes = tissue_profile(y + d_um)  # (nc, 6)
        t_c = t_all[s0:s1]
        phases = rng.uniform(0, 2 * np.pi, size=6)
        waves = np.sin(2 * np.pi * freqs[:, None] * t_c[None, :] + phases[:, None])  # (6, chunk)
        data[:, s0:s1] = (modes @ waves).astype(np.float32)

    npy_path = Path(tmp_dir) / "raw.npy"
    np.save(npy_path, data.T)  # (ns, nc) time-first for compress_to_h5
    h5_path = Path(tmp_dir) / "drifting.h5"
    lfpack.compress_to_h5(
        npy_path,
        h5_path,
        recording="rec0",
        h=h,
        chunk=chunk,
        overlap=32,
        epsilon=20.0,
        alpha=2.5,
        fs=fs,
        n_jobs=1,
    )
    return h5_path, h, data


class TestDriftEstimateContainer(unittest.TestCase):
    def test_rigid_at_interpolation_and_clamping(self):
        d = lfpack.DriftEstimate(times=np.array([0.0, 10.0, 20.0]), um=np.array([0.0, 20.0, 10.0]))
        self.assertTrue(d.rigid)
        self.assertAlmostEqual(float(d.at(5.0)), 10.0, places=5)
        self.assertAlmostEqual(float(d.at(-5.0)), 0.0, places=5)
        self.assertAlmostEqual(float(d.at(50.0)), 10.0, places=5)
        out = d.at(5.0, y=np.array([100.0, 200.0, 300.0]))
        np.testing.assert_allclose(out, [10.0, 10.0, 10.0], atol=1e-5)

    def test_nonrigid_at_scalar_and_grid(self):
        d = lfpack.DriftEstimate(
            times=np.array([0.0, 10.0]),
            um=np.array([[0.0, 0.0], [10.0, 30.0]]),
            depths=np.array([100.0, 300.0]),
        )
        self.assertFalse(d.rigid)
        self.assertAlmostEqual(float(d.at(10.0, 200.0)), 20.0, places=5)
        # Scalar t, vector y -> (nc,)
        np.testing.assert_allclose(d.at(10.0, np.array([50.0, 200.0, 500.0])), [10.0, 20.0, 30.0], atol=1e-5)
        # Vector t, vector y -> (nt, nc)
        grid = d.at(np.array([0.0, 5.0, 10.0]), np.array([100.0, 300.0]))
        self.assertEqual(grid.shape, (3, 2))
        np.testing.assert_allclose(grid[1], [5.0, 15.0], atol=1e-5)
        with self.assertRaises(ValueError):
            d.at(5.0)

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            lfpack.DriftEstimate(times=np.array([0.0, 1.0]), um=np.array([0.0]))
        with self.assertRaises(ValueError):
            lfpack.DriftEstimate(times=np.array([0.0, 1.0]), um=np.zeros((2, 3)), depths=np.array([0.0, 1.0]))


class TestEstimateDrift(unittest.TestCase):
    def test_rigid_recovery_and_muted_chunk(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 60 um peak-to-peak linear drift over 16 chunks (with chunk 5 muted)
            def true_shift(t, y):
                return np.full_like(y, 60.0 * (t / 16.0 - 0.5))

            h5_path, _, _ = _drifting_lfp_h5(tmp, true_shift, nc=96, n_chunks=16, chunk=256, fs=256.0, mute_chunk=5)
            est = lfpack.estimate_drift(h5_path, recording="rec0", rigid=True, bin_um=2.0, mincorr=0.5, lambda_t=2.0)
            self.assertTrue(est.rigid)
            self.assertEqual(est.um.shape, (16,))

            expected = np.array([float(true_shift(t, np.array([0.0]))[0]) for t in est.times])
            expected -= expected.mean()
            est_c = est.um - est.um.mean()
            corr = float(np.corrcoef(est_c, expected)[0, 1])
            rmse = float(np.sqrt(np.mean((est_c - expected) ** 2)))
            self.assertGreater(corr, 0.98, f"rigid corr {corr:.3f} too low")
            self.assertLess(rmse, 4.0, f"rigid rmse {rmse:.2f} um too high")

    def test_nonrigid_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Depth-dependent drift: 0 um at bottom -> +50 um at top over time
            def true_shift(t, y):
                frac_y = (y - y.min()) / max(y.max() - y.min(), 1.0)
                return 50.0 * (t / 16.0 - 0.5) * frac_y

            h5_path, _, _ = _drifting_lfp_h5(tmp, true_shift, nc=160, n_chunks=16, chunk=256, fs=256.0)
            with lfpack.LFPackReader(h5_path, recording="rec0") as sr:
                est = lfpack.estimate_drift(
                    sr,
                    rigid=False,
                    bin_um=4.0,
                    mincorr=0.5,
                    lambda_t=5.0,
                    lambda_s=5.0,
                    win_step_um=300.0,
                    win_scale_um=500.0,
                )
            self.assertFalse(est.rigid)
            self.assertEqual(est.um.shape[0], 16)
            self.assertGreaterEqual(est.depths.size, 2)
            # Top depth should drift significantly more than bottom depth
            ptp_bot = float(np.ptp(est.um[:, 0]))
            ptp_top = float(np.ptp(est.um[:, -1]))
            self.assertGreater(ptp_top, ptp_bot + 10.0)
            # Overall 2-D correlation against ground truth
            y_all = est.depths
            truth = np.array([true_shift(t, y_all) for t in est.times])
            truth -= truth.mean(axis=0, keepdims=True)
            est_c = est.um - est.um.mean(axis=0, keepdims=True)
            r_2d = float(np.corrcoef(est_c.ravel(), truth.ravel())[0, 1])
            self.assertGreater(r_2d, 0.90, f"non-rigid 2D corr {r_2d:.3f} too low")


class TestApplyDriftAndReader(unittest.TestCase):
    def test_kriging_identity_and_border_modes(self):
        h = neuropixel.trace_header(version=1)
        geom = {"x": h["x"][:32], "y": h["y"][:32]}
        w0 = lfpack.kriging_weights(geom, 0.0)
        np.testing.assert_allclose(w0, np.eye(32), atol=1e-6)

        w_clip = lfpack.kriging_weights(geom, 40.0, border_mode="clip")
        np.testing.assert_allclose(w_clip.sum(axis=1), np.ones(32), atol=1e-5)

        w_zero = lfpack.kriging_weights(geom, 40.0, border_mode="zero")
        # Channels with y - 40 < y_min (first 2 rows = 4 channels) should be zeroed
        np.testing.assert_allclose(w_zero[:4], 0.0, atol=1e-6)
        np.testing.assert_allclose(w_zero[4:].sum(axis=1), np.ones(28), atol=1e-5)

    def test_apply_drift_and_reader_equivalence(self):
        with tempfile.TemporaryDirectory() as tmp:

            def true_shift(t, y):
                return np.full_like(y, 40.0 * (t / 8.0 - 0.5))

            h5_path, h, _ = _drifting_lfp_h5(tmp, true_shift, nc=64, n_chunks=8, chunk=256, fs=256.0)
            t_chunks = (np.arange(8) + 0.5) * 256.0 / 256.0
            drift = lfpack.DriftEstimate(times=t_chunks, um=np.array([40.0 * (t / 8.0 - 0.5) for t in t_chunks]))

            # 1) Compare on-the-fly reader drift correction vs standalone apply_drift on decoded traces
            with lfpack.LFPackReader(h5_path, recording="rec0") as sr_raw:
                raw = sr_raw[:, :]
                times = sr_raw.times
                geom = sr_raw.geometry_full

            standalone = lfpack.apply_drift(raw, drift, geom, times)

            with lfpack.LFPackReader(h5_path, recording="rec0", drift=drift) as sr_corr:
                on_the_fly = sr_corr[:, :]
                # Verify toggling drift back to None restores raw reads
                sr_corr.drift = None
                restored = sr_corr[:, :]

            np.testing.assert_allclose(on_the_fly, standalone, atol=1e-4, rtol=1e-4)
            np.testing.assert_allclose(restored, raw, atol=1e-6)

            # 2) Verify drift correction dramatically reduces temporal variance of spatial RMS profile
            interior = slice(8, 56)
            rms_raw = np.sqrt(np.mean(raw.reshape(8, 256, 64) ** 2, axis=1))[:, interior]
            rms_cor = np.sqrt(np.mean(on_the_fly.reshape(8, 256, 64) ** 2, axis=1))[:, interior]
            var_raw = float(np.mean(np.var(rms_raw, axis=0)))
            var_cor = float(np.mean(np.var(rms_cor, axis=0)))
            self.assertLess(var_cor, 0.25 * var_raw, f"drift correction failed ({var_cor} vs {var_raw})")

            # 3) Works cleanly with bin_channels=2
            with lfpack.LFPackReader(h5_path, recording="rec0", bin_channels=2, drift=drift) as sr_bin:
                binned = sr_bin[:, :]
            self.assertEqual(binned.shape, (8 * 256, 32))
            expected_binned = on_the_fly.reshape(-1, 32, 2).sum(axis=2)
            np.testing.assert_allclose(binned, expected_binned, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
