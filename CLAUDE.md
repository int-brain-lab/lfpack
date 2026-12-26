# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

**lfpack** is a lossy LFP (local-field-potential) codec for Neuropixels recordings. It compresses raw `.cbin` LFP binaries into HDF5 files of ~1–3 % of the decimated float32 data, with a preprocessing pipeline followed by adaptive SVD + wavelet-packet thresholding.

## Commands

```bash
# Dev setup
uv sync --group dev
git config core.hooksPath .githooks   # installs ruff pre-commit hook

# Tests
uv run pytest                          # all tests
uv run pytest tests/test_lfpack.py::TestLfpack::test_compress_output_shapes  # single test

# Lint / format
uv run ruff check src/ tests/
uv run ruff format src/ tests/

# Docs — regenerate API reference from docstrings, then preview
uv run quartodoc build --config docs/_quarto.yml
quarto preview docs/
```

## Architecture

Nearly all code lives in `src/lfpack/_core.py` (~1700 lines); the HDF5 codec container is in `src/lfpack/_container.py` and format-1 support in `src/lfpack/_legacy.py`. Non-linear sync knot storage (`write_sync_attrs`/`clear_sync_attrs`) lives in the small `src/lfpack/_sync.py` module. The public API is re-exported from `src/lfpack/__init__.py`.

### Compression pipeline (`compress_bin_to_h5`)

0. Saturation detection — flag ADC-clipped samples on the raw LFP band *before* any step below obscures them (`ibldsp.voltage.saturation_cbin`, parallel over `n_jobs`). Detection is **amplitude-only** for LFP (`v_per_sec=None`): the derivative criterion is tuned for the 30 kHz AP band and mislabels normal LFP dynamics as saturation, so it is disabled here. Stored as an insertion-level interval table (see HDF5 layout) and used to mute the clipped stretches; toggle with `detect_saturation` / `saturation_kwargs`.
1. Bad-channel detection (`ibldsp.voltage.detect_bad_channels_cbin`) — labels saved to the scale-`00` `meta` as a `labels` int8 attr; read via `LFPackReader.channels`/`channels_full` under the `labels` key.
2. Dephasing — sample-shift correction (NP1 only, via `ibldsp.fourier.fshift`)
3. Highpass filter — 0.5 Hz zero-phase 3rd-order Butterworth (keeps delta/infra-slow; ibldsp warmup padding scales with the corner). The true recording start/end are cosine-apodized (~3 filter time-constants) before this filter so the zero-phase transient cannot ring against the data-boundary step (interior chunk edges are handled by the warmup padding).
4. Bad-channel interpolation — distance-weighted neighbors
5. CAR — median subtraction across (good) channels
6. Decimation — 2500 → 250 Hz (Q=10)
7. Cadzow denoising, on by default (`cadzow=True`; `cadzow=False` is pure decimation) — spatial rank reduction (`ibldsp.cadzow`); settings routed by geometry with `cadzow_lfp_kwargs` (NP1 checkerboard → `LFP_KWARGS_NP1`, full grid such as NP2 → `LFP_KWARGS_NP2`), `cadzow_kwargs` keys override them; multi-shank probes are refused. Dead and noisy channels go to Cadzow as missing (`bad_channels_as_missing=True`) and are not interpolated again
8. **Adaptive SVD + wavelet-packet thresholding** — the actual codec

Steps 0–7 are `preprocess_bin`, usable without the codec (returns a `PreprocessedLFP`). Steps 2–7 produce a `.npy` checkpoint (decimated, optionally denoised); an existing checkpoint skips them on resume. All stages are parallelised over time chunks with `joblib` (`n_jobs`). Muting (step 0): a raw-rate boolean saturation mask is passed to `resample_denoise_lfp_cbin` as `saturation_file`; each worker downsamples its slice of the mask onto the decimated grid (block-max over each Q-sample block), cosine-tapers it (`mute_window_samples`, now in **decimated** output samples) and multiplies the **decimated output *after* Cadzow** by it. This *late* muting replaced the earlier pre-filter approach: muting the raw traces before the highpass/CAR/decimate/Cadzow did not keep the span clean — those stages leaked energy back into it (residual noise, spurious CSD sources/sinks); a single re-mute of the final output is cleaner and cheaper. Muting is skipped when resuming from an existing checkpoint (data already decimated); the interval table is still written.

### Codec (`compress` / `decompress`)

`compress(data, epsilon=100, alpha=7)` → `LFPCompressed` dataclass:
- **SVD rank selection**: keep singular values > `epsilon × sigma_noise`
- **Wavelet-packet thresholding**: db4, level 5; per-component threshold `alpha × sigma_noise / sv[k]`
- On write, `U_scaled` of every chunk is projected on one shared spatial basis per scale
  (`basis_size=32`, `_container.shared_basis` / `project_on_basis`); Vh is unchanged.
- alpha is the only parameter that moves behaviour decoding (benchmark in the oliche-quarto
  `2026-06-lfp-compression-svd` analysis): v1.0 tiers are α = 14 / 7 / 2.5 at ε = 100.

Guard bands: 64-sample Cadzow halos, 128-sample SVD/WP overlap to prevent edge transients.

### HDF5 layout (multi-recording, pyramidal)

```
<file>.h5
└─ <recording>/
   ├─ saturation   # (n_intervals, 2) int64 [start_sample, stop_sample] at raw LFP fs;
   │               # written once per recording (scale-independent). attrs: fs, ns_total,
   │               # n_saturated_samples, saturated_fraction, detection params, muted
   └─ <scale_2digit>/
      ├─ meta         # attrs: nc, ns_total, fs, fs_sync, t0_sync, epsilon, alpha, geometry,
      │               #   lfpack_version, lfpack_commit, ibl_neuropixel_version, processing (JSON), …
      │               # optional child datasets: sync_samples, sync_times (gzip+shuffle)
      └─ codec/       # format 2 (meta.attrs["format_version"] == 2), see _container.py:
                      # chunk_table (per-chunk rank, n_kept, ...), basis (nc, m) float32,
                      # u_values float16 (m, rank) per chunk, u_norms, vh_deltas, vh_values
```

lfpack >= 1.0 only writes format 2: flat datasets (offsets = cumsum of `m·rank`, `rank` and
`n_kept`, so random access is kept without format 1's per-chunk HDF5 overhead), a shared spatial
basis, and no Vh coefficients that only reconstruct the guard bands. Format 1 (`chunks/<i>/` groups
with `U_scaled`, `vh_indices`, `vh_values`) is read-only and deprecated; its reader and `upgrade_h5`
live in `_legacy.py` so it can be deleted in one go (the v1 writer used by tests is in the test file).

The `saturation` node sits at recording level (not under a scale) because it describes the raw recording, not a codec pyramid level; `merge_h5` copies it automatically. Legacy flat layout (meta at root) is still readable for backwards compatibility.

`fs_sync`/`t0_sync` are always plain scalar attrs — a least-squares affine (derived from
`sync_samples`/`sync_times` when present, else the legacy scalar sync, else the nominal
rate) — so downstream consumers reading `meta.attrs` directly (e.g. `qc_report.py`) and
`LFPackReader.t0`/`.fs` never see anything but a scalar. `sync_samples`/`sync_times`
(float64, optional) are the raw ALF sync knot pairs (sample index <-> time) in this
scale's own native sample-index units, written verbatim with no re-fitting; `LFPackReader`
interpolates through them for `.times`/`saturation_times()` inside their range and falls
back to the derived affine outside it. Stored as **child datasets** of `meta`, not attrs
like everything else here — a `type='exact'` fit keeps every raw pulse verbatim, which can
run to tens of thousands of knots and overflows HDF5's per-attribute object-header-message
size limit (`OSError: object header message is too large`, hit at ~38k knots in production).
Write/clear both tiers together via `lfpack.write_sync_attrs(meta_group, sample_knots,
time_knots)` / `lfpack.clear_sync_attrs(meta_group)` (in `src/lfpack/_sync.py`) rather than
setting them by hand.

### `LFPackReader`

Drop-in replacement for `spikeglx.Reader`. Wraps an HDF5 file and decompresses chunks on demand. Supports multi-recording files via `recording=` kwarg and pyramidal scales via `scale=` kwarg. Provenance: `.provenance` (versions, git commit if run from a checkout, Cadzow/decimation settings; `lfpack.__version__` is the installed version). Saturation access: `.saturation` (interval DataFrame of raw-rate samples), `.saturation_summary` (fraction/count/muted from attrs), `.saturation_mask` (boolean array at the reader's decimated rate, index it like the reader; interval edges rounded outward), `saturation_times()` (the table plus session-clock seconds). All degrade gracefully to empty/default on files written without saturation detection.

## Ecosystem interconnections

lfpack sits in a tight three-way dependency with two sibling IBL packages:

- **ibl-neuropixel** (`/Users/olivier/PycharmProjects/ephys-atlas/ibl-neuropixel`) — provides the low-level Neuropixels binary I/O (`spikeglx.Reader`), destriping, dephasing (`ibldsp.fourier.fshift`), decimation (`ibldsp.voltage.resample_denoise_lfp_cbin`), bad-channel detection (`ibldsp.voltage.detect_bad_channels_cbin`), saturation detection (`ibldsp.voltage.saturation_cbin` / `saturation` / `saturation_samples_to_intervals`), and Cadzow denoising (`ibldsp.cadzow`). lfpack wraps these directly; changes to ibldsp can break the pipeline. `resample_denoise_lfp_cbin` gained a `saturation_file` / `mute_window_samples` parameter (added for this codec) to late-mute saturated stretches on the decimated output after Cadzow.
- **viewephys** (`/Users/olivier/PycharmProjects/ephys-atlas/viewephys`) — Qt-based interactive viewer for raw Neuropixels traces. Since [PR #49](https://github.com/int-brain-lab/viewephys/pull/49) it has a native lfpack backend (`LFPackDataModel` / `LFPackBinViewer`, optional `viewephys[lfpack]` extra): `viewephys -f file.h5` opens a `.h5` file directly, with automatic brain-region colouring from embedded `atlas_id`/`acronym` annotations, a searchable multi-recording selector, and a CSD step. No manual transpose or `BrainRegions` wiring needed.
