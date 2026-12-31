"""lfpack — LFP codec for Neuropixels recordings.

Lossy encode/decode pipeline: decimation → Cadzow denoising → adaptive SVD
→ wavelet-packet thresholding → HDF5 storage.
"""

from lfpack._core import (  # noqa: F401
    LFPackReader,
    LFPCompressed,
    PreprocessedLFP,
    cadzow_lfp_kwargs,
    compress,
    compress_bin_to_h5,
    compress_pipeline,
    compress_to_h5,
    decompress,
    merge_h5,
    preprocess_bin,
    run_cadzow_checkpoint,
    subset_h5,
)
from lfpack._drift import (  # noqa: F401
    DriftEstimate,
    apply_drift,
    estimate_drift,
    kriging_weights,
)
from lfpack._legacy import upgrade_h5  # noqa: F401
from lfpack._provenance import _version
from lfpack._sync import SYNC_ATTRS, clear_sync_attrs, write_sync_attrs  # noqa: F401

__version__ = _version("lfpack")
