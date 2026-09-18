# Exposure correction attribution

`src/geosungs/_exposure_math.py` is ported from the user's
`3dgeer/examples/lib_exposure_correction.py`. Its PPISP formulas are adapted from
NVIDIA `nv-tlabs/ppisp`, revision
`df33809f7b3b20ac06de088dfc871b144b8fb54d` (`ppisp_math.cuh` and
`torch_reference.py`). Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES.
Licensed under Apache-2.0; see `Apache-2.0.txt`.

The inherited implementation adapts formulas for batched local parameters,
nonnegative radiance and a frozen identity CRF. Global/local decomposition follows
LichtFeld's exposure mode. GeoSunGS adds the surrounding camera/image indexing,
configuration, training, evaluation, validation and checkpoint integration.
The inherited formula file retains its attribution and has only formatting and
provenance-comment changes in this port.
