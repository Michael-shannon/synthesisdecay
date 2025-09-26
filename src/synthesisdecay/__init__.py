### synthesisdecay

import logging

# Always-safe exports
from .quantification import (
    quantify_tracks,
    quantify_tracks_from_zarr,
    quantify_position,
    quantify_condition_batch,
    quantify_all_conditions,
)

__all__ = [
    'quantify_tracks', 'quantify_tracks_from_zarr',
    'quantify_position', 'quantify_condition_batch', 'quantify_all_conditions',
]

logger = logging.getLogger(__name__)

# Best-effort optional exports: tracking
try:
    from .tracking import (
        CellTracker,
        track_zarr_position,
        track_condition_batch,
        track_all_conditions,
        validate_tracking_quality,
    )
    __all__ += [
        'CellTracker', 'track_zarr_position', 'track_condition_batch', 'track_all_conditions', 'validate_tracking_quality'
    ]
except Exception as e:
    logger.debug(f"Tracking submodule not available at import time: {e}")

# Best-effort optional exports: segmentation (may depend on optional packages)
try:
    from .segmentation import (
        CellposeSegmenter,
        segment_zarr_position,
        segment_condition_batch,
        segment_all_conditions,
        validate_segmentation_quality,
    )
    __all__ += [
        'CellposeSegmenter', 'segment_zarr_position', 'segment_condition_batch', 'segment_all_conditions', 'validate_segmentation_quality'
    ]
except Exception as e:
    logger.debug(f"Segmentation submodule not available at import time: {e}")