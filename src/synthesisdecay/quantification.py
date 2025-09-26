"""
Quantification module: measure per-cell intensities over time along tracks.

This module computes intensity statistics per segmented object at each timepoint
and joins them to tracking results. It expects:
- Image data in Zarr format (e.g., (T, C, Y, X) or (T, Y, X))
- Segmentation masks in Zarr format (T, Y, X) with integer labels
- Tracking results as a pandas DataFrame from CellTracker.tracks_to_dataframe()

Primary entrypoints:
- quantify_tracks_from_zarr(...): end-to-end quantification to CSV
- quantify_tracks(...): core function returning a DataFrame

All functions are pandas-based and avoid heavy optional deps.
"""

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple, Union, List

import numpy as np
import pandas as pd
import zarr

logger = logging.getLogger(__name__)


def _open_zarr_array(path: Union[str, Path]):
    """Open a Zarr array in read mode and return it.

    Raises helpful errors if path is missing or shape is unexpected.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Zarr file not found: {path}")
    try:
        arr = zarr.open_array(str(path), mode='r')
    except Exception as exc:
        raise RuntimeError(f"Failed to open Zarr array {path}: {exc}")
    return arr


def _get_image_frame(image_arr, t_index: int, channel_index: Optional[int]) -> np.ndarray:
    """Extract a 2D image frame (Y, X) at time t (and channel if present)."""
    data = image_arr
    if data.ndim == 4:
        # Expect (T, C, Y, X)
        if channel_index is None:
            raise ValueError("channel_index must be provided for 4D (T,C,Y,X) image data")
        return np.asarray(data[t_index, channel_index])
    elif data.ndim == 3:
        # Could be (T, Y, X)
        return np.asarray(data[t_index])
    else:
        raise ValueError(f"Unsupported image array shape: {data.shape}")


def _compute_region_intensity_stats(intensity: np.ndarray, labels: np.ndarray, label_ids: np.ndarray) -> pd.DataFrame:
    """Compute mean, median, sum, min, max, and area for specified labels.

    Args:
        intensity: 2D image array (Y, X)
        labels: 2D label image (Y, X)
        label_ids: array of label ids to compute stats for

    Returns:
        DataFrame with columns: ['label', 'area', 'mean', 'median', 'sum', 'min', 'max']
    """
    results: List[Dict] = []
    # Vectorized approach per label id
    for lab in label_ids:
        if lab == 0:
            continue
        mask = (labels == lab)
        if not np.any(mask):
            continue
        values = intensity[mask].astype(np.float64, copy=False)
        area = int(mask.sum())
        mean_v = float(values.mean()) if area > 0 else 0.0
        median_v = float(np.median(values)) if area > 0 else 0.0
        sum_v = float(values.sum()) if area > 0 else 0.0
        min_v = float(values.min()) if area > 0 else 0.0
        max_v = float(values.max()) if area > 0 else 0.0
        results.append({
            'label': int(lab),
            'area': area,
            'mean_intensity': mean_v,
            'median_intensity': median_v,
            'sum_intensity': sum_v,
            'min_intensity': min_v,
            'max_intensity': max_v,
        })
    return pd.DataFrame(results)


def quantify_tracks(
    tracks_df: pd.DataFrame,
    image_zarr_path: Union[str, Path],
    segmentation_zarr_path: Union[str, Path],
    *,
    channel_index: Optional[int] = None,
    time_interval_minutes: Optional[float] = None,
) -> pd.DataFrame:
    """
    Quantify intensities per track per timepoint by intersecting tracks with segmentation labels.

    The function computes regional intensity stats for each label present in a timepoint,
    then joins them to track rows for that same timepoint where the track's original_label
    matches the segmentation label. If tracking DF lacks a reliable original label, a
    spatial lookup would be required; currently we rely on 'original_label' in tracks_df.

    Args:
        tracks_df: DataFrame with columns at least ['track_id','timepoint','x','y','original_label']
        image_zarr_path: Zarr file path of image data (T, Y, X) or (T, C, Y, X)
        segmentation_zarr_path: Zarr file path of labels (T, Y, X)
        channel_index: Channel index for multi-channel images
        time_interval_minutes: If provided, add 'time_minutes' column

    Returns:
        DataFrame with per detection per timepoint intensities joined to tracks columns
    """
    if tracks_df is None or tracks_df.empty:
        logger.warning("Empty tracks DataFrame provided; returning empty quantification result")
        return pd.DataFrame()

    img_arr = _open_zarr_array(image_zarr_path)
    seg_arr = _open_zarr_array(segmentation_zarr_path)

    if seg_arr.ndim != 3:
        raise ValueError(f"Segmentation array must be 3D (T,Y,X). Got: {seg_arr.shape}")

    # Sanity check on timepoints
    n_time = seg_arr.shape[0]

    required_cols = ['track_id', 'timepoint', 'original_label']
    for col in required_cols:
        if col not in tracks_df.columns:
            raise ValueError(f"tracks_df missing required column '{col}'")

    # Work per timepoint to avoid loading whole arrays at once
    per_t_frames: List[pd.DataFrame] = []
    unique_timepoints = sorted(int(t) for t in tracks_df['timepoint'].unique())
    logger.info(f"Quantifying {len(unique_timepoints)} timepoints")

    for t in unique_timepoints:
        if t < 0 or t >= n_time:
            logger.warning(f"Skipping out-of-range timepoint {t} (n_time={n_time})")
            continue

        labels_t = np.asarray(seg_arr[t])
        # Subset tracks for this timepoint
        df_t = tracks_df[tracks_df['timepoint'] == t].copy()
        if df_t.empty:
            continue

        label_ids = df_t['original_label'].dropna().astype(int).unique()
        if len(label_ids) == 0:
            # Fallback: compute for all labels present (might be slower)
            label_ids = np.unique(labels_t)

        # Load image frame
        image_t = _get_image_frame(img_arr, t, channel_index)
        if image_t.shape != labels_t.shape:
            raise ValueError(f"Image and labels shapes differ at t={t}: {image_t.shape} vs {labels_t.shape}")

        # Compute stats for required labels only (performance)
        stats_df = _compute_region_intensity_stats(image_t, labels_t, label_ids)
        if stats_df.empty:
            continue
        stats_df['timepoint'] = t

        # Join with tracks on (timepoint, original_label == label)
        merged = df_t.merge(
            stats_df,
            left_on=['timepoint', 'original_label'],
            right_on=['timepoint', 'label'],
            how='left'
        )
        per_t_frames.append(merged)

    if not per_t_frames:
        logger.warning("No quantification results produced; returning empty DataFrame")
        return pd.DataFrame()

    result = pd.concat(per_t_frames, ignore_index=True)

    # Optional time in minutes
    if time_interval_minutes is not None:
        result['time_minutes'] = result['timepoint'].astype(float) * float(time_interval_minutes)

    # Reorder columns for convenience
    front_cols = [
        'track_id', 'timepoint', 'time_minutes' if 'time_minutes' in result.columns else None,
        'x', 'y', 'original_label', 'area',
        'mean_intensity', 'median_intensity', 'sum_intensity', 'min_intensity', 'max_intensity'
    ]
    front_cols = [c for c in front_cols if c is not None and c in result.columns]
    other_cols = [c for c in result.columns if c not in front_cols]
    result = result[front_cols + other_cols]

    return result


def quantify_tracks_from_zarr(
    tracks_csv_path: Union[str, Path],
    image_zarr_path: Union[str, Path],
    segmentation_zarr_path: Union[str, Path],
    *,
    channel_index: Optional[int] = None,
    time_interval_minutes: Optional[float] = None,
    output_csv_path: Optional[Union[str, Path]] = None,
) -> Path:
    """
    Convenience wrapper to load tracks from CSV, quantify, and save to CSV.
    """
    tracks_csv_path = Path(tracks_csv_path)
    tracks_df = pd.read_csv(tracks_csv_path)

    quantified_df = quantify_tracks(
        tracks_df,
        image_zarr_path=image_zarr_path,
        segmentation_zarr_path=segmentation_zarr_path,
        channel_index=channel_index,
        time_interval_minutes=time_interval_minutes,
    )

    if output_csv_path is None:
        output_csv_path = tracks_csv_path.with_name(f"{tracks_csv_path.stem}_quantified.csv")
    output_csv_path = Path(output_csv_path)
    quantified_df.to_csv(output_csv_path, index=False)
    logger.info(f"Quantification saved to {output_csv_path}")
    return output_csv_path


__all__ = [
    'quantify_tracks',
    'quantify_tracks_from_zarr',
]


def quantify_position(
    *,
    tracks_csv_path: Union[str, Path],
    image_zarr_path: Union[str, Path],
    segmentation_zarr_path: Union[str, Path],
    channel_index: Optional[int] = None,
    time_interval_minutes: Optional[float] = None,
    add_metadata: bool = True,
) -> pd.DataFrame:
    """Quantify a single position and return a DataFrame (adds 'condition'/'position' if inferable)."""
    tracks_csv_path = Path(tracks_csv_path)
    df_tracks = pd.read_csv(tracks_csv_path)
    df_q = quantify_tracks(
        df_tracks,
        image_zarr_path=image_zarr_path,
        segmentation_zarr_path=segmentation_zarr_path,
        channel_index=channel_index,
        time_interval_minutes=time_interval_minutes,
    )
    if add_metadata:
        # Try to infer condition and position from parent directories and stem
        try:
            position = Path(image_zarr_path).stem
            condition = Path(image_zarr_path).parent.name
            df_q['position'] = position
            df_q['condition'] = condition
        except Exception:
            pass
    return df_q


def quantify_condition_batch(
    *,
    condition_dir: Union[str, Path],
    condition_name: Optional[str] = None,
    channel_index: Optional[int] = None,
    time_interval_minutes: Optional[float] = None,
    save_combined_csv: bool = True,
) -> Tuple[pd.DataFrame, Optional[Path]]:
    """Quantify all positions in a condition directory; return combined DataFrame and optional CSV path."""
    condition_dir = Path(condition_dir)
    condition_name = condition_name or condition_dir.name
    zarr_files = sorted([p for p in condition_dir.glob("*.zarr") if not p.name.endswith("_segmentation.zarr")])
    combined: List[pd.DataFrame] = []

    logger.info(f"Quantifying condition '{condition_name}' with {len(zarr_files)} positions")
    for zarr_path in zarr_files:
        pos_name = zarr_path.stem
        seg_path = condition_dir / f"{pos_name}_segmentation.zarr"
        tracks_csv = condition_dir / f"{pos_name}_tracks.csv"
        if not seg_path.exists():
            logger.warning(f"Segmentation missing for {pos_name}; skipping")
            continue
        if not tracks_csv.exists():
            logger.warning(f"Tracks CSV missing for {pos_name}; skipping")
            continue
        try:
            df_q = quantify_position(
                tracks_csv_path=tracks_csv,
                image_zarr_path=zarr_path,
                segmentation_zarr_path=seg_path,
                channel_index=channel_index,
                time_interval_minutes=time_interval_minutes,
                add_metadata=True,
            )
            if not df_q.empty:
                combined.append(df_q)
                logger.info(f"  {pos_name}: {len(df_q)} quantified rows")
        except Exception as exc:
            logger.error(f"Failed to quantify {pos_name}: {exc}")
            continue

    if not combined:
        logger.warning(f"No quantified data for condition {condition_name}")
        return pd.DataFrame(), None

    result = pd.concat(combined, ignore_index=True)

    out_csv_path: Optional[Path] = None
    if save_combined_csv:
        out_csv_path = condition_dir / f"{condition_name}_quantified.csv"
        try:
            result.to_csv(out_csv_path, index=False)
            logger.info(f"Saved combined quantification: {out_csv_path}")
        except Exception as exc:
            logger.warning(f"Could not save combined CSV: {exc}")
            out_csv_path = None

    return result, out_csv_path


def quantify_all_conditions(
    *,
    analysis_dir: Union[str, Path],
    condition_names: Optional[List[str]] = None,
    channel_index: Optional[int] = None,
    time_interval_minutes: Optional[float] = None,
    save_combined_csv: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Optional[Path]]]:
    """Quantify all conditions under analysis_dir; return combined DataFrame and per-condition CSV paths."""
    analysis_dir = Path(analysis_dir)
    if condition_names is None:
        # All subdirectories as conditions
        condition_names = [p.name for p in analysis_dir.iterdir() if p.is_dir()]

    all_frames: List[pd.DataFrame] = []
    csv_map: Dict[str, Optional[Path]] = {}
    for cond in condition_names:
        cond_dir = analysis_dir / cond
        if not cond_dir.exists():
            logger.warning(f"Condition directory not found: {cond_dir}")
            csv_map[cond] = None
            continue
        df_cond, csv_path = quantify_condition_batch(
            condition_dir=cond_dir,
            condition_name=cond,
            channel_index=channel_index,
            time_interval_minutes=time_interval_minutes,
            save_combined_csv=save_combined_csv,
        )
        if not df_cond.empty:
            all_frames.append(df_cond)
        csv_map[cond] = csv_path

    if not all_frames:
        return pd.DataFrame(), csv_map

    combined = pd.concat(all_frames, ignore_index=True)
    # Optionally save a master CSV
    if save_combined_csv:
        master_csv = analysis_dir / "quantified_all_conditions.csv"
        try:
            combined.to_csv(master_csv, index=False)
            logger.info(f"Saved master quantification CSV: {master_csv}")
        except Exception as exc:
            logger.warning(f"Could not save master CSV: {exc}")

    return combined, csv_map


