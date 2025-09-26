"""
Cell Tracking Module for Synthesis Decay Project

This module provides functions for tracking segmented cells across timepoints using btrack.
Integrates with the existing segmentation pipeline to provide cell lineage analysis.

Author: Assistant
Date: 2024
"""

import numpy as np
import zarr
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Union
from datetime import datetime
import pandas as pd
import time
import itertools

try:
    import btrack
    from btrack import datasets
    BTRACK_AVAILABLE = True
except ImportError:
    BTRACK_AVAILABLE = False
    btrack = None

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CellTracker:
    """
    Cell tracking using btrack (Bayesian Tracker).
    
    This class handles the conversion of segmentation masks to btrack objects,
    runs tracking, and exports results in various formats.
    """
    
    def __init__(self, 
                 max_search_radius: float = 100.0,
                 track_window: int = 50,
                 volume_limits: Optional[Tuple[Tuple[float, float], ...]] = None,
                 config_file: Optional[str] = None,
                 optimize_tracks: bool = True,
                 max_lost_frames: int = 5,
                 prob_not_assign: float = 0.01,
                 segmentation_miss_rate: float = 0.1,
                 apoptosis_rate: float = 0.001,
                 relax_tracking: bool = False):
        """
        Initialize the cell tracker.
        
        Args:
            max_search_radius: Maximum search radius for linking objects
            track_window: Number of frames to look ahead/behind for tracking
            volume_limits: Volume constraints as ((z_min, z_max), (y_min, y_max), (x_min, x_max))
            config_file: Path to btrack configuration file (uses default if None)
            optimize_tracks: Whether to run track optimization (can be slow/stuck with unreliable data)
            max_lost_frames: Maximum frames a track can be lost before termination
            prob_not_assign: Probability of not assigning an observation to a track
            segmentation_miss_rate: Expected rate of segmentation failures
            apoptosis_rate: Expected rate of cell death/disappearance
            relax_tracking: Use more permissive tracking settings for unreliable segmentation
        """
        if not BTRACK_AVAILABLE:
            raise ImportError("btrack is not installed. Install with: pip install btrack")
        
        self.max_search_radius = max_search_radius
        self.track_window = track_window
        self.volume_limits = volume_limits
        self.config_file = config_file
        self.optimize_tracks = optimize_tracks
        self.max_lost_frames = max_lost_frames
        self.prob_not_assign = prob_not_assign
        self.segmentation_miss_rate = segmentation_miss_rate
        self.apoptosis_rate = apoptosis_rate
        self.relax_tracking = relax_tracking
        
        logger.info(f"CellTracker initialized with search radius: {max_search_radius}")
        logger.info(f"Track optimization: {'enabled' if optimize_tracks else 'disabled'}")
        if relax_tracking:
            logger.info("Using relaxed tracking settings for unreliable segmentation")
    
    def masks_to_objects(self, 
                       segmentation_masks: np.ndarray,
                       pixel_size: float = 1.0,
                       time_interval: float = 1.0) -> np.ndarray:
        """
        Convert segmentation masks to btrack objects format.
        
        Args:
            segmentation_masks: 3D array (T, Y, X) of segmentation masks
            pixel_size: Size of each pixel in micrometers
            time_interval: Time between frames in minutes
            
        Returns:
            numpy array with columns: [t, x, y, z, ID]
        """
        logger.info(f"Converting masks to objects: {segmentation_masks.shape}")
        
        # Create list to store object data
        objects_data = []
        
        for t in range(segmentation_masks.shape[0]):
            frame = segmentation_masks[t]
            unique_labels = np.unique(frame)
            
            # Skip background (label 0)
            cell_labels = unique_labels[unique_labels > 0]
            
            for label in cell_labels:
                # Get cell mask
                cell_mask = (frame == label)
                
                if np.sum(cell_mask) == 0:
                    continue
                
                # Calculate properties
                y_coords, x_coords = np.where(cell_mask)
                
                # Centroid (keep in pixels for visualization)
                centroid_y = np.mean(y_coords)
                centroid_x = np.mean(x_coords)
                
                # Create object data in btrack format: [t, x, y, z, ID]
                obj_data = [
                    float(t),            # timepoint
                    float(centroid_x),   # x position
                    float(centroid_y),   # y position
                    0.0,                 # z position (2D data)
                    float(label)         # original segmentation label
                ]
                
                objects_data.append(obj_data)
        
        # Convert to numpy array
        if objects_data:
            objects_array = np.array(objects_data, dtype=np.float64)
            logger.info(f"Created {len(objects_data)} object detections across {segmentation_masks.shape[0]} timepoints")
            return objects_array
        else:
            logger.warning("No objects found in segmentation masks")
            return np.empty((0, 5), dtype=np.float64)  # Empty array with correct shape
    
    def track_objects(self, objects: np.ndarray) -> List[Any]:
        """
        Run btrack tracking on objects.
        
        Args:
            objects: numpy array with shape (n_objects, 5) containing [t, ID, x, y, z]
            
        Returns:
            List of btrack Track objects
        """
        if objects.size == 0:
            logger.warning("No objects to track")
            return []
        
        logger.info(f"Starting tracking of {len(objects)} objects")
        
        # Create tracker
        with btrack.BayesianTracker() as tracker:
            
            # Configure tracker
            if self.config_file:
                tracker.configure_from_file(self.config_file)
            else:
                # Use default cell tracking configuration
                tracker.configure_from_file(datasets.cell_config())
            
            # Apply custom tracking parameters
            if self.relax_tracking:
                # More permissive settings for unreliable segmentation
                tracker.prob_not_assign = max(self.prob_not_assign * 10, 0.1)  # Higher chance of not assigning
                tracker.segmentation_miss_rate = max(self.segmentation_miss_rate * 2, 0.2)  # Expect more failures
                tracker.apoptosis_rate = max(self.apoptosis_rate * 10, 0.01)  # More cell loss
                logger.info("Applied relaxed tracking parameters for unreliable segmentation")
            else:
                # Standard parameters
                tracker.prob_not_assign = self.prob_not_assign
                tracker.segmentation_miss_rate = self.segmentation_miss_rate
                tracker.apoptosis_rate = self.apoptosis_rate
            
            # Set volume constraints if provided
            if self.volume_limits:
                tracker.volume = self.volume_limits
            else:
                # Auto-detect volume from data
                if objects.size > 0:
                    # objects columns: [t, x, y, z, ID]
                    max_x = np.max(objects[:, 1])  # x coordinates are in column 1
                    max_y = np.max(objects[:, 2])  # y coordinates are in column 2
                    tracker.volume = ((0, max_x), (0, max_y), (-1e5, 1e5))
            
            # Append objects
            tracker.append(objects)
            
            # Set tracking parameters
            tracker.max_search_radius = self.max_search_radius
            
            # Run tracking
            logger.info("Running tracking algorithm...")
            tracker.track(step_size=self.track_window)
            
            # Conditionally optimize tracks
            if self.optimize_tracks:
                logger.info("Optimizing tracks...")
                try:
                    tracker.optimize()
                    logger.info("Track optimization completed")
                except Exception as e:
                    logger.warning(f"Track optimization failed: {e}")
                    logger.info("Continuing with non-optimized tracks")
            else:
                logger.info("Skipping track optimization (disabled)")
            
            # Get tracks
            tracks = tracker.tracks
            
        logger.info(f"Tracking complete: {len(tracks)} tracks found")
        return tracks
    
    def tracks_to_dataframe(self, tracks: List[Any], input_objects: Optional[np.ndarray] = None) -> pd.DataFrame:
        """
        Convert btrack tracks to pandas DataFrame.
        
        Args:
            tracks: List of btrack Tracklet objects
            input_objects: Original input objects array for coordinate scaling correction
            
        Returns:
            DataFrame with tracking results
        """
        track_data = []
        
        # No coordinate scaling: btrack returns coordinates in same pixel units
        # as provided; keep 1.0 factors for clarity
        x_scale, y_scale = 1.0, 1.0
        
        for track in tracks:
            # Handle different btrack object types (Tracklet vs Track)
            if hasattr(track, 'track'):
                # Old API: Track objects with .track attribute
                objects = track.track
                track_id = track.ID
                parent_id = getattr(track, 'parent', 0)
                root_id = getattr(track, 'root', track_id)
                generation = getattr(track, 'generation', 0)
                track_start = getattr(track, 'start', 0)
                track_stop = getattr(track, 'stop', 0)
                
                # Extract data from old API objects
                for obj in objects:
                    x_pos = getattr(obj, 'x', 0.0)
                    y_pos = getattr(obj, 'y', 0.0)
                    z_pos = getattr(obj, 'z', 0.0)
                    timepoint = getattr(obj, 't', 0)
                    area = getattr(obj, 'area', 0.0)
                    volume = getattr(obj, 'volume', area)
                    
                    track_data.append({
                        'track_id': track_id,
                        'parent_id': parent_id,
                        'root_id': root_id,
                        'generation': generation,
                        'timepoint': timepoint,
                        'x': x_pos,
                        'y': y_pos,
                        'z': z_pos,
                        'area': area,
                        'volume': volume,
                        'original_label': getattr(obj, 'segmentation_label', getattr(obj, 'ID', track_id)),
                        'track_length': len(objects),
                        'track_start': track_start,
                        'track_stop': track_stop
                    })
            else:
                # New API: Tracklet objects - data is directly on the track object
                track_id = track.ID
                parent_id = getattr(track, 'parent', 0)
                root_id = getattr(track, 'root', track_id)
                generation = getattr(track, 'generation', 0)
                track_start = getattr(track, 'start', 0)
                track_stop = getattr(track, 'stop', 0)
                
                # For Tracklet objects, the position/time data is stored as arrays on the track
                # Get the position and time arrays
                if hasattr(track, 't') and hasattr(track, 'x') and hasattr(track, 'y'):
                    # Track has time and position arrays
                    times = np.array(track.t) if not isinstance(track.t, np.ndarray) else track.t
                    x_positions = np.array(track.x) if not isinstance(track.x, np.ndarray) else track.x
                    y_positions = np.array(track.y) if not isinstance(track.y, np.ndarray) else track.y
                    z_positions = np.array(track.z) if hasattr(track, 'z') else np.zeros_like(times)
                    
                    # Create one entry per timepoint
                    for i in range(len(times)):
                        track_data.append({
                            'track_id': track_id,
                            'parent_id': parent_id,
                            'root_id': root_id,
                            'generation': generation,
                            'timepoint': int(times[i]),
                            'x': float(x_positions[i]),
                            'y': float(y_positions[i]), 
                            'z': float(z_positions[i]),
                            'area': 0.0,  # Not available in Tracklet format
                            'volume': 0.0,  # Not available in Tracklet format
                            'original_label': track_id,
                            'track_length': len(times),
                            'track_start': track_start,
                            'track_stop': track_stop
                        })
                else:
                    # Fallback: single point track
                    logger.warning(f"Track {track_id} missing position/time data, creating single point")
                    track_data.append({
                        'track_id': track_id,
                        'parent_id': parent_id,
                        'root_id': root_id,
                        'generation': generation,
                        'timepoint': 0,
                        'x': 0.0,
                        'y': 0.0,
                        'z': 0.0,
                        'area': 0.0,
                        'volume': 0.0,
                        'original_label': track_id,
                        'track_length': 1,
                        'track_start': track_start,
                        'track_stop': track_stop
                    })
        
        df = pd.DataFrame(track_data)
        logger.info(f"Created DataFrame with {len(df)} tracked objects")
        return df
    
    def save_tracks(self, 
                   tracks: List[Any], 
                   output_path: Union[str, Path],
                   format: str = 'csv',
                   input_objects: Optional[np.ndarray] = None) -> Path:
        """
        Save tracking results to file.
        
        Args:
            tracks: List of btrack Track objects
            output_path: Output file path
            format: Output format ('csv', 'json', 'hdf5')
            
        Returns:
            Path to saved file
        """
        output_path = Path(output_path)
        
        if format.lower() == 'csv':
            df = self.tracks_to_dataframe(tracks, input_objects=input_objects)
            df.to_csv(output_path, index=False)
            
        elif format.lower() == 'json':
            # Export as btrack JSON format
            with btrack.utils.ExportFile(str(output_path), obj_type='obj_type_1') as exporter:
                exporter.write_tracks(tracks)
                
        elif format.lower() == 'hdf5':
            # Export as btrack HDF5 format
            with btrack.utils.HDF5FileHandler(str(output_path), 'w') as hdf:
                hdf.write_tracks(tracks)
                
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        logger.info(f"Tracks saved to: {output_path}")
        return output_path


def _compute_track_lengths(tracks: List[Any]) -> List[int]:
    """Compute per-track lengths robustly across btrack versions."""
    lengths: List[int] = []
    for track in tracks:
        if hasattr(track, 't'):
            try:
                lengths.append(len(track.t))
                continue
            except Exception:
                pass
        if hasattr(track, 'refs'):
            try:
                lengths.append(len(track.refs))
                continue
            except Exception:
                pass
        if hasattr(track, 'track'):
            try:
                lengths.append(len(track.track))
                continue
            except Exception:
                pass
        lengths.append(1)
    return lengths


def sweep_tracking_parameters(
    segmentation_zarr_path: Union[str, Path],
    base_params: Optional[Dict[str, Any]] = None,
    sweep_values: Optional[Dict[str, List[Any]]] = None,
    *,
    grid: bool = False,
    pixel_size: float = 1.0,
    time_interval: float = 1.0,
    limit_timepoints: Optional[int] = None,
    save_csv_path: Optional[Union[str, Path]] = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Run a parameter sweep over CellTracker settings and report track length stats.

    Args:
        segmentation_zarr_path: Path to segmentation zarr (T, Y, X)
        base_params: Baseline tracker kwargs (e.g., dict(max_search_radius=100, ...))
        sweep_values: Mapping of parameter -> list of values to try
        grid: If True, run full Cartesian product; if False, sweep one parameter at a time
        pixel_size: Pixel size for object creation (not used in 2D coordinates)
        time_interval: Time between frames
        limit_timepoints: If set, only use first N timepoints for speed
        save_csv_path: If set, save summary CSV here (defaults next to zarr)

    Returns:
        (results_df, best_config_by_mean_length)
    """
    seg_path = Path(segmentation_zarr_path)
    logger.info(f"Parameter sweep on segmentation: {seg_path}")

    # Load segmentation and create objects once
    seg_data = zarr.open_array(str(seg_path), mode='r')
    if limit_timepoints is not None:
        seg_vol = seg_data[:limit_timepoints]
        logger.info(f"Using first {limit_timepoints} timepoints for sweep: {seg_vol.shape}")
    else:
        seg_vol = seg_data[:]
        logger.info(f"Using full segmentation volume: {seg_vol.shape}")

    # Any CellTracker instance can generate objects; parameters do not affect this
    temp_tracker = CellTracker()
    objects = temp_tracker.masks_to_objects(segmentation_masks=seg_vol, pixel_size=pixel_size, time_interval=time_interval)
    if objects.size == 0:
        raise ValueError("No objects found in segmentation; cannot sweep parameters.")

    # Build parameter configurations to test
    base_params = dict(base_params or {})
    sweep_values = dict(sweep_values or {})

    configs_to_try: List[Dict[str, Any]] = []
    # Always include the exact baseline first for reference
    configs_to_try.append(dict(base_params))

    if sweep_values:
        if grid:
            keys = list(sweep_values.keys())
            for combo in itertools.product(*[sweep_values[k] for k in keys]):
                cfg = dict(base_params)
                cfg.update({k: v for k, v in zip(keys, combo)})
                configs_to_try.append(cfg)
        else:
            # One-parameter-at-a-time sweep
            for k, values in sweep_values.items():
                for v in values:
                    cfg = dict(base_params)
                    cfg[k] = v
                    configs_to_try.append(cfg)

    # Deduplicate while preserving order
    unique_configs: List[Dict[str, Any]] = []
    seen = set()
    for cfg in configs_to_try:
        key = tuple(sorted(cfg.items()))
        if key not in seen:
            seen.add(key)
            unique_configs.append(cfg)

    # Run sweep
    results: List[Dict[str, Any]] = []
    for idx, cfg in enumerate(unique_configs):
        start_ts = time.perf_counter()
        tracker = CellTracker(**cfg)
        tracks = tracker.track_objects(objects)
        elapsed_s = time.perf_counter() - start_ts

        lengths = _compute_track_lengths(tracks)
        n_tracks = len(lengths)
        min_len = int(min(lengths)) if lengths else 0
        max_len = int(max(lengths)) if lengths else 0
        mean_len = float(np.mean(lengths)) if lengths else 0.0

        row = {
            'run_index': idx,
            'n_tracks': n_tracks,
            'min_track_len': min_len,
            'mean_track_len': mean_len,
            'max_track_len': max_len,
            'runtime_sec': elapsed_s,
        }
        # Record all parameters used
        for k, v in cfg.items():
            row[f'param__{k}'] = v

        results.append(row)
        logger.info(
            f"Sweep run {idx}: min={min_len}, mean={mean_len:.2f}, max={max_len}, n_tracks={n_tracks}, time={elapsed_s:.1f}s, params={cfg}"
        )

    results_df = pd.DataFrame(results)

    # Persist summary CSV
    if save_csv_path is None:
        save_csv_path = seg_path.with_name(f"{seg_path.stem}_param_sweep.csv")
    save_csv_path = Path(save_csv_path)
    try:
        results_df.to_csv(save_csv_path, index=False)
        logger.info(f"Parameter sweep results saved to: {save_csv_path}")
    except Exception as e:
        logger.warning(f"Could not save sweep CSV: {e}")

    # Best by mean track length
    if not results_df.empty:
        best_idx = int(results_df['mean_track_len'].idxmax())
        best_row = results_df.loc[best_idx].to_dict()
        # Extract parameter subset
        best_params = {k.replace('param__', ''): best_row[k] for k in best_row.keys() if k.startswith('param__')}
    else:
        best_params = dict(base_params)

    return results_df, best_params


def track_zarr_position(zarr_path: Union[str, Path],
                       segmentation_zarr_path: Union[str, Path],
                       output_path: Optional[Union[str, Path]] = None,
                       pixel_size: float = 1.0,
                       time_interval: float = 1.0,
                       **tracker_kwargs) -> Tuple[Path, Dict[str, Any]]:
    """
    Track cells in a single Zarr position file.
    
    Args:
        zarr_path: Path to original Zarr image file
        segmentation_zarr_path: Path to segmentation Zarr file
        output_path: Output path for tracking results (auto-generated if None)
        pixel_size: Size of each pixel in micrometers
        time_interval: Time between frames in minutes
        **tracker_kwargs: Additional arguments for CellTracker
        
    Returns:
        Tuple of (output_path, metadata)
    """
    zarr_path = Path(zarr_path)
    segmentation_zarr_path = Path(segmentation_zarr_path)
    
    if output_path is None:
        output_path = segmentation_zarr_path.parent / f"{zarr_path.stem}_tracks.csv"
    else:
        output_path = Path(output_path)
    
    logger.info(f"Tracking cells: {segmentation_zarr_path.name}")
    
    # Load segmentation data
    seg_data = zarr.open_array(str(segmentation_zarr_path), mode='r')
    logger.info(f"Loaded segmentation data: {seg_data.shape}")
    
    # Initialize tracker
    tracker = CellTracker(**tracker_kwargs)
    
    # Convert masks to objects
    objects = tracker.masks_to_objects(
        segmentation_masks=seg_data[:],  # Load all data
        pixel_size=pixel_size,
        time_interval=time_interval
    )
    
    if objects.size == 0:
        logger.warning(f"No objects found in {segmentation_zarr_path.name}")
        # Create empty results
        empty_df = pd.DataFrame(columns=['track_id', 'parent_id', 'root_id', 'generation',
                                       'timepoint', 'x', 'y', 'z', 'area', 'volume',
                                       'original_label', 'track_length', 'track_start', 'track_stop'])
        empty_df.to_csv(output_path, index=False)
        
        metadata = {
            'input_zarr': str(zarr_path),
            'segmentation_zarr': str(segmentation_zarr_path),
            'output_path': str(output_path),
            'n_objects': 0,
            'n_tracks': 0,
            'tracking_timestamp': datetime.now().isoformat(),
            'pixel_size': pixel_size,
            'time_interval': time_interval,
            'tracker_params': tracker_kwargs
        }
        return output_path, metadata
    
    # Run tracking
    tracks = tracker.track_objects(objects)
    
    # Save results with coordinate scaling correction
    tracker.save_tracks(tracks, output_path, format='csv', input_objects=objects)
    
    # Create metadata
    metadata = {
        'input_zarr': str(zarr_path),
        'segmentation_zarr': str(segmentation_zarr_path),
        'output_path': str(output_path),
        'n_objects': int(len(objects)),
        'n_tracks': len(tracks),
        'tracking_timestamp': datetime.now().isoformat(),
        'pixel_size': pixel_size,
        'time_interval': time_interval,
        'tracker_params': tracker_kwargs,
        'track_statistics': {
            'mean_track_length': np.mean([len(track.refs) if hasattr(track, 'refs') else (len(track.track) if hasattr(track, 'track') else 1) for track in tracks]) if tracks else 0,
            'max_track_length': max([len(track.refs) if hasattr(track, 'refs') else (len(track.track) if hasattr(track, 'track') else 1) for track in tracks]) if tracks else 0,
            'min_track_length': min([len(track.refs) if hasattr(track, 'refs') else (len(track.track) if hasattr(track, 'track') else 1) for track in tracks]) if tracks else 0
        }
    }
    
    # Save metadata
    metadata_path = output_path.with_suffix('.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    logger.info(f"Tracking complete: {len(tracks)} tracks, saved to {output_path}")
    return output_path, metadata


def track_condition_batch(condition_dir: Union[str, Path],
                         condition_name: str,
                         pixel_size: float = 1.0,
                         time_interval: float = 1.0,
                         **tracker_kwargs) -> List[Tuple[Path, Dict[str, Any]]]:
    """
    Track all positions in a condition directory.
    
    Args:
        condition_dir: Directory containing Zarr files for the condition
        condition_name: Name of the condition
        pixel_size: Size of each pixel in micrometers
        time_interval: Time between frames in minutes
        **tracker_kwargs: Additional arguments for CellTracker
        
    Returns:
        List of (output_path, metadata) tuples
    """
    condition_dir = Path(condition_dir)
    logger.info(f"Processing condition: {condition_name}")
    
    # Find all position Zarr files
    position_files = sorted(condition_dir.glob("position_*.zarr"))
    segmentation_files = sorted(condition_dir.glob("position_*_segmentation.zarr"))
    
    logger.info(f"Found {len(position_files)} position files and {len(segmentation_files)} segmentation files")
    
    results = []
    
    for pos_file in position_files:
        # Find corresponding segmentation file
        seg_file = condition_dir / f"{pos_file.stem}_segmentation.zarr"
        
        if not seg_file.exists():
            logger.warning(f"No segmentation found for {pos_file.name}, skipping")
            continue
        
        try:
            output_path, metadata = track_zarr_position(
                zarr_path=pos_file,
                segmentation_zarr_path=seg_file,
                pixel_size=pixel_size,
                time_interval=time_interval,
                **tracker_kwargs
            )
            results.append((output_path, metadata))
            
        except Exception as e:
            logger.error(f"Failed to track {pos_file.name}: {e}")
            continue
    
    logger.info(f"Completed tracking for {condition_name}: {len(results)} positions processed")
    return results


def track_all_conditions(analysis_dir: Union[str, Path],
                        condition_names: List[str],
                        pixel_size: float = 1.0,
                        time_interval: float = 1.0,
                        **tracker_kwargs) -> Dict[str, List[Tuple[Path, Dict[str, Any]]]]:
    """
    Track all conditions in the analysis directory.
    
    Args:
        analysis_dir: Root analysis directory
        condition_names: List of condition names to process
        pixel_size: Size of each pixel in micrometers
        time_interval: Time between frames in minutes
        **tracker_kwargs: Additional arguments for CellTracker
        
    Returns:
        Dictionary mapping condition names to list of (output_path, metadata) tuples
    """
    analysis_dir = Path(analysis_dir)
    logger.info(f"Starting batch tracking for {len(condition_names)} conditions")
    
    results = {}
    
    for condition_name in condition_names:
        condition_dir = analysis_dir / condition_name
        
        if not condition_dir.exists():
            logger.warning(f"Condition directory not found: {condition_dir}")
            continue
        
        logger.info(f"Processing condition: {condition_name}")
        condition_results = track_condition_batch(
            condition_dir=condition_dir,
            condition_name=condition_name,
            pixel_size=pixel_size,
            time_interval=time_interval,
            **tracker_kwargs
        )
        
        results[condition_name] = condition_results
    
    # Save batch summary
    summary_path = analysis_dir / "tracking_batch_summary.json"
    summary = {
        'processing_timestamp': datetime.now().isoformat(),
        'conditions_processed': list(results.keys()),
        'pixel_size': pixel_size,
        'time_interval': time_interval,
        'tracker_params': tracker_kwargs,
        'results': {
            name: [{'output_path': str(path), 'n_tracks': meta.get('n_tracks', 0)} 
                   for path, meta in results_list]
            for name, results_list in results.items()
        },
        'total_positions': sum(len(results_list) for results_list in results.values()),
        'total_tracks': sum(meta.get('n_tracks', 0) for results_list in results.values() 
                           for _, meta in results_list)
    }
    
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    logger.info(f"Batch tracking complete: {summary['total_positions']} positions, {summary['total_tracks']} total tracks")
    logger.info(f"Summary saved to: {summary_path}")
    
    return results


def validate_tracking_quality(tracks_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Validate and assess tracking quality metrics.
    
    Args:
        tracks_df: DataFrame with tracking results
        
    Returns:
        Dictionary with quality metrics
    """
    if tracks_df.empty:
        return {'error': 'No tracking data provided'}
    
    metrics = {
        'total_tracks': tracks_df['track_id'].nunique(),
        'total_detections': len(tracks_df),
        'mean_track_length': tracks_df.groupby('track_id').size().mean(),
        'median_track_length': tracks_df.groupby('track_id').size().median(),
        'max_track_length': tracks_df.groupby('track_id').size().max(),
        'min_track_length': tracks_df.groupby('track_id').size().min(),
        'tracks_by_length': tracks_df.groupby('track_id').size().value_counts().to_dict(),
        'timepoint_coverage': {
            'first_timepoint': tracks_df['timepoint'].min(),
            'last_timepoint': tracks_df['timepoint'].max(),
            'total_timepoints': tracks_df['timepoint'].nunique()
        },
        'spatial_coverage': {
            'x_range': (tracks_df['x'].min(), tracks_df['x'].max()),
            'y_range': (tracks_df['y'].min(), tracks_df['y'].max()),
            'mean_area': tracks_df['area'].mean(),
            'std_area': tracks_df['area'].std()
        }
    }
    
    # Track length distribution
    track_lengths = tracks_df.groupby('track_id').size()
    metrics['track_length_distribution'] = {
        'very_short (1-2 frames)': (track_lengths <= 2).sum(),
        'short (3-10 frames)': ((track_lengths > 2) & (track_lengths <= 10)).sum(),
        'medium (11-50 frames)': ((track_lengths > 10) & (track_lengths <= 50)).sum(),
        'long (51+ frames)': (track_lengths > 50).sum()
    }
    
    return metrics
