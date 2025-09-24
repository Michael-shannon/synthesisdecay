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
            numpy array with columns: [t, ID, x, y, z]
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
                
                # Create object data in btrack format: [t, ID, x, y, z]
                obj_data = [
                    float(t),            # timepoint
                    float(label),        # ID (will be reassigned by tracker)
                    float(centroid_x),   # x position
                    float(centroid_y),   # y position
                    0.0                  # z position (2D data)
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
                    max_x = np.max(objects[:, 2])  # x coordinates are in column 2
                    max_y = np.max(objects[:, 3])  # y coordinates are in column 3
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
        
        # Calculate coordinate scaling factors to correct btrack's internal scaling
        x_scale, y_scale = 1.0, 1.0
        if input_objects is not None:
            # Get input coordinate ranges
            input_x_range = input_objects[:, 2].max() - input_objects[:, 2].min()
            input_y_range = input_objects[:, 3].max() - input_objects[:, 3].min()
            
            # Get output coordinate ranges from btrack
            output_x_vals, output_y_vals = [], []
            for track in tracks:
                if hasattr(track, 'x') and hasattr(track, 'y'):
                    x_vals = np.array(track.x) if not isinstance(track.x, np.ndarray) else track.x
                    y_vals = np.array(track.y) if not isinstance(track.y, np.ndarray) else track.y
                    output_x_vals.extend(x_vals)
                    output_y_vals.extend(y_vals)
            
            if output_x_vals and output_y_vals:
                output_x_range = max(output_x_vals) - min(output_x_vals)
                output_y_range = max(output_y_vals) - min(output_y_vals)
                
                x_scale = input_x_range / output_x_range if output_x_range > 0 else 1.0
                y_scale = input_y_range / output_y_range if output_y_range > 0 else 1.0
                
                logger.info(f"Applying coordinate scaling correction: X={x_scale:.2f}, Y={y_scale:.2f}")
        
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
                            'x': float(x_positions[i]) * x_scale,  # Apply scaling correction
                            'y': float(y_positions[i]) * y_scale,  # Apply scaling correction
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
