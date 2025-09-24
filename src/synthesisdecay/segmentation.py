"""
Cell segmentation module for synthesis decay analysis using cellpose-SAM.

This module provides functions for:
1. Segmenting cells in multi-channel time-lapse data
2. GPU-accelerated processing with cellpose
3. Quality control and validation of segmentation results
4. Batch processing of Zarr datasets
5. Integration with SAM (Segment Anything Model) for improved accuracy
"""

import os
import numpy as np
import zarr
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any
import logging
import json
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Cellpose imports with error handling
try:
    import cellpose
    from cellpose import models, utils, io
    from cellpose.core import use_gpu
    CELLPOSE_AVAILABLE = True
    # logger.info(f"Cellpose version: {cellpose.__version__}")
except ImportError:
    CELLPOSE_AVAILABLE = False
    logger.warning("Cellpose not available. Please install with: pip install cellpose[gui]")

# SAM imports with error handling
try:
    import torch
    from segment_anything import sam_model_registry, SamPredictor
    SAM_AVAILABLE = True
except ImportError:
    SAM_AVAILABLE = False
    logger.warning("SAM not available. Please install with: pip install segment-anything")

# Image processing imports
try:
    import cv2
    import skimage
    from skimage import filters, morphology, measure, segmentation
    from scipy import ndimage
    IMAGE_PROCESSING_AVAILABLE = True
except ImportError:
    IMAGE_PROCESSING_AVAILABLE = False
    logger.warning("Image processing libraries not available")


class CellposeSegmenter:
    """
    Cell segmentation using Cellpose with GPU acceleration and SAM integration.
    """
    
    def __init__(self, 
                 model_type: str = 'cyto',
                 gpu: bool = True,
                 use_sam: bool = False,
                 sam_checkpoint: Optional[str] = None):
        """
        Initialize the segmenter.
        
        Args:
            model_type: Cellpose model type ('cyto', 'nuclei', 'cyto2', etc.)
            gpu: Whether to use GPU acceleration
            use_sam: Whether to use SAM for post-processing
            sam_checkpoint: Path to SAM checkpoint file
        """
        if not CELLPOSE_AVAILABLE:
            raise ImportError("Cellpose is required. Install with: pip install cellpose[gui]")
        
        self.model_type = model_type
        self.use_gpu = gpu and use_gpu()
        self.use_sam = use_sam and SAM_AVAILABLE
        
        # Initialize cellpose model - updated for CellposeSAM v4.0.6
        logger.info(f"Initializing Cellpose model: {model_type}")
        logger.info(f"GPU available: {self.use_gpu}")
        
        # Initialize CellposeModel - v4.0.6+ uses CellposeModel and ignores model_type
        # The model_type parameter is ignored in v4.0.6+ as it automatically uses CellposeSAM
        self.model = models.CellposeModel(gpu=self.use_gpu)
        logger.info("CellposeModel initialized (CellposeSAM v4.0.6+)")
        
        # Initialize SAM if requested
        self.sam_predictor = None
        if self.use_sam:
            if sam_checkpoint and Path(sam_checkpoint).exists():
                self._initialize_sam(sam_checkpoint)
            else:
                logger.warning("SAM requested but no valid checkpoint provided")
                self.use_sam = False
    
    def _initialize_sam(self, checkpoint_path: str):
        """Initialize SAM predictor."""
        try:
            sam = sam_model_registry["vit_h"](checkpoint=checkpoint_path)
            if self.use_gpu and torch.cuda.is_available():
                sam.to(device='cuda')
            self.sam_predictor = SamPredictor(sam)
            logger.info("SAM predictor initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize SAM: {e}")
            self.use_sam = False
    
    def segment_frame(self, 
                     image: np.ndarray,
                     channel_idx: int = 0,
                     diameter: Optional[float] = None,
                     flow_threshold: float = 0.4,
                     cellprob_threshold: float = 0.0,
                     min_size: int = 15) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Segment cells in a single frame.
        
        Args:
            image: Input image (2D or 3D with channels)
            channel_idx: Channel to use for segmentation (if multi-channel)
            diameter: Expected cell diameter in pixels (None for auto)
            flow_threshold: Flow threshold for cellpose
            cellprob_threshold: Cell probability threshold
            min_size: Minimum cell size in pixels
            
        Returns:
            tuple: (segmentation_mask, metadata_dict)
        """
        # Prepare image for segmentation
        if image.ndim == 3:
            # Multi-channel image, select channel
            seg_image = image[channel_idx] if image.shape[0] <= 3 else image[:, :, channel_idx]
        else:
            seg_image = image
        
        # Ensure image is 2D
        if seg_image.ndim != 2:
            raise ValueError(f"Expected 2D image for segmentation, got shape {seg_image.shape}")
        
        logger.debug(f"Segmenting image: {seg_image.shape}, dtype: {seg_image.dtype}")
        
        # Run cellpose segmentation - CellposeSAM v4.0.6 API
        try:
            # CellposeSAM v4.0.6+ has changed the return values and parameters
            # Remove deprecated channels parameter and handle new return structure
            # Use diameter=50 as default if None (this worked in testing)
            effective_diameter = diameter if diameter is not None else 50
            
            result = self.model.eval(
                seg_image,
                diameter=effective_diameter,
                flow_threshold=flow_threshold,
                cellprob_threshold=cellprob_threshold,
                min_size=min_size
            )
            
            # Handle different return structures (3 vs 4 values)
            if len(result) == 4:
                masks, flows, styles, diams = result
            elif len(result) == 3:
                masks, flows, diams = result
                styles = None
            else:
                logger.warning(f"Unexpected number of return values: {len(result)}")
                masks = result[0]
                flows = result[1] if len(result) > 1 else None
                diams = result[2] if len(result) > 2 else diameter
                styles = None
            
            # Post-process with SAM if available
            if self.use_sam and self.sam_predictor is not None:
                masks = self._refine_with_sam(seg_image, masks)
            
            # Calculate number of cells detected
            unique_labels = np.unique(masks)
            n_cells = len(unique_labels) - 1 if 0 in unique_labels else len(unique_labels)  # Subtract background if present
            
            # Create metadata - ensure all expected keys are present and handle numpy types safely
            try:
                # Handle diams array from CellposeSAM v4.0.6 - it's a large feature array, not diameter
                # Use the effective diameter we passed to the model instead
                diameter_used = float(effective_diameter)
            except (ValueError, TypeError):
                diameter_used = 50.0  # Default that worked in testing
            
            metadata = {
                'model_type': self.model_type,
                'diameter_used': diameter_used,
                'flow_threshold': float(flow_threshold),
                'cellprob_threshold': float(cellprob_threshold),
                'min_size': int(min_size),
                'n_cells': int(n_cells),  # Ensure this key is always present
                'use_sam': bool(self.use_sam),
                'image_shape': list(seg_image.shape),  # Convert to list for JSON serialization
                'segmentation_timestamp': datetime.now().isoformat(),
                'unique_labels': unique_labels.tolist()[:20]  # Limit to first 20 for debugging
            }
            
            return masks.astype(np.uint16), metadata
            
        except Exception as e:
            logger.error(f"Segmentation failed: {e}")
            # Return empty mask and error metadata with all expected keys
            empty_mask = np.zeros(seg_image.shape, dtype=np.uint16)
            error_metadata = {
                'model_type': self.model_type,
                'diameter_used': float(diameter) if diameter is not None else 30.0,
                'flow_threshold': flow_threshold,
                'cellprob_threshold': cellprob_threshold,
                'min_size': min_size,
                'n_cells': 0,  # No cells detected due to error
                'use_sam': self.use_sam,
                'image_shape': seg_image.shape,
                'segmentation_timestamp': datetime.now().isoformat(),
                'error': str(e),
                'unique_labels': [0]  # Only background
            }
            return empty_mask, error_metadata
    
    def _refine_with_sam(self, image: np.ndarray, cellpose_masks: np.ndarray) -> np.ndarray:
        """
        Refine cellpose segmentation using SAM.
        
        Args:
            image: Original image
            cellpose_masks: Cellpose segmentation masks
            
        Returns:
            np.ndarray: Refined segmentation masks
        """
        try:
            # Set image for SAM
            if image.dtype != np.uint8:
                # Convert to uint8 for SAM
                image_norm = ((image - image.min()) / (image.max() - image.min()) * 255).astype(np.uint8)
                # Convert to RGB for SAM
                image_rgb = np.stack([image_norm, image_norm, image_norm], axis=-1)
            else:
                image_rgb = np.stack([image, image, image], axis=-1)
            
            self.sam_predictor.set_image(image_rgb)
            
            # Use cellpose masks as input points for SAM
            refined_masks = np.zeros_like(cellpose_masks)
            cell_ids = np.unique(cellpose_masks)[1:]  # Skip background (0)
            
            for cell_id in cell_ids:
                # Get cell centroid as input point
                cell_mask = cellpose_masks == cell_id
                if np.sum(cell_mask) < 10:  # Skip very small objects
                    continue
                
                # Find centroid
                y, x = np.where(cell_mask)
                centroid = np.array([[np.mean(x), np.mean(y)]])
                
                # Run SAM prediction
                masks_sam, scores, logits = self.sam_predictor.predict(
                    point_coords=centroid,
                    point_labels=np.array([1]),
                    multimask_output=False
                )
                
                if len(masks_sam) > 0 and scores[0] > 0.5:
                    refined_masks[masks_sam[0]] = cell_id
            
            logger.debug("SAM refinement completed")
            return refined_masks
            
        except Exception as e:
            logger.warning(f"SAM refinement failed, using original masks: {e}")
            return cellpose_masks
    
    def segment_zarr_position(self,
                             zarr_path: Union[str, Path],
                             output_path: Optional[Union[str, Path]] = None,
                             channel_idx: int = 0,
                             timepoint_range: Optional[Tuple[int, int]] = None,
                             diameter: Optional[float] = None,
                             **segmentation_kwargs) -> Path:
        """
        Segment all timepoints in a Zarr position file.
        
        Args:
            zarr_path: Path to input Zarr file
            output_path: Path for output segmentation Zarr (auto-generated if None)
            channel_idx: Channel index to use for segmentation
            timepoint_range: Optional (start, end) timepoint range
            diameter: Expected cell diameter
            **segmentation_kwargs: Additional segmentation parameters
            
        Returns:
            Path: Path to output segmentation Zarr file
        """
        zarr_path = Path(zarr_path)
        
        # Generate output path if not provided - save alongside original zarr
        if output_path is None:
            output_path = zarr_path.parent / f"{zarr_path.stem}_segmentation.zarr"
        else:
            output_path = Path(output_path)
        
        logger.info(f"Segmenting {zarr_path.name} -> {output_path.name}")
        
        # Load input data
        try:
            input_zarr = zarr.open_array(str(zarr_path), mode='r')
            logger.info(f"Input shape: {input_zarr.shape}, dtype: {input_zarr.dtype}")
        except Exception as e:
            logger.error(f"Failed to open input Zarr: {e}")
            raise
        
        # Determine timepoint range
        n_timepoints = input_zarr.shape[0]
        if timepoint_range is None:
            start_t, end_t = 0, n_timepoints
        else:
            start_t, end_t = timepoint_range
            start_t = max(0, start_t)
            end_t = min(n_timepoints, end_t)
        
        logger.info(f"Processing timepoints {start_t} to {end_t-1}")
        
        # Create output Zarr array
        output_shape = (end_t - start_t, input_zarr.shape[-2], input_zarr.shape[-1])
        
        try:
            output_zarr = zarr.open_array(
                str(output_path),
                mode='w',
                shape=output_shape,
                dtype=np.uint16,
                chunks=True
            )
        except Exception as e:
            logger.error(f"Failed to create output Zarr: {e}")
            raise
        
        # Store metadata
        metadata = {
            'original_zarr': str(zarr_path),
            'segmentation_channel': channel_idx,
            'model_type': self.model_type,
            'use_gpu': self.use_gpu,
            'use_sam': self.use_sam,
            'timepoint_range': [start_t, end_t],
            'processing_timestamp': datetime.now().isoformat()
        }
        
        # Add segmentation parameters
        metadata.update(segmentation_kwargs)
        if diameter is not None:
            metadata['diameter'] = diameter
        
        # Store metadata in Zarr attributes
        for key, value in metadata.items():
            try:
                output_zarr.attrs[key] = value
            except Exception as e:
                logger.warning(f"Could not store metadata key '{key}': {e}")
        
        # Process each timepoint
        segmentation_metadata = []
        
        for t in range(start_t, end_t):
            logger.info(f"Processing timepoint {t}/{end_t-1}")
            
            try:
                # Load frame
                if input_zarr.ndim == 4:  # (T, C, Y, X)
                    frame = input_zarr[t]
                elif input_zarr.ndim == 3:  # (T, Y, X)
                    frame = input_zarr[t]
                else:
                    raise ValueError(f"Unsupported input shape: {input_zarr.shape}")
                
                # Segment frame - filter out deprecated parameters
                # Remove use_sam from kwargs as it's no longer a parameter in CellposeSAM v4.0.6+
                filtered_kwargs = {k: v for k, v in segmentation_kwargs.items() 
                                 if k not in ['use_sam']}
                
                mask, frame_metadata = self.segment_frame(
                    frame, 
                    channel_idx=channel_idx,
                    diameter=diameter,
                    **filtered_kwargs
                )
                
                # Store result
                output_zarr[t - start_t] = mask
                
                # Store frame metadata
                frame_metadata['timepoint'] = t
                segmentation_metadata.append(frame_metadata)
                
                if t % 10 == 0:  # Log progress every 10 frames
                    logger.info(f"  Timepoint {t}: {frame_metadata.get('n_cells', 0)} cells detected")
                
            except Exception as e:
                logger.error(f"Error processing timepoint {t}: {e}")
                # Store empty mask for failed frames
                output_zarr[t - start_t] = np.zeros(output_shape[1:], dtype=np.uint16)
                continue
        
        # Store detailed metadata as JSON
        metadata_path = output_path.parent / f"{output_path.stem}_metadata.json"
        try:
            with open(metadata_path, 'w') as f:
                json.dump({
                    'global_metadata': metadata,
                    'frame_metadata': segmentation_metadata
                }, f, indent=2)
            logger.info(f"Metadata saved to {metadata_path}")
        except Exception as e:
            logger.warning(f"Could not save metadata file: {e}")
        
        logger.info(f"Segmentation complete: {output_path}")
        return output_path


def segment_condition_batch(condition_dir: Union[str, Path],
                           output_dir: Optional[Union[str, Path]] = None,
                           model_type: str = 'cyto',
                           channel_idx: int = 0,
                           gpu: bool = True,
                           **segmentation_kwargs) -> List[Path]:
    """
    Segment all Zarr files in a condition directory.
    
    Args:
        condition_dir: Directory containing Zarr position files
        output_dir: Output directory (defaults to alongside original files)
        model_type: Cellpose model type
        channel_idx: Channel to use for segmentation
        gpu: Whether to use GPU
        **segmentation_kwargs: Additional segmentation parameters
        
    Returns:
        List[Path]: Paths to output segmentation files
    """
    condition_dir = Path(condition_dir)
    
    # By default, save alongside original files (no separate output directory)
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
    
    # Find all Zarr files
    zarr_files = list(condition_dir.glob("*.zarr"))
    zarr_files = [f for f in zarr_files if not f.name.endswith('_segmentation.zarr')]
    
    if not zarr_files:
        logger.warning(f"No Zarr files found in {condition_dir}")
        return []
    
    logger.info(f"Found {len(zarr_files)} Zarr files to segment")
    
    # Initialize segmenter
    segmenter = CellposeSegmenter(model_type=model_type, gpu=gpu)
    
    output_paths = []
    
    for zarr_file in sorted(zarr_files):
        try:
            # Save alongside original file, or in specified output directory
            if output_dir is not None:
                output_path = output_dir / f"{zarr_file.stem}_segmentation.zarr"
            else:
                output_path = None  # Let segment_zarr_position use default (alongside original)
            
            logger.info(f"Segmenting {zarr_file.name}")
            result_path = segmenter.segment_zarr_position(
                zarr_file,
                output_path=output_path,
                channel_idx=channel_idx,
                **segmentation_kwargs
            )
            output_paths.append(result_path)
            
        except Exception as e:
            logger.error(f"Failed to segment {zarr_file.name}: {e}")
            continue
    
    logger.info(f"Batch segmentation complete: {len(output_paths)} files processed")
    return output_paths


def segment_all_conditions(analysis_dir: Union[str, Path],
                          condition_names: List[str],
                          model_type: str = 'cyto',
                          channel_idx: int = 0,
                          gpu: bool = True,
                          **segmentation_kwargs) -> Dict[str, List[Path]]:
    """
    Segment all conditions in the analysis directory.
    
    Args:
        analysis_dir: Base analysis directory
        condition_names: List of condition names to process
        model_type: Cellpose model type
        channel_idx: Channel to use for segmentation
        gpu: Whether to use GPU
        **segmentation_kwargs: Additional segmentation parameters
        
    Returns:
        Dict[str, List[Path]]: Mapping of condition names to output file paths
    """
    analysis_dir = Path(analysis_dir)
    results = {}
    
    logger.info(f"Starting batch segmentation for {len(condition_names)} conditions")
    
    for condition_name in condition_names:
        condition_dir = analysis_dir / condition_name
        
        if not condition_dir.exists():
            logger.warning(f"Condition directory not found: {condition_dir}")
            continue
        
        logger.info(f"Processing condition: {condition_name}")
        
        try:
            output_paths = segment_condition_batch(
                condition_dir,
                model_type=model_type,
                channel_idx=channel_idx,
                gpu=gpu,
                **segmentation_kwargs
            )
            results[condition_name] = output_paths
            
        except Exception as e:
            logger.error(f"Failed to process condition {condition_name}: {e}")
            results[condition_name] = []
    
    # Create summary report
    summary_path = analysis_dir / "segmentation_summary.json"
    summary = {
        'processing_timestamp': datetime.now().isoformat(),
        'model_type': model_type,
        'channel_idx': channel_idx,
        'segmentation_kwargs': segmentation_kwargs,
        'results': {name: [str(p) for p in paths] for name, paths in results.items()},
        'total_files': sum(len(paths) for paths in results.values())
    }
    
    try:
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        logger.info(f"Summary saved to {summary_path}")
    except Exception as e:
        logger.warning(f"Could not save summary: {e}")
    
    logger.info("All conditions processed!")
    return results


def validate_segmentation_quality(segmentation_zarr: Union[str, Path],
                                 original_zarr: Union[str, Path],
                                 sample_timepoints: int = 5) -> Dict[str, Any]:
    """
    Validate segmentation quality by analyzing a sample of timepoints.
    
    Args:
        segmentation_zarr: Path to segmentation Zarr file
        original_zarr: Path to original image Zarr file
        sample_timepoints: Number of timepoints to sample for validation
        
    Returns:
        Dict[str, Any]: Quality metrics and statistics
    """
    seg_path = Path(segmentation_zarr)
    orig_path = Path(original_zarr)
    
    logger.info(f"Validating segmentation quality: {seg_path.name}")
    
    try:
        # Load data
        seg_zarr = zarr.open_array(str(seg_path), mode='r')
        orig_zarr = zarr.open_array(str(orig_path), mode='r')
        
        n_timepoints = seg_zarr.shape[0]
        sample_indices = np.linspace(0, n_timepoints-1, min(sample_timepoints, n_timepoints), dtype=int)
        
        metrics = {
            'file_path': str(seg_path),
            'original_path': str(orig_path),
            'total_timepoints': n_timepoints,
            'sampled_timepoints': len(sample_indices),
            'validation_timestamp': datetime.now().isoformat(),
            'timepoint_metrics': []
        }
        
        cell_counts = []
        avg_cell_sizes = []
        
        for t_idx in sample_indices:
            seg_frame = seg_zarr[t_idx]
            
            # Calculate metrics for this timepoint
            unique_cells = np.unique(seg_frame)
            n_cells = len(unique_cells) - 1  # Subtract background
            
            if n_cells > 0:
                cell_sizes = []
                for cell_id in unique_cells[1:]:  # Skip background
                    cell_size = np.sum(seg_frame == cell_id)
                    cell_sizes.append(cell_size)
                
                avg_size = np.mean(cell_sizes)
                median_size = np.median(cell_sizes)
                std_size = np.std(cell_sizes)
            else:
                avg_size = median_size = std_size = 0
                cell_sizes = []
            
            timepoint_metrics = {
                'timepoint': int(t_idx),
                'n_cells': n_cells,
                'avg_cell_size': float(avg_size),
                'median_cell_size': float(median_size),
                'std_cell_size': float(std_size),
                'min_cell_size': float(min(cell_sizes)) if cell_sizes else 0,
                'max_cell_size': float(max(cell_sizes)) if cell_sizes else 0
            }
            
            metrics['timepoint_metrics'].append(timepoint_metrics)
            cell_counts.append(n_cells)
            avg_cell_sizes.append(avg_size)
        
        # Overall statistics
        metrics['overall_stats'] = {
            'mean_cell_count': float(np.mean(cell_counts)),
            'std_cell_count': float(np.std(cell_counts)),
            'mean_cell_size': float(np.mean(avg_cell_sizes)),
            'std_cell_size': float(np.std(avg_cell_sizes)),
            'consistent_detection': float(np.std(cell_counts) / np.mean(cell_counts)) if np.mean(cell_counts) > 0 else float('inf')
        }
        
        logger.info(f"Validation complete: {metrics['overall_stats']['mean_cell_count']:.1f} ± {metrics['overall_stats']['std_cell_count']:.1f} cells per frame")
        
        return metrics
        
    except Exception as e:
        logger.error(f"Validation failed: {e}")
        return {
            'file_path': str(seg_path),
            'error': str(e),
            'validation_timestamp': datetime.now().isoformat()
        }


if __name__ == "__main__":
    # Example usage and testing
    if CELLPOSE_AVAILABLE:
        print("🔬 Cellpose Segmentation Module")
        print(f"✅ Cellpose available: {cellpose.__version__}")
        print(f"🖥️  GPU available: {use_gpu()}")
        print(f"🤖 SAM available: {SAM_AVAILABLE}")
        
        # Test GPU functionality
        if use_gpu():
            print("🚀 GPU acceleration ready")
        else:
            print("⚠️  Running on CPU (slower)")
    else:
        print("❌ Cellpose not available")
        print("📦 Install with: pip install cellpose[gui]")
