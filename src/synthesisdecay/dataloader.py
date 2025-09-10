"""
Data loader for converting ND2 files to Zarr format for synthesis decay analysis.

This module handles:
1. Loading ND2 files and extracting metadata
2. Converting multi-dimensional data to zarr format
3. Organizing data by timepoints, channels, positions, etc.
4. Preserving metadata for downstream analysis
"""

import os
from pathlib import Path
import numpy as np
import zarr
from typing import Dict, List, Tuple, Optional, Union
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ND2DataLoader:
    """
    Data loader for ND2 files with conversion to Zarr format.
    """
    
    def __init__(self, input_dir: Union[str, Path], output_dir: Union[str, Path]):
        """
        Initialize the data loader.
        
        Args:
            input_dir: Directory containing ND2 files
            output_dir: Directory to save Zarr files
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def investigate_nd2_structure(self, nd2_path: Union[str, Path]) -> Dict:
        """
        Investigate the structure and metadata of an ND2 file.
        
        Args:
            nd2_path: Path to the ND2 file
            
        Returns:
            Dictionary containing file structure information
        """
        # TODO: Implement ND2 file investigation
        # - Read metadata
        # - Determine dimensions (T, C, Z, Y, X)
        # - Extract channel information
        # - Get timing information
        # - Analyze data types and sizes
        pass
    
    def extract_metadata(self, nd2_path: Union[str, Path]) -> Dict:
        """
        Extract comprehensive metadata from ND2 file.
        
        Args:
            nd2_path: Path to the ND2 file
            
        Returns:
            Dictionary containing metadata
        """
        # TODO: Implement metadata extraction
        # - Acquisition parameters
        # - Channel names and wavelengths
        # - Pixel size and calibration
        # - Time intervals
        # - Position information
        pass
    
    def split_by_timepoints(self, nd2_data, metadata: Dict) -> List[np.ndarray]:
        """
        Split ND2 data by timepoints for time-series analysis.
        
        Args:
            nd2_data: Loaded ND2 data
            metadata: File metadata
            
        Returns:
            List of arrays, one per timepoint
        """
        # TODO: Implement timepoint splitting
        # - Handle different time series structures
        # - Preserve channel and position information
        # - Return organized data structure
        pass
    
    def split_by_channels(self, nd2_data, metadata: Dict) -> Dict[str, np.ndarray]:
        """
        Split ND2 data by channels.
        
        Args:
            nd2_data: Loaded ND2 data
            metadata: File metadata
            
        Returns:
            Dictionary mapping channel names to data arrays
        """
        # TODO: Implement channel splitting
        # - Map channel indices to names
        # - Handle multi-channel data
        # - Preserve spatial and temporal dimensions
        pass
    
    def split_by_positions(self, nd2_data, metadata: Dict) -> Dict[str, np.ndarray]:
        """
        Split ND2 data by field positions (for multi-position imaging).
        
        Args:
            nd2_data: Loaded ND2 data (ND2File object)
            metadata: File metadata
            
        Returns:
            Dictionary mapping position names to data arrays
        """
        import nd2
        
        if not isinstance(nd2_data, nd2.ND2File):
            raise ValueError("nd2_data must be an open ND2File object")
        
        # Convert to xarray for easier indexing
        data_xr = nd2_data.to_xarray()
        
        # Get dimensions
        sizes = dict(nd2_data.sizes) if hasattr(nd2_data, 'sizes') else {}
        n_positions = sizes.get('P', sizes.get('p', 1))
        
        position_data = {}
        
        for pos in range(n_positions):
            # Extract data for this position using xarray integer indexing
            if 'P' in data_xr.dims:
                pos_data = data_xr.isel(P=pos).values
            elif 'p' in data_xr.dims:
                pos_data = data_xr.isel(p=pos).values
            else:
                pos_data = data_xr.values
            position_data[f"position_{pos:02d}"] = pos_data
            
        return position_data
    
    def convert_to_zarr(self, 
                       data: np.ndarray, 
                       output_path: Union[str, Path],
                       metadata: Dict,
                       chunk_size: Optional[Tuple] = None,
                       compression: str = 'gzip') -> None:
        """
        Convert data array to Zarr format with metadata.
        
        Args:
            data: NumPy array to convert
            output_path: Path for output Zarr file
            metadata: Metadata to store with the array
            chunk_size: Chunk size for Zarr array
            compression: Compression algorithm
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Determine optimal chunk size if not provided
        if chunk_size is None:
            chunk_size = get_optimal_chunk_size(data.shape)
        
        # Create zarr array with proper API
        try:
            # Try Zarr v3 API first  
            z = zarr.create(shape=data.shape, 
                           dtype=data.dtype, 
                           chunks=chunk_size,
                           store=str(output_path),
                           overwrite=True)
        except Exception as e:
            logger.warning(f"Zarr v3 creation failed, trying v2: {e}")
            # Fallback to v2 API
            z = zarr.open(str(output_path), mode='w', 
                         shape=data.shape, 
                         dtype=data.dtype, 
                         chunks=chunk_size,
                         zarr_format=2,
                         compressor=zarr.Blosc(cname=compression))
        
        # Write data
        z[:] = data
        
        # Store metadata as attributes
        for key, value in metadata.items():
            try:
                z.attrs[key] = value
            except Exception as e:
                logger.warning(f"Could not store metadata key '{key}': {e}")
        
        # Store additional info
        z.attrs['original_shape'] = data.shape
        z.attrs['original_dtype'] = str(data.dtype)
        z.attrs['chunk_size'] = chunk_size
        z.attrs['compressor'] = compression
        
        logger.info(f"Saved Zarr array to {output_path}")
        logger.info(f"Shape: {data.shape}, Dtype: {data.dtype}, Chunks: {chunk_size}")
    
    def process_single_nd2(self, nd2_path: Union[str, Path]) -> None:
        """
        Process a single ND2 file and convert to organized Zarr files.
        
        Args:
            nd2_path: Path to the ND2 file to process
        """
        # TODO: Implement single file processing pipeline
        # 1. Load and investigate ND2 file
        # 2. Extract metadata
        # 3. Split data as needed (time, channels, positions)
        # 4. Convert each split to Zarr
        # 5. Organize output structure
        pass
    
    def process_directory(self) -> None:
        """
        Process all ND2 files in the input directory.
        """
        # TODO: Implement batch processing
        # - Find all ND2 files in input directory
        # - Process each file
        # - Handle errors gracefully
        # - Log progress
        pass
    
    def create_dataset_index(self) -> Dict:
        """
        Create an index of all processed Zarr files for easy access.
        
        Returns:
            Dictionary containing dataset organization information
        """
        # TODO: Implement dataset indexing
        # - Map original ND2 files to Zarr outputs
        # - Create lookup tables for experiments
        # - Generate summary statistics
        pass


def get_optimal_chunk_size(data_shape: Tuple, target_chunk_mb: int = 64) -> Tuple:
    """
    Calculate optimal chunk size for Zarr arrays based on data shape.
    
    Args:
        data_shape: Shape of the data array
        target_chunk_mb: Target chunk size in MB
        
    Returns:
        Optimal chunk size tuple
    """
    if len(data_shape) == 4:  # (T, C, Y, X)
        t, c, y, x = data_shape
        
        # For time series data, chunk by time and full spatial frames
        # This is optimal for accessing individual timepoints
        target_bytes = target_chunk_mb * 1024 * 1024
        
        # Calculate bytes per frame (C, Y, X)
        bytes_per_frame = c * y * x * 2  # assuming uint16
        
        # How many frames fit in target chunk size?
        frames_per_chunk = max(1, target_bytes // bytes_per_frame)
        frames_per_chunk = min(frames_per_chunk, t)  # Don't exceed total frames
        
        return (frames_per_chunk, c, y, x)
    
    elif len(data_shape) == 3:  # (T, Y, X) or (C, Y, X)
        dim1, y, x = data_shape
        target_bytes = target_chunk_mb * 1024 * 1024
        
        bytes_per_frame = y * x * 2  # assuming uint16
        frames_per_chunk = max(1, target_bytes // bytes_per_frame)
        frames_per_chunk = min(frames_per_chunk, dim1)
        
        return (frames_per_chunk, y, x)
    
    else:
        # Default: try to keep chunks around target size
        total_elements = np.prod(data_shape)
        elements_per_chunk = target_chunk_mb * 1024 * 1024 // 2  # uint16
        
        if total_elements <= elements_per_chunk:
            return data_shape
        
        # Simple approach: chunk first dimension
        chunk_first_dim = max(1, elements_per_chunk // np.prod(data_shape[1:]))
        chunk_first_dim = min(chunk_first_dim, data_shape[0])
        
        return (chunk_first_dim,) + data_shape[1:]


def validate_conversion(original_path: Union[str, Path], 
                       zarr_path: Union[str, Path]) -> bool:
    """
    Validate that Zarr conversion preserved data integrity.
    
    Args:
        original_path: Path to original ND2 file
        zarr_path: Path to converted Zarr file
        
    Returns:
        True if conversion is valid, False otherwise
    """
    # TODO: Implement validation
    # - Compare data checksums
    # - Verify metadata preservation
    # - Check array shapes and dtypes
    pass


def convert_nd2_to_zarr_by_conditions(nd2_path: Union[str, Path], 
                                      output_dir: Union[str, Path],
                                      condition_names: List[str],
                                      positions_per_condition: int) -> None:
    """
    Convert ND2 file to Zarr files organized by experimental conditions.
    
    Args:
        nd2_path: Path to the ND2 file
        output_dir: Base output directory (will create 'analysis' subfolder)
        condition_names: List of condition names (e.g., ['condition_1', 'condition_2', ...])
        positions_per_condition: Number of positions per condition
    """
    import nd2
    
    nd2_path = Path(nd2_path)
    output_dir = Path(output_dir)
    
    # Create analysis directory structure
    analysis_dir = output_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    
    # Create condition directories
    for condition in condition_names:
        condition_dir = analysis_dir / condition
        condition_dir.mkdir(exist_ok=True)
    
    logger.info(f"Processing ND2 file: {nd2_path}")
    logger.info(f"Output directory: {analysis_dir}")
    logger.info(f"Conditions: {condition_names}")
    logger.info(f"Positions per condition: {positions_per_condition}")
    
    # Open ND2 file and extract basic metadata
    with nd2.ND2File(nd2_path) as ndfile:
        
        # Get file info
        shape = ndfile.shape
        sizes = dict(ndfile.sizes) if hasattr(ndfile, 'sizes') else {}
        
        logger.info(f"ND2 shape: {shape}")
        logger.info(f"ND2 dimensions: {sizes}")
        
        total_positions = sizes.get('P', sizes.get('p', 1))
        expected_positions = len(condition_names) * positions_per_condition
        
        if total_positions != expected_positions:
            logger.warning(f"Position mismatch: Found {total_positions}, expected {expected_positions}")
        
        # Create basic metadata
        metadata = {
            'original_file': str(nd2_path),
            'original_shape': shape,
            'original_dtype': str(ndfile.dtype),
            'dimensions': sizes,
            'positions_per_condition': positions_per_condition,
            'condition_names': condition_names
        }
        
        # Convert to xarray for easier indexing
        logger.info("Converting ND2 to xarray...")
        data_xr = ndfile.to_xarray()
        
        logger.info(f"Xarray dimensions: {list(data_xr.dims)}")
        logger.info(f"Xarray shape: {data_xr.shape}")
        
        # Process each position and assign to conditions
        for pos_idx in range(total_positions):
            
            # Determine which condition this position belongs to
            condition_idx = pos_idx // positions_per_condition
            position_in_condition = pos_idx % positions_per_condition
            
            if condition_idx >= len(condition_names):
                logger.warning(f"Position {pos_idx} exceeds available conditions")
                continue
            
            condition_name = condition_names[condition_idx]
            
            logger.info(f"Processing position {pos_idx} -> {condition_name}/position_{position_in_condition:02d}")
            
            # Extract data for this position using xarray selection
            # Shape will be (T, C, Y, X) after extracting position
            if 'P' in data_xr.dims:
                # Position coordinates are strings like 'XYPos:0', 'XYPos:1', etc.
                # Use integer-based indexing to select by position index
                pos_data = data_xr.isel(P=pos_idx)
            elif 'p' in data_xr.dims:
                pos_data = data_xr.isel(p=pos_idx)
            else:
                # Single position case
                pos_data = data_xr
            
            # Convert to numpy array
            pos_data = pos_data.values
            
            # Create position-specific metadata
            pos_metadata = metadata.copy()
            pos_metadata.update({
                'condition': condition_name,
                'position_index': pos_idx,
                'position_in_condition': position_in_condition,
                'data_shape': pos_data.shape
            })
            
            # Save as Zarr
            zarr_filename = f"position_{position_in_condition:02d}.zarr"
            zarr_path = analysis_dir / condition_name / zarr_filename
            
            # Calculate optimal chunk size for this position data
            chunk_size = get_optimal_chunk_size(pos_data.shape, target_chunk_mb=64)
            
            # Convert to Zarr
            output_path = Path(zarr_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Create zarr array with proper v3 API
            try:
                # Try Zarr v3 API first
                z = zarr.create(shape=pos_data.shape, 
                               dtype=pos_data.dtype, 
                               chunks=chunk_size,
                               store=str(output_path),
                               overwrite=True)
            except Exception as e:
                logger.warning(f"Zarr v3 creation failed, trying v2: {e}")
                # Fallback to v2 API
                z = zarr.open(str(output_path), mode='w', 
                             shape=pos_data.shape, 
                             dtype=pos_data.dtype, 
                             chunks=chunk_size,
                             zarr_format=2,
                             compressor=zarr.Blosc(cname='gzip'))
            
            # Write data
            z[:] = pos_data
            
            # Store metadata
            for key, value in pos_metadata.items():
                try:
                    z.attrs[key] = value
                except Exception as e:
                    logger.warning(f"Could not store metadata key '{key}': {e}")
            
            logger.info(f"Saved: {zarr_path}")
            logger.info(f"Shape: {pos_data.shape}, Chunks: {chunk_size}")
    
    logger.info("Conversion complete!")
    
    # Create summary file
    summary_path = analysis_dir / "conversion_summary.txt"
    with open(summary_path, 'w') as f:
        f.write(f"ND2 to Zarr Conversion Summary\n")
        f.write(f"================================\n\n")
        f.write(f"Original file: {nd2_path}\n")
        f.write(f"Original shape: {shape}\n")
        f.write(f"Total positions: {total_positions}\n")
        f.write(f"Positions per condition: {positions_per_condition}\n\n")
        f.write(f"Conditions:\n")
        for i, condition in enumerate(condition_names):
            start_pos = i * positions_per_condition
            end_pos = start_pos + positions_per_condition - 1
            f.write(f"  {condition}: positions {start_pos}-{end_pos}\n")
    
    logger.info(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    # Example usage
    nd2_file = "path/to/your/file.nd2"
    output_directory = "path/to/output"
    conditions = ["condition_1", "condition_2", "condition_3", "condition_4"]
    positions_per_condition = 4
    
    convert_nd2_to_zarr_by_conditions(nd2_file, output_directory, conditions, positions_per_condition)
