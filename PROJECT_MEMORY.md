# Synthesis Decay Project - Memory Document

> **IMPORTANT**: This document serves as context memory for the AI assistant. **ALWAYS UPDATE THIS DOCUMENT** when significant changes are made to the project structure, implementation, or goals.

## Project Overview

### Core Goal
Analyze protein synthesis decay in live cells using time-lapse microscopy data. The project focuses on quantifying how protein synthesis changes over time in different experimental conditions using fluorescence intensity measurements.

### Experimental Setup
- **Data Format**: ND2 files from Nikon microscopy
- **Sample Data**: 11.95 GB file with shape `(139, 16, 2, 1200, 1200)`
  - 139 timepoints (20-minute intervals)
  - 16 positions (4 conditions × 4 replicates each)
  - 2 channels: 'HL_554' and 'HL_640'
  - 1200×1200 pixels (~0.325 µm pixel size)
- **Conditions**: 20H20S, 150H20S, 20H150S, control
- **Position mapping**: Positions 0-3 → condition 1, 4-7 → condition 2, etc.

## Current Implementation Status ✅

### 1. Environment Setup
- **Mamba environment**: `D:\GITHUB_SOFTWARE\mamba_envs\synthesisdecay`
- **Python 3.11** with scientific stack
- **Key packages installed**:
  - nd2 (for ND2 file reading)
  - zarr (for efficient data storage)
  - numpy, pandas, matplotlib, seaborn
  - scikit-learn, scikit-image
  - polars, pyarrow (for fast data processing)
  - cellpose (for segmentation - to be used)
  - napari (for visualization - to be used)

### 2. Data Loader Implementation (`src/synthesisdecay/dataloader.py`)
**Status**: ✅ COMPLETE AND WORKING

#### Key Functions:
- `convert_nd2_to_zarr_by_conditions()`: Main conversion function
- `ND2DataLoader` class: Structured approach for batch processing
- `get_optimal_chunk_size()`: Calculates efficient chunking for time-series data
- `investigate_nd2_file()`: Debug and analysis functions (in notebook)

#### Technical Achievements:
- ✅ **ND2 file reading**: Using `nd2.ND2File` with `to_xarray()` conversion
- ✅ **Position indexing**: Fixed string-based position coordinates ('XYPos:0', etc.) using `isel()`
- ✅ **Zarr v3 compatibility**: Handles both v3 and v2 APIs with fallback
- ✅ **Condition organization**: Splits 16 positions into 4 condition folders
- ✅ **Optimal chunking**: Time-series optimized chunks for efficient access
- ✅ **Metadata preservation**: Stores experimental parameters in Zarr attributes

#### Output Structure:
```
analysis/
├── 20H20S/     (positions 0-3)
│   ├── position_00.zarr  # Shape: (139, 2, 1200, 1200)
│   ├── position_01.zarr
│   ├── position_02.zarr
│   └── position_03.zarr
├── 150H20S/    (positions 4-7)
├── 20H150S/    (positions 8-11)
├── control/    (positions 12-15)
└── conversion_summary.txt
```

### 3. Investigation Tools (`notebooks/synthesisdecay.ipynb`)
**Status**: ✅ COMPLETE (notebook was deleted after successful conversion)

#### Implemented Functions:
- `investigate_nd2_file()`: Comprehensive file structure analysis
- `preview_nd2_data()`: Visual preview of sample images
- `analyze_nd2_directory()`: Batch analysis of multiple files

## Immediate Next Steps 🎯

### 1. Napari Visualization Integration (HIGH PRIORITY)
**Goal**: Create an easy way to view timelapses in napari for quality control and exploration.

**Implementation Plan**:
- Create `src/synthesisdecay/visualization.py`
- Function: `load_zarr_in_napari(zarr_path, channels=['HL_554', 'HL_640'])`
- Function: `compare_conditions_napari(analysis_dir, condition_names)`
- Add notebook cells for interactive napari viewing
- Support for:
  - Multi-channel overlay
  - Time-lapse playback
  - Side-by-side condition comparison
  - ROI selection for analysis

### 2. Cellpose Segmentation Pipeline
**Goal**: Segment cells in each timepoint for quantitative analysis.

**Implementation Plan**:
- Create `src/synthesisdecay/segmentation.py`
- Integrate cellpose-SAM for cell segmentation
- Functions for:
  - `segment_position(zarr_path, model_type='cyto')`
  - `segment_all_positions(analysis_dir)`
  - Quality control visualization
- Save segmentation masks as separate Zarr arrays

### 3. Intensity Quantification
**Goal**: Extract fluorescence intensities from segmented cells over time.

**Implementation Plan**:
- Create `src/synthesisdecay/analysis.py`
- Functions for:
  - `extract_cell_intensities(zarr_path, mask_path)`
  - `track_cells_over_time()` (if needed)
  - `calculate_synthesis_decay_metrics()`
- Output: Parquet files with cell-level time-series data

### 4. Statistical Analysis & Visualization
**Goal**: Compare synthesis decay between conditions.

**Implementation Plan**:
- Decay curve fitting (exponential models)
- Statistical comparisons between conditions
- Publication-ready plots
- Summary statistics and effect sizes

## Technical Notes & Lessons Learned

### Critical Fixes Applied:
1. **ND2 Position Indexing**: Positions are strings ('XYPos:0') not integers → use `isel()` not `sel()`
2. **Zarr API Compatibility**: v3 uses `zarr.create()`, v2 uses `zarr.open()` with `compressor`
3. **Memory Optimization**: Chunk sizes optimized for time-series access patterns

### File Paths & Structure:
- **Project root**: `D:\GITHUB_SOFTWARE\synthesisdecay`
- **Source code**: `src/synthesisdecay/`
- **Data input**: Network drive `Z:/mshannon/2025/August/...`
- **Data output**: `analysis/` folder in project root
- **Environment**: `D:\GITHUB_SOFTWARE\mamba_envs\synthesisdecay`

### Data Characteristics:
- **File size**: 11.95 GB original → ~16 Zarr files (~750 MB each estimated)
- **Time resolution**: 20-minute intervals, 139 timepoints (≈46 hours total)
- **Spatial resolution**: 0.325 µm/pixel
- **Channels**: HL_554 (synthesis marker), HL_640 (reference/control)

## Future Milestones

### Phase 1: Visualization & QC (Next Session)
- Napari integration for timelapse viewing
- Quality control tools for data validation

### Phase 2: Segmentation Pipeline
- Cellpose integration for cell segmentation
- Segmentation quality control and optimization

### Phase 3: Quantitative Analysis
- Intensity extraction from segmented cells
- Synthesis decay curve analysis
- Statistical comparisons between conditions

### Phase 4: Publication & Documentation
- Automated analysis pipeline
- Publication-ready figures
- Complete documentation and examples

## Environment Recreation Commands

```bash
# Create environment
mamba create -p D:\GITHUB_SOFTWARE\mamba_envs\synthesisdecay python=3.11 -c conda-forge

# Activate environment
mamba activate D:\GITHUB_SOFTWARE\mamba_envs\synthesisdecay

# Install packages
mamba install numpy pandas matplotlib seaborn scipy scikit-learn scikit-image -c conda-forge -y
mamba install jupyter jupyterlab ipykernel -c conda-forge -y
mamba install zarr tifffile pillow opencv -c conda-forge -y
mamba install polars pyarrow -c conda-forge -y
mamba install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia -y
mamba install napari trackpy plotly dask -c conda-forge -y
pip install nd2
pip install cellpose
pip install segment-anything

# Register kernel
python -m ipykernel install --user --name synthesisdecay --display-name "Python (synthesisdecay)"
```

---

**Last Updated**: Session ending after successful ND2→Zarr conversion
**Next Session Priority**: Napari visualization integration
**Status**: Ready for Phase 1 implementation
