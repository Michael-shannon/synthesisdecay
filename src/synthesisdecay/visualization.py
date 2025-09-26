"""
Visualization functions for synthesis decay analysis.

This module provides plotting functions for time-course data with colorblind-friendly palettes,
and interactive Napari visualization for multi-dimensional image data.
"""

import numpy as np
import matplotlib.pyplot as plt
# Removed seaborn and polars dependencies for minimal environment compatibility
import pandas as pd
import zarr
from pathlib import Path
from typing import Optional, Tuple, List, Union, Dict, Any
import logging

# Napari imports (optional - will handle import errors gracefully)
try:
    import napari
    from napari.utils import progress
    NAPARI_AVAILABLE = True
except ImportError:
    NAPARI_AVAILABLE = False
    napari = None

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Colorblind-friendly palette
COLORBLIND_PALETTE = [
    '#377eb8',  # Blue
    '#4daf4a',  # Green  
    '#984ea3',  # Purple
    '#ff7f00',  # Orange
    '#ffff33',  # Yellow
    '#a65628',  # Brown
    '#f781bf',  # Pink
    '#999999'   # Gray
]

def set_plotting_style():
    """Set consistent plotting style for all figures."""
    plt.style.use('default')
    
    # Set matplotlib parameters for consistent styling
    plt.rcParams.update({
        'font.size': 12,
        'axes.labelsize': 14,
        'axes.titlesize': 16,
        'xtick.labelsize': 11,
        'ytick.labelsize': 11,
        'legend.fontsize': 12,
        'figure.titlesize': 18,
        'lines.linewidth': 2,
        'axes.linewidth': 1.2,
        'grid.alpha': 0.3,
        'axes.prop_cycle': plt.cycler('color', COLORBLIND_PALETTE)  # Use our colorblind palette
    })
def _plot_shaded(ax, x, y, yerr, label: str, color: str):
    line = ax.plot(x, y, label=label, color=color, marker='o', markersize=3, alpha=0.9)[0]
    ax.fill_between(x, y - yerr, y + yerr, color=color, alpha=0.2)
    return line


def summarize_intensity(
    df: pd.DataFrame,
    *,
    time_col: str = 'time_minutes',
    intensity_col: str = 'mean_intensity',
    by_cols: List[str] = ['condition', 'time_minutes']
) -> pd.DataFrame:
    """Compute mean and SEM of intensity for plotting.

    Returns a DataFrame with columns by_cols + ['mean_intensity','sem_intensity','n']
    """
    if df.empty:
        return df
    g = df.groupby(by_cols)[intensity_col]
    out = pd.DataFrame({
        'mean_intensity': g.mean(),
        'sem_intensity': g.sem(ddof=1),
        'n': g.count(),
    }).reset_index()
    return out


def plot_timecourses_shaded(
    df: pd.DataFrame,
    *,
    condition_col: str = 'condition',
    time_col: str = 'time_minutes',
    intensity_col: str = 'mean_intensity',
    layout: str = 'overlay',  # 'overlay' | 'small_multiples'
    show_points: bool = False,
    point_alpha: float = 0.15,
    figsize: Tuple[int, int] = (12, 6),
    title: Optional[str] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> Tuple[plt.Figure, Union[plt.Axes, List[plt.Axes]]]:
    """Plot shaded error regions per condition with either overlay or small multiples layout."""
    set_plotting_style()
    summary = summarize_intensity(df, time_col=time_col, intensity_col=intensity_col, by_cols=[condition_col, time_col])
    conditions = summary[condition_col].unique().tolist()

    if layout == 'overlay' or len(conditions) == 1:
        fig, ax = plt.subplots(figsize=figsize)
        for i, cond in enumerate(conditions):
            sub = summary[summary[condition_col] == cond]
            color = COLORBLIND_PALETTE[i % len(COLORBLIND_PALETTE)]
            _plot_shaded(ax, sub[time_col].values, sub['mean_intensity'].values, sub['sem_intensity'].values, cond, color)
            if show_points:
                raw = df[df[condition_col] == cond]
                ax.scatter(raw[time_col].values, raw[intensity_col].values, s=10, color=color, alpha=point_alpha)
        ax.set_xlabel('Time (minutes)', fontweight='bold')
        ax.set_ylabel('Mean Intensity', fontweight='bold')
        if title:
            ax.set_title(title, fontweight='bold', pad=15)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(title='Condition')
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
        return fig, ax

    # small multiples
    n = len(conditions)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 5, nrows * 4), squeeze=False, sharey=True)
    for idx, cond in enumerate(conditions):
        r, c = divmod(idx, ncols)
        ax = axes[r][c]
        sub = summary[summary[condition_col] == cond]
        color = COLORBLIND_PALETTE[idx % len(COLORBLIND_PALETTE)]
        _plot_shaded(ax, sub[time_col].values, sub['mean_intensity'].values, sub['sem_intensity'].values, cond, color)
        if show_points:
            raw = df[df[condition_col] == cond]
            ax.scatter(raw[time_col].values, raw[intensity_col].values, s=10, color=color, alpha=point_alpha)
        ax.set_title(cond, fontweight='bold')
        ax.set_xlabel('Time (minutes)')
        ax.set_ylabel('Mean Intensity')
        ax.grid(True, alpha=0.3, linestyle='--')
    # Hide any unused axes
    total_axes = nrows * ncols
    for j in range(n, total_axes):
        r, c = divmod(j, ncols)
        axes[r][c].axis('off')
    if title:
        fig.suptitle(title, fontweight='bold', y=1.02)
    plt.tight_layout()
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig, list(axes.ravel())


def plot_intensity_timecourse(
    df: pd.DataFrame,
    channel_name: str,
    time_col: str = 'time_minutes',
    intensity_col: str = 'mean_intensity',
    error_col: str = 'sem_intensity',
    condition_col: str = 'condition',
    figsize: Tuple[int, int] = (12, 8),
    title: Optional[str] = None,
    save_path: Optional[Union[str, Path]] = None
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot intensity timecourse with error bars for multiple conditions.
    
    Args:
        df: Pandas DataFrame with quantified data
        channel_name: Name of the channel being plotted
        time_col: Column name for time values
        intensity_col: Column name for intensity values
        error_col: Column name for error values (SEM or CI)
        condition_col: Column name for experimental conditions
        figsize: Figure size tuple
        title: Optional custom title
        save_path: Optional path to save the figure
        
    Returns:
        tuple: (figure, axes) objects
    """
    set_plotting_style()
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Use pandas for all operations
    logger.info("Using Pandas DataFrame for plotting...")
    pandas_df = df.groupby([condition_col, time_col]).agg({
        intensity_col: 'mean',
        error_col: 'mean',
    }).reset_index()
    pandas_df.columns = [condition_col, time_col, 'mean_intensity', 'sem_intensity']
    conditions = df[condition_col].unique().tolist()
    
    logger.info(f"Plotting {len(conditions)} conditions for {channel_name}")
    
    # Plot each condition using pandas operations
    for i, condition in enumerate(conditions):
        condition_data = pandas_df[pandas_df[condition_col] == condition]
        
        if len(condition_data) == 0:
            logger.warning(f"No data found for condition: {condition}")
            continue
        
        # Extract data for plotting
        time_points = condition_data[time_col].values
        intensities = condition_data['mean_intensity'].values
        errors = condition_data['sem_intensity'].values
        
        # Plot with error bars
        color = COLORBLIND_PALETTE[i % len(COLORBLIND_PALETTE)]
        ax.errorbar(
            time_points, 
            intensities, 
            yerr=errors,
            label=condition,
            color=color,
            marker='o',
            markersize=4,
            capsize=3,
            capthick=1.5,
            alpha=0.8
        )
        
        logger.info(f"  {condition}: {len(time_points)} timepoints")
    
    # Customize plot
    ax.set_xlabel('Time (minutes)', fontweight='bold')
    ax.set_ylabel(f'Mean Intensity ({intensity_col})', fontweight='bold')
    
    if title is None:
        title = f'Intensity Timecourse - {channel_name} Channel'
    ax.set_title(title, fontweight='bold', pad=20)
    
    # Add legend
    legend = ax.legend(
        title='Condition',
        frameon=True,
        fancybox=True,
        shadow=True,
        loc='best'
    )
    # Set title font weight manually
    legend.get_title().set_fontweight('bold')
    
    # Add grid
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Format axes
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Tight layout
    plt.tight_layout()
    
    # Save if requested
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Figure saved to {save_path}")
    
    return fig, ax


def plot_intensity_comparison(
    df: pd.DataFrame,
    channel_name: str,
    timepoint: int,
    intensity_col: str = 'mean_intensity',
    condition_col: str = 'condition',
    figsize: Tuple[int, int] = (10, 6),
    title: Optional[str] = None,
    save_path: Optional[Union[str, Path]] = None
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot intensity comparison across conditions at a specific timepoint.
    
    Args:
        df: Pandas DataFrame with quantified data
        channel_name: Name of the channel being plotted
        timepoint: Timepoint to analyze
        intensity_col: Column name for intensity values
        condition_col: Column name for experimental conditions
        figsize: Figure size tuple
        title: Optional custom title
        save_path: Optional path to save the figure
        
    Returns:
        tuple: (figure, axes) objects
    """
    set_plotting_style()
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Filter data for specific timepoint using pandas
    timepoint_data = df[df['timepoint'] == timepoint].copy()
    
    if len(timepoint_data) == 0:
        raise ValueError(f"No data found for timepoint {timepoint}")
    
    # Create box plot using matplotlib instead of seaborn
    conditions = timepoint_data[condition_col].unique()
    positions = range(len(conditions))
    
    box_data = []
    for condition in conditions:
        condition_values = timepoint_data[timepoint_data[condition_col] == condition][intensity_col].values
        box_data.append(condition_values)
    
    # Create box plot
    bp = ax.boxplot(box_data, positions=positions, patch_artist=True)
    
    # Color the boxes
    for i, patch in enumerate(bp['boxes']):
        patch.set_facecolor(COLORBLIND_PALETTE[i % len(COLORBLIND_PALETTE)])
        patch.set_alpha(0.7)
    
    # Add individual points
    for i, condition in enumerate(conditions):
        condition_values = timepoint_data[timepoint_data[condition_col] == condition][intensity_col].values
        x_vals = np.random.normal(i, 0.04, size=len(condition_values))  # Add some jitter
        ax.scatter(x_vals, condition_values, color='black', alpha=0.6, s=20)
    
    # Set x-axis labels
    ax.set_xticks(positions)
    ax.set_xticklabels(conditions)
    
    # Customize plot
    ax.set_xlabel('Condition', fontweight='bold')
    ax.set_ylabel(f'Intensity ({intensity_col})', fontweight='bold')
    
    if title is None:
        time_minutes = timepoint * 20  # Assuming 20-minute intervals
        title = f'Intensity Comparison - {channel_name} Channel (t={time_minutes} min)'
    ax.set_title(title, fontweight='bold', pad=20)
    
    # Format axes
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')
    
    # Rotate x-axis labels if needed
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    
    # Tight layout
    plt.tight_layout()
    
    # Save if requested
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Figure saved to {save_path}")
    
    return fig, ax


def plot_dual_channel_timecourse(
    df_channel1: pd.DataFrame,
    df_channel2: pd.DataFrame,
    channel1_name: str,
    channel2_name: str,
    time_col: str = 'time_minutes',
    intensity_col: str = 'mean_intensity',
    error_col: str = 'sem_intensity',
    condition_col: str = 'condition',
    figsize: Tuple[int, int] = (15, 6),
    save_path: Optional[Union[str, Path]] = None
) -> Tuple[plt.Figure, List[plt.Axes]]:
    """
    Plot timecourse for both channels side by side.
    
    Args:
        df_channel1: DataFrame for first channel
        df_channel2: DataFrame for second channel
        channel1_name: Name of first channel
        channel2_name: Name of second channel
        time_col: Column name for time values
        intensity_col: Column name for intensity values
        error_col: Column name for error values
        condition_col: Column name for experimental conditions
        figsize: Figure size tuple
        save_path: Optional path to save the figure
        
    Returns:
        tuple: (figure, list_of_axes)
    """
    set_plotting_style()
    
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=False)
    
    # Plot both channels using pandas operations
    for i, (df, channel_name, ax) in enumerate([(df_channel1, channel1_name, axes[0]), 
                                                 (df_channel2, channel2_name, axes[1])]):
        
        conditions = df[condition_col].unique().tolist()
        
        # Calculate summary statistics using pandas
        summary_df = df.groupby([condition_col, time_col]).agg({
            intensity_col: 'mean',
            error_col: 'mean'
        }).reset_index()
        summary_df.columns = [condition_col, time_col, 'mean_intensity', 'sem_intensity']
        
        # Plot each condition
        for j, condition in enumerate(conditions):
            condition_data = summary_df[summary_df[condition_col] == condition]
            
            if len(condition_data) == 0:
                continue
            
            time_points = condition_data[time_col].values
            intensities = condition_data['mean_intensity'].values
            errors = condition_data['sem_intensity'].values
            
            color = COLORBLIND_PALETTE[j % len(COLORBLIND_PALETTE)]
            ax.errorbar(
                time_points, 
                intensities, 
                yerr=errors,
                label=condition,
                color=color,
                marker='o',
                markersize=4,
                capsize=3,
                capthick=1.5,
                alpha=0.8
            )
        
        # Customize subplot
        ax.set_xlabel('Time (minutes)', fontweight='bold')
        ax.set_ylabel(f'Mean Intensity', fontweight='bold')
        ax.set_title(f'{channel_name} Channel', fontweight='bold', pad=15)
        legend = ax.legend(title='Condition')
        legend.get_title().set_fontweight('bold')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    # Overall title
    fig.suptitle('Dual Channel Intensity Timecourse', fontsize=18, fontweight='bold', y=1.02)
    
    # Tight layout
    plt.tight_layout()
    
    # Save if requested
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Figure saved to {save_path}")
    
    return fig, axes


def create_summary_report(
    master_dataframes: Dict[str, pd.DataFrame],
    output_dir: Union[str, Path],
    condition_names: List[str],
    channel_names: List[str]
):
    """
    Create a comprehensive summary report with all visualizations.
    
    Args:
        master_dataframes: Dictionary of DataFrames for each channel
        output_dir: Directory to save the report
        condition_names: List of condition names
        channel_names: List of channel names
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Creating summary report in {output_dir}")
    
    # Individual channel timecourses
    for channel_name, df in master_dataframes.items():
        fig, ax = plot_intensity_timecourse(
            df,
            channel_name=channel_name,
            figsize=(12, 8),
            save_path=output_dir / f"{channel_name}_timecourse.png"
        )
        plt.close(fig)
    
    # Dual channel comparison
    if len(master_dataframes) == 2:
        channel1, channel2 = list(master_dataframes.keys())
        fig, axes = plot_dual_channel_timecourse(
            master_dataframes[channel1],
            master_dataframes[channel2],
            channel1,
            channel2,
            figsize=(15, 6),
            save_path=output_dir / "dual_channel_comparison.png"
        )
        plt.close(fig)
    
    logger.info("Summary report created successfully")


# =============================================================================
# NAPARI VISUALIZATION FUNCTIONS
# =============================================================================

def check_napari_available():
    """Check if Napari is available and provide installation instructions if not."""
    if not NAPARI_AVAILABLE:
        print("❌ Napari is not installed!")
        print("\n📦 To install Napari, run:")
        print("   mamba install -c conda-forge napari pyqt")
        print("   # or")
        print("   pip install napari[all]")
        print("\n🔧 For GUI support, you may also need:")
        print("   mamba install -c conda-forge pyqt")
        return False
    return True


def load_zarr_data_for_napari(zarr_path: Union[str, Path]) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Load Zarr data optimized for Napari visualization.
    
    Args:
        zarr_path: Path to Zarr file
        
    Returns:
        tuple: (image_data, metadata_dict)
    """
    zarr_path = Path(zarr_path)
    
    try:
        # Load Zarr v3 data
        zarr_array = zarr.open_array(str(zarr_path), mode='r')
        
        # Load data into memory (for smaller datasets) or use dask for larger ones
        if zarr_array.nbytes < 1e9:  # Less than 1GB, load into memory
            data = np.array(zarr_array)
            logger.info(f"Loaded {zarr_path.name} into memory: {data.shape}, {data.dtype}")
        else:
            # For larger datasets, keep as zarr array (lazy loading)
            data = zarr_array
            logger.info(f"Using lazy loading for large dataset: {zarr_array.shape}, {zarr_array.dtype}")
        
        # Extract metadata
        metadata = dict(zarr_array.attrs) if hasattr(zarr_array, 'attrs') else {}
        metadata['zarr_path'] = str(zarr_path)
        metadata['shape'] = zarr_array.shape
        metadata['dtype'] = str(zarr_array.dtype)
        
        return data, metadata
        
    except Exception as e:
        logger.error(f"Error loading {zarr_path}: {e}")
        raise


def create_napari_viewer(
    title: str = "Synthesis Decay Analysis",
    show: bool = True
) -> 'napari.Viewer':
    """
    Create a new Napari viewer with optimal settings.
    
    Args:
        title: Window title
        show: Whether to show the viewer immediately
        
    Returns:
        napari.Viewer: The viewer instance
    """
    if not check_napari_available():
        raise ImportError("Napari is not available. Please install it first.")
    
    viewer = napari.Viewer(title=title, show=show)
    
    # Set optimal viewer settings
    viewer.window.qt_viewer.dockConsole.setVisible(True)  # Show console
    viewer.window.qt_viewer.dockLayerControls.setVisible(True)  # Show layer controls
    
    return viewer


def add_zarr_to_napari(
    viewer: 'napari.Viewer',
    zarr_path: Union[str, Path],
    name: Optional[str] = None,
    colormap: str = 'viridis',
    contrast_limits: Optional[Tuple[float, float]] = None,
    channel_axis: int = 1,
    time_axis: int = 0
) -> 'napari.layers.Image':
    """
    Add Zarr data to Napari viewer as an image layer.
    
    Args:
        viewer: Napari viewer instance
        zarr_path: Path to Zarr file
        name: Layer name (defaults to filename)
        colormap: Colormap for visualization
        contrast_limits: Optional contrast limits (min, max)
        channel_axis: Axis for channels (C dimension)
        time_axis: Axis for time (T dimension)
        
    Returns:
        napari.layers.Image: The added image layer
    """
    zarr_path = Path(zarr_path)
    
    # Load data
    data, metadata = load_zarr_data_for_napari(zarr_path)
    
    # Set default name
    if name is None:
        name = zarr_path.stem
    
    # Determine scale based on metadata
    scale = [1.0] * data.ndim
    if 'axesCalibration' in metadata:
        # Use calibration info if available
        calibration = metadata['axesCalibration']
        if len(calibration) >= 2:
            scale[-2:] = calibration[:2]  # Y, X dimensions
    
    # Add to viewer
    layer = viewer.add_image(
        data,
        name=name,
        colormap=colormap,
        contrast_limits=contrast_limits,
        scale=scale,
        metadata=metadata
    )
    
    logger.info(f"Added {name} to Napari viewer")
    return layer


def add_segmentation_to_napari(
    viewer: 'napari.Viewer',
    segmentation_path: Union[str, Path],
    name: Optional[str] = None,
    opacity: float = 0.7,
    visible: bool = True
) -> 'napari.layers.Labels':
    """
    Add segmentation masks to Napari viewer as a labels layer.
    
    Args:
        viewer: Napari viewer instance
        segmentation_path: Path to segmentation Zarr file
        name: Layer name (defaults to filename)
        opacity: Layer opacity (0-1)
        visible: Whether layer is initially visible
        
    Returns:
        napari.layers.Labels: The added labels layer
    """
    if not check_napari_available():
        raise ImportError("Napari is not available. Please install it first.")
    
    segmentation_path = Path(segmentation_path)
    
    # Load segmentation data
    seg_data, seg_metadata = load_zarr_data_for_napari(segmentation_path)
    
    # Set default name
    if name is None:
        name = segmentation_path.stem.replace('_segmentation', '_masks')
    
    # Add as labels layer
    layer = viewer.add_labels(
        seg_data,
        name=name,
        opacity=opacity,
        visible=visible,
        metadata=seg_metadata
    )
    
    logger.info(f"Added segmentation {name} to Napari viewer")
    return layer


def load_position_with_segmentation(
    viewer: 'napari.Viewer',
    position_zarr_path: Union[str, Path],
    segmentation_zarr_path: Optional[Union[str, Path]] = None,
    channel_names: List[str] = ["HL_554", "HL_640"],
    colormaps: List[str] = ['green', 'magenta']
) -> Dict[str, Any]:
    """
    Load a position with both image data and segmentation masks.
    
    Args:
        viewer: Napari viewer instance
        position_zarr_path: Path to position image data
        segmentation_zarr_path: Path to segmentation masks (auto-detected if None)
        channel_names: Names of the channels
        colormaps: Colormaps for each channel
        
    Returns:
        Dict containing information about loaded layers
    """
    if not check_napari_available():
        raise ImportError("Napari is not available. Please install it first.")
    
    position_path = Path(position_zarr_path)
    
    # Auto-detect segmentation path if not provided
    if segmentation_zarr_path is None:
        segmentation_zarr_path = position_path.parent / f"{position_path.stem}_segmentation.zarr"
    else:
        segmentation_zarr_path = Path(segmentation_zarr_path)
    
    logger.info(f"Loading position: {position_path.name}")
    logger.info(f"Looking for segmentation: {segmentation_zarr_path.name}")
    
    # Load image data
    data, metadata = load_zarr_data_for_napari(position_path)
    position_name = position_path.stem
    
    layers_info = {
        'position_name': position_name,
        'image_layers': [],
        'segmentation_layer': None,
        'has_segmentation': segmentation_zarr_path.exists()
    }
    
    # Add image channels
    if data.ndim >= 4 and data.shape[1] > 1:  # Multi-channel (T, C, Y, X)
        for c in range(min(data.shape[1], len(channel_names))):
            channel_data = data[:, c, :, :]  # Shape: (T, Y, X)
            layer_name = f"{position_name}_{channel_names[c]}"
            colormap = colormaps[c % len(colormaps)]
            
            layer = viewer.add_image(
                channel_data,
                name=layer_name,
                colormap=colormap,
                metadata={**metadata, 'channel': c, 'channel_name': channel_names[c]}
            )
            layers_info['image_layers'].append(layer)
            
    else:  # Single channel or different structure
        layer = viewer.add_image(
            data,
            name=f"{position_name}_image",
            colormap=colormaps[0],
            metadata=metadata
        )
        layers_info['image_layers'].append(layer)
    
    # Add segmentation if available
    if segmentation_zarr_path.exists():
        try:
            seg_layer = add_segmentation_to_napari(
                viewer,
                segmentation_zarr_path,
                name=f"{position_name}_segmentation",
                opacity=0.5,
                visible=True
            )
            layers_info['segmentation_layer'] = seg_layer
            logger.info(f"✅ Loaded segmentation for {position_name}")
            
        except Exception as e:
            logger.warning(f"Could not load segmentation for {position_name}: {e}")
            layers_info['has_segmentation'] = False
    else:
        logger.info(f"⚠️  No segmentation found for {position_name}")
    
    return layers_info


def load_condition_data_to_napari(
    condition_dir: Union[str, Path],
    condition_name: str,
    viewer: Optional['napari.Viewer'] = None,
    colormaps: Optional[List[str]] = None
) -> 'napari.Viewer':
    """
    Load all position data for a condition into Napari.
    
    Args:
        condition_dir: Directory containing Zarr files for the condition
        condition_name: Name of the condition
        viewer: Optional existing viewer (creates new one if None)
        colormaps: List of colormaps for each channel
        
    Returns:
        napari.Viewer: The viewer with loaded data
    """
    if not check_napari_available():
        raise ImportError("Napari is not available. Please install it first.")
    
    condition_dir = Path(condition_dir)
    
    if viewer is None:
        viewer = create_napari_viewer(title=f"Condition: {condition_name}")
    
    # Default colormaps for dual-channel data
    if colormaps is None:
        colormaps = ['green', 'magenta']  # Common for fluorescence microscopy
    
    # Find all Zarr files
    zarr_files = sorted(list(condition_dir.glob("*.zarr")))
    
    if not zarr_files:
        logger.warning(f"No Zarr files found in {condition_dir}")
        return viewer
    
    logger.info(f"Loading {len(zarr_files)} positions for condition {condition_name}")
    
    # Load each position
    for i, zarr_file in enumerate(zarr_files):
        try:
            data, metadata = load_zarr_data_for_napari(zarr_file)
            
            # Extract position info
            position_name = zarr_file.stem
            
            # Determine if this is multi-channel data
            if data.ndim >= 4 and data.shape[1] > 1:  # Assuming (T, C, Y, X)
                # Split channels and add separately
                for c in range(data.shape[1]):
                    channel_data = data[:, c, :, :]  # Shape: (T, Y, X)
                    channel_name = f"{condition_name}_{position_name}_ch{c}"
                    colormap = colormaps[c % len(colormaps)]
                    
                    layer = viewer.add_image(
                        channel_data,
                        name=channel_name,
                        colormap=colormap,
                        metadata={**metadata, 'channel': c, 'position': position_name}
                    )
                    
            else:
                # Single channel or different data structure
                layer = viewer.add_image(
                    data,
                    name=f"{condition_name}_{position_name}",
                    colormap=colormaps[0],
                    metadata={**metadata, 'position': position_name}
                )
                
        except Exception as e:
            logger.error(f"Error loading {zarr_file}: {e}")
            continue
    
    logger.info(f"Loaded condition {condition_name} with {len(viewer.layers)} total layers")
    return viewer


def load_multi_condition_data_to_napari(
    analysis_dir: Union[str, Path],
    condition_names: List[str],
    viewer: Optional['napari.Viewer'] = None,
    max_positions_per_condition: int = 2
) -> 'napari.Viewer':
    """
    Load data from multiple conditions into Napari (limited positions to avoid overload).
    
    Args:
        analysis_dir: Base analysis directory
        condition_names: List of condition names to load
        viewer: Optional existing viewer
        max_positions_per_condition: Maximum positions to load per condition
        
    Returns:
        napari.Viewer: The viewer with loaded data
    """
    if not check_napari_available():
        raise ImportError("Napari is not available. Please install it first.")
    
    analysis_dir = Path(analysis_dir)
    
    if viewer is None:
        viewer = create_napari_viewer(title="Multi-Condition Analysis")
    
    # Color scheme for different conditions
    condition_colormaps = {
        'RUES2': ['green', 'red'],
        '20H20S': ['cyan', 'yellow'], 
        '150H20S': ['blue', 'orange'],
        '20H150S': ['magenta', 'gray']
    }
    
    for condition_name in condition_names:
        condition_dir = analysis_dir / condition_name
        
        if not condition_dir.exists():
            logger.warning(f"Condition directory not found: {condition_dir}")
            continue
        
        # Get limited number of zarr files
        zarr_files = sorted(list(condition_dir.glob("*.zarr")))[:max_positions_per_condition]
        
        colormaps = condition_colormaps.get(condition_name, ['viridis', 'plasma'])
        
        logger.info(f"Loading {len(zarr_files)} positions for {condition_name}")
        
        for zarr_file in zarr_files:
            try:
                data, metadata = load_zarr_data_for_napari(zarr_file)
                position_name = zarr_file.stem
                
                # Handle multi-channel data
                if data.ndim >= 4 and data.shape[1] > 1:  # (T, C, Y, X)
                    for c in range(min(data.shape[1], 2)):  # Limit to 2 channels
                        channel_data = data[:, c, :, :]
                        layer_name = f"{condition_name}_{position_name}_ch{c}"
                        
                        layer = viewer.add_image(
                            channel_data,
                            name=layer_name,
                            colormap=colormaps[c % len(colormaps)],
                            visible=False,  # Start with layers hidden to reduce visual clutter
                            metadata={**metadata, 'condition': condition_name, 'channel': c}
                        )
                        
            except Exception as e:
                logger.error(f"Error loading {zarr_file}: {e}")
                continue
    
    logger.info(f"Multi-condition viewer created with {len(viewer.layers)} layers")
    logger.info("💡 Tip: Use the layer controls to show/hide specific conditions and channels")
    
    return viewer


def create_napari_analysis_session(
    analysis_dir: Union[str, Path],
    condition_names: List[str],
    channel_names: List[str],
    quantified_data_dir: Optional[Union[str, Path]] = None
) -> Dict[str, Any]:
    """
    Create a comprehensive Napari analysis session with both image data and quantified results.
    
    Args:
        analysis_dir: Base analysis directory
        condition_names: List of condition names
        channel_names: List of channel names  
        quantified_data_dir: Optional directory with CSV files
        
    Returns:
        dict: Session information with viewer and data references
    """
    if not check_napari_available():
        raise ImportError("Napari is not available. Please install it first.")
    
    analysis_dir = Path(analysis_dir)
    session_info = {
        'analysis_dir': analysis_dir,
        'condition_names': condition_names,
        'channel_names': channel_names,
        'viewers': {},
        'quantified_data': {}
    }
    
    logger.info("🚀 Creating comprehensive Napari analysis session...")
    
    # Load quantified data if available
    if quantified_data_dir:
        quantified_data_dir = Path(quantified_data_dir)
        for channel_name in channel_names:
            csv_file = quantified_data_dir / f"{channel_name}_quantified.csv"
            if csv_file.exists():
                df = pd.read_csv(csv_file)
                session_info['quantified_data'][channel_name] = df
                logger.info(f"📊 Loaded quantified data for {channel_name}: {len(df)} records")
    
    # Create main multi-condition viewer
    main_viewer = load_multi_condition_data_to_napari(
        analysis_dir, 
        condition_names, 
        max_positions_per_condition=1  # Start with just one position per condition
    )
    session_info['viewers']['main'] = main_viewer
    
    logger.info("✅ Napari analysis session created successfully!")
    logger.info("🎯 Available viewers:")
    logger.info(f"  - main: Multi-condition viewer with {len(main_viewer.layers)} layers")
    
    return session_info


if __name__ == "__main__":
    # Example usage
    print("🎨 Visualization module loaded")
    print("📊 Available plotting functions (pandas-based):")
    print("  - plot_intensity_timecourse()")
    print("  - plot_intensity_comparison()")  
    print("  - plot_dual_channel_timecourse()")
    print("  - create_summary_report()")
    if NAPARI_AVAILABLE:
        print("🔬 Napari functions:")
        print("  - create_napari_viewer()")
        print("  - add_zarr_to_napari()")
        print("  - load_condition_data_to_napari()")
        print("  - load_multi_condition_data_to_napari()")
        print("  - create_napari_analysis_session()")
    else:
        print("⚠️  Napari functions not available (install napari to enable)")
    print("✅ All functions now use pandas (polars removed)")
