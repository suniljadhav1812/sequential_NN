"""
Visualization module for displaying results and model performance.
"""

import matplotlib.pyplot as plt
import matplotlib.style as mplstyle
import seaborn as sns
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any
import logging

# Use a non-interactive backend for matplotlib in GUI applications
try:
    mplstyle.use('fast')
except:
    pass

logger = logging.getLogger(__name__)


class ModelVisualizer:
    """Class for creating visualizations of model performance and data."""
    
    def __init__(self):
        # Set up matplotlib and seaborn styling
        plt.style.use('default')
        sns.set_palette("husl")
        self.figure_size = (10, 6)
        
    def plot_training_metrics(self, metrics: Dict[str, Dict], save_path: str = None) -> plt.Figure:
        """
        Plot training metrics for multiple elements.
        
        Args:
            metrics: Dictionary with element names as keys and metrics as values
            save_path: Optional path to save the plot
            
        Returns:
            Matplotlib figure object
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Model Training Performance by Element', fontsize=16, fontweight='bold')
        
        elements = list(metrics.keys())
        
        # Extract metrics for plotting
        test_r2 = [metrics[elem]['test_r2'] for elem in elements]
        test_rmse = [metrics[elem]['test_rmse'] for elem in elements]
        test_mae = [metrics[elem]['test_mae'] for elem in elements]
        
        # CV scores if available
        cv_r2_means = []
        cv_r2_stds = []
        for elem in elements:
            if 'cv_scores' in metrics[elem]:
                cv_r2_means.append(metrics[elem]['cv_scores']['r2'].mean())
                cv_r2_stds.append(metrics[elem]['cv_scores']['r2'].std())
            else:
                cv_r2_means.append(np.nan)
                cv_r2_stds.append(np.nan)
        
        # Plot R² scores
        axes[0, 0].bar(elements, test_r2, alpha=0.7, color='skyblue', label='Test R²')
        if not all(np.isnan(cv_r2_means)):
            axes[0, 0].errorbar(elements, cv_r2_means, yerr=cv_r2_stds, 
                               fmt='o', color='red', label='CV R² (mean ± std)')
        axes[0, 0].set_title('R² Score by Element')
        axes[0, 0].set_ylabel('R² Score')
        axes[0, 0].tick_params(axis='x', rotation=45)
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot RMSE
        axes[0, 1].bar(elements, test_rmse, alpha=0.7, color='lightcoral')
        axes[0, 1].set_title('RMSE by Element')
        axes[0, 1].set_ylabel('RMSE')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot MAE
        axes[1, 0].bar(elements, test_mae, alpha=0.7, color='lightgreen')
        axes[1, 0].set_title('MAE by Element')
        axes[1, 0].set_ylabel('MAE')
        axes[1, 0].tick_params(axis='x', rotation=45)
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot Train vs Test R²
        train_r2 = [metrics[elem]['train_r2'] for elem in elements]
        x_pos = np.arange(len(elements))
        width = 0.35
        
        axes[1, 1].bar(x_pos - width/2, train_r2, width, label='Train R²', alpha=0.7, color='gold')
        axes[1, 1].bar(x_pos + width/2, test_r2, width, label='Test R²', alpha=0.7, color='skyblue')
        axes[1, 1].set_title('Train vs Test R² Comparison')
        axes[1, 1].set_ylabel('R² Score')
        axes[1, 1].set_xticks(x_pos)
        axes[1, 1].set_xticklabels(elements, rotation=45)
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Training metrics plot saved to {save_path}")
        
        return fig
    
    def plot_predictions_vs_actual(self, y_true: np.ndarray, y_pred: np.ndarray, 
                                   element_name: str = "Element", save_path: str = None) -> plt.Figure:
        """
        Plot predicted vs actual values.
        
        Args:
            y_true: Actual concentration values
            y_pred: Predicted concentration values
            element_name: Name of the element being predicted
            save_path: Optional path to save the plot
            
        Returns:
            Matplotlib figure object
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Scatter plot of predictions vs actual
        ax1.scatter(y_true, y_pred, alpha=0.6, s=50)
        
        # Perfect prediction line
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
        
        ax1.set_xlabel(f'Actual {element_name} Concentration')
        ax1.set_ylabel(f'Predicted {element_name} Concentration')
        ax1.set_title(f'Predicted vs Actual: {element_name}')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Calculate and display R²
        r2 = np.corrcoef(y_true, y_pred)[0, 1] ** 2
        ax1.text(0.05, 0.95, f'R² = {r2:.3f}', transform=ax1.transAxes, 
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # Residuals plot
        residuals = y_pred - y_true
        ax2.scatter(y_pred, residuals, alpha=0.6, s=50)
        ax2.axhline(y=0, color='r', linestyle='--')
        ax2.set_xlabel(f'Predicted {element_name} Concentration')
        ax2.set_ylabel('Residuals')
        ax2.set_title(f'Residuals Plot: {element_name}')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Predictions plot saved to {save_path}")
        
        return fig
    
    def plot_feature_importance(self, importance: np.ndarray, feature_names: List[str] = None,
                               element_name: str = "Element", top_n: int = 20, 
                               save_path: str = None) -> plt.Figure:
        """
        Plot feature importance.
        
        Args:
            importance: Feature importance values
            feature_names: Names of features (pixel numbers)
            element_name: Name of the element
            top_n: Number of top features to display
            save_path: Optional path to save the plot
            
        Returns:
            Matplotlib figure object
        """
        if feature_names is None:
            feature_names = [f'Pixel_{i}' for i in range(len(importance))]
        
        # Get top features
        top_indices = np.argsort(importance)[-top_n:]
        top_importance = importance[top_indices]
        top_names = [feature_names[i] for i in top_indices]
        
        # Create plot
        fig, ax = plt.subplots(figsize=(12, 8))
        
        bars = ax.barh(range(len(top_importance)), top_importance, alpha=0.7)
        ax.set_yticks(range(len(top_importance)))
        ax.set_yticklabels(top_names)
        ax.set_xlabel('Importance')
        ax.set_title(f'Top {top_n} Feature Importance: {element_name}')
        ax.grid(True, alpha=0.3)
        
        # Color bars by importance level
        for i, bar in enumerate(bars):
            bar.set_color(plt.cm.viridis(top_importance[i] / top_importance.max()))
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Feature importance plot saved to {save_path}")
        
        return fig
    
    def plot_data_overview(self, concentration_data: pd.DataFrame, 
                          intensity_data: pd.DataFrame, save_path: str = None) -> plt.Figure:
        """
        Plot overview of the loaded data.
        
        Args:
            concentration_data: Concentration DataFrame
            intensity_data: Intensity DataFrame
            save_path: Optional path to save the plot
            
        Returns:
            Matplotlib figure object
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Data Overview', fontsize=16, fontweight='bold')
        
        # Concentration data heatmap
        if concentration_data.shape[0] <= 50 and concentration_data.shape[1] <= 20:
            sns.heatmap(concentration_data.T, ax=axes[0, 0], cmap='viridis', 
                       cbar_kws={'label': 'Concentration'})
            axes[0, 0].set_title('Concentration Data Heatmap')
            axes[0, 0].set_xlabel('Samples')
            axes[0, 0].set_ylabel('Elements')
        else:
            # If too large, show correlation matrix instead
            corr_matrix = concentration_data.corr()
            sns.heatmap(corr_matrix, ax=axes[0, 0], cmap='coolwarm', center=0,
                       square=True, cbar_kws={'label': 'Correlation'})
            axes[0, 0].set_title('Element Correlation Matrix')
        
        # Concentration distribution
        conc_flat = concentration_data.values.flatten()
        conc_flat = conc_flat[~np.isnan(conc_flat)]
        axes[0, 1].hist(conc_flat, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0, 1].set_title('Concentration Value Distribution')
        axes[0, 1].set_xlabel('Concentration')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Intensity data overview
        if intensity_data.shape[0] <= 20:
            # Show first few samples if data is small enough
            for i, (sample_name, row) in enumerate(intensity_data.head(5).iterrows()):
                axes[1, 0].plot(row.values, alpha=0.7, label=f'Sample {i+1}')
            axes[1, 0].set_title('Intensity Profiles (First 5 Samples)')
            axes[1, 0].set_xlabel('Pixel Number')
            axes[1, 0].set_ylabel('Intensity')
            axes[1, 0].legend()
        else:
            # Show average intensity profile
            mean_intensity = intensity_data.mean(axis=0)
            std_intensity = intensity_data.std(axis=0)
            pixels = range(len(mean_intensity))
            
            axes[1, 0].plot(pixels, mean_intensity, 'b-', label='Mean Intensity')
            axes[1, 0].fill_between(pixels, 
                                   mean_intensity - std_intensity,
                                   mean_intensity + std_intensity,
                                   alpha=0.3, label='±1 std')
            axes[1, 0].set_title('Average Intensity Profile')
            axes[1, 0].set_xlabel('Pixel Number')
            axes[1, 0].set_ylabel('Intensity')
            axes[1, 0].legend()
        
        axes[1, 0].grid(True, alpha=0.3)
        
        # Intensity distribution
        intensity_flat = intensity_data.values.flatten()
        intensity_flat = intensity_flat[~np.isnan(intensity_flat)]
        axes[1, 1].hist(intensity_flat, bins=30, alpha=0.7, color='lightcoral', edgecolor='black')
        axes[1, 1].set_title('Intensity Value Distribution')
        axes[1, 1].set_xlabel('Intensity')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Data overview plot saved to {save_path}")
        
        return fig
    
    def plot_model_comparison(self, comparison_df: pd.DataFrame, save_path: str = None) -> plt.Figure:
        """
        Plot comparison of different model types.
        
        Args:
            comparison_df: DataFrame from compare_models function
            save_path: Optional path to save the plot
            
        Returns:
            Matplotlib figure object
        """
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle('Model Type Comparison', fontsize=16, fontweight='bold')
        
        model_types = comparison_df['model_type']
        
        # R² comparison
        bars1 = axes[0].bar(model_types, comparison_df['test_r2'], alpha=0.7, color='skyblue')
        if 'cv_r2_mean' in comparison_df.columns:
            axes[0].errorbar(model_types, comparison_df['cv_r2_mean'], 
                            yerr=comparison_df['cv_r2_std'], fmt='o', color='red')
        axes[0].set_title('R² Score Comparison')
        axes[0].set_ylabel('R² Score')
        axes[0].grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars1, comparison_df['test_r2']):
            axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{value:.3f}', ha='center', va='bottom')
        
        # RMSE comparison
        bars2 = axes[1].bar(model_types, comparison_df['test_rmse'], alpha=0.7, color='lightcoral')
        axes[1].set_title('RMSE Comparison')
        axes[1].set_ylabel('RMSE')
        axes[1].grid(True, alpha=0.3)
        
        for bar, value in zip(bars2, comparison_df['test_rmse']):
            axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{value:.3f}', ha='center', va='bottom')
        
        # MAE comparison
        bars3 = axes[2].bar(model_types, comparison_df['test_mae'], alpha=0.7, color='lightgreen')
        axes[2].set_title('MAE Comparison')
        axes[2].set_ylabel('MAE')
        axes[2].grid(True, alpha=0.3)
        
        for bar, value in zip(bars3, comparison_df['test_mae']):
            axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{value:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Model comparison plot saved to {save_path}")
        
        return fig
    
    def plot_concentration_predictions(self, predictions_df: pd.DataFrame, 
                                     actual_df: pd.DataFrame = None,
                                     sample_names: List[str] = None,
                                     save_path: str = None) -> plt.Figure:
        """
        Plot predicted concentrations for all elements.
        
        Args:
            predictions_df: DataFrame with predicted concentrations
            actual_df: DataFrame with actual concentrations (optional)
            sample_names: Names of samples
            save_path: Optional path to save the plot
            
        Returns:
            Matplotlib figure object
        """
        n_elements = len(predictions_df.columns)
        n_cols = min(3, n_elements)
        n_rows = (n_elements + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 4*n_rows))
        if n_elements == 1:
            axes = [axes]
        elif n_rows == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        
        fig.suptitle('Concentration Predictions by Element', fontsize=16, fontweight='bold')
        
        for i, element in enumerate(predictions_df.columns):
            if i >= len(axes):
                break
                
            ax = axes[i]
            
            # Plot predictions
            x_pos = range(len(predictions_df))
            pred_values = predictions_df[element].values
            
            bars = ax.bar(x_pos, pred_values, alpha=0.7, label='Predicted', color='skyblue')
            
            # Plot actual values if available
            if actual_df is not None and element in actual_df.columns:
                actual_values = actual_df[element].values
                ax.scatter(x_pos, actual_values, color='red', s=50, label='Actual', zorder=5)
            
            ax.set_title(f'{element} Concentrations')
            ax.set_ylabel('Concentration')
            
            if sample_names and len(sample_names) <= 10:
                ax.set_xticks(x_pos)
                ax.set_xticklabels(sample_names, rotation=45, ha='right')
            else:
                ax.set_xlabel('Sample Index')
            
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for i in range(n_elements, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Concentration predictions plot saved to {save_path}")
        
        return fig
    
    def plot_intensity_heatmap(self, intensity_data: pd.DataFrame, 
                              sample_subset: int = 20, pixel_subset: int = 100,
                              save_path: str = None) -> plt.Figure:
        """
        Plot intensity data as a heatmap.
        
        Args:
            intensity_data: Intensity DataFrame
            sample_subset: Number of samples to show (if data is large)
            pixel_subset: Number of pixels to show (if data is large)
            save_path: Optional path to save the plot
            
        Returns:
            Matplotlib figure object
        """
        # Subset data if it's too large
        if intensity_data.shape[0] > sample_subset:
            data_subset = intensity_data.iloc[:sample_subset]
        else:
            data_subset = intensity_data
        
        if data_subset.shape[1] > pixel_subset:
            # Sample pixels evenly across the range
            pixel_indices = np.linspace(0, data_subset.shape[1]-1, pixel_subset, dtype=int)
            data_subset = data_subset.iloc[:, pixel_indices]
        
        fig, ax = plt.subplots(figsize=(15, 8))
        
        sns.heatmap(data_subset, ax=ax, cmap='viridis', 
                   cbar_kws={'label': 'Intensity'})
        
        ax.set_title(f'Intensity Data Heatmap ({data_subset.shape[0]} samples, {data_subset.shape[1]} pixels)')
        ax.set_xlabel('Pixel Number')
        ax.set_ylabel('Sample')
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Intensity heatmap saved to {save_path}")
        
        return fig
    
    def create_summary_report(self, metrics: Dict[str, Dict], 
                             data_summary: Dict, save_path: str = None) -> str:
        """
        Create a text summary report of the analysis.
        
        Args:
            metrics: Training metrics for each element
            data_summary: Summary of loaded data
            save_path: Optional path to save the report
            
        Returns:
            Text report as string
        """
        report_lines = []
        report_lines.append("=" * 60)
        report_lines.append("INTENSITY PREDICTOR - ANALYSIS REPORT")
        report_lines.append("=" * 60)
        report_lines.append("")
        
        # Data summary
        report_lines.append("DATA SUMMARY:")
        report_lines.append("-" * 20)
        if 'concentration' in data_summary:
            conc_info = data_summary['concentration']
            report_lines.append(f"Concentration data: {conc_info['shape'][0]} samples × {conc_info['shape'][1]} elements")
            report_lines.append(f"Elements: {', '.join(conc_info['elements'])}")
        
        if 'intensity' in data_summary:
            int_info = data_summary['intensity']
            report_lines.append(f"Intensity data: {int_info['shape'][0]} samples × {int_info['pixel_count']} pixels")
        
        if 'aligned' in data_summary:
            aligned_info = data_summary['aligned']
            report_lines.append(f"Common samples for training: {aligned_info['common_samples']}")
        
        report_lines.append("")
        
        # Model performance
        report_lines.append("MODEL PERFORMANCE:")
        report_lines.append("-" * 20)
        
        for element, element_metrics in metrics.items():
            report_lines.append(f"\\n{element.upper()}:")
            report_lines.append(f"  Test R²:    {element_metrics['test_r2']:.4f}")
            report_lines.append(f"  Test RMSE:  {element_metrics['test_rmse']:.4f}")
            report_lines.append(f"  Test MAE:   {element_metrics['test_mae']:.4f}")
            
            if 'cv_scores' in element_metrics:
                cv_r2 = element_metrics['cv_scores']['r2']
                report_lines.append(f"  CV R²:      {cv_r2.mean():.4f} ± {cv_r2.std():.4f}")
        
        report_lines.append("")
        report_lines.append("=" * 60)
        
        report_text = "\\n".join(report_lines)
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report_text)
            logger.info(f"Summary report saved to {save_path}")
        
        return report_text
