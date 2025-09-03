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
mplstyle.use('fast')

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
        axes[0, 0].bar(elements, test_r2, alpha=0.7, color='skyblue', label='Test R²')\n        if not all(np.isnan(cv_r2_means)):\n            axes[0, 0].errorbar(elements, cv_r2_means, yerr=cv_r2_stds, \n                               fmt='o', color='red', label='CV R² (mean ± std)')\n        axes[0, 0].set_title('R² Score by Element')\n        axes[0, 0].set_ylabel('R² Score')\n        axes[0, 0].tick_params(axis='x', rotation=45)\n        axes[0, 0].legend()\n        axes[0, 0].grid(True, alpha=0.3)\n        \n        # Plot RMSE\n        axes[0, 1].bar(elements, test_rmse, alpha=0.7, color='lightcoral')\n        axes[0, 1].set_title('RMSE by Element')\n        axes[0, 1].set_ylabel('RMSE')\n        axes[0, 1].tick_params(axis='x', rotation=45)\n        axes[0, 1].grid(True, alpha=0.3)\n        \n        # Plot MAE\n        axes[1, 0].bar(elements, test_mae, alpha=0.7, color='lightgreen')\n        axes[1, 0].set_title('MAE by Element')\n        axes[1, 0].set_ylabel('MAE')\n        axes[1, 0].tick_params(axis='x', rotation=45)\n        axes[1, 0].grid(True, alpha=0.3)\n        \n        # Plot Train vs Test R²\n        train_r2 = [metrics[elem]['train_r2'] for elem in elements]\n        x_pos = np.arange(len(elements))\n        width = 0.35
        
        axes[1, 1].bar(x_pos - width/2, train_r2, width, label='Train R²', alpha=0.7, color='gold')
        axes[1, 1].bar(x_pos + width/2, test_r2, width, label='Test R²', alpha=0.7, color='skyblue')
        axes[1, 1].set_title('Train vs Test R² Comparison')\n        axes[1, 1].set_ylabel('R² Score')\n        axes[1, 1].set_xticks(x_pos)\n        axes[1, 1].set_xticklabels(elements, rotation=45)\n        axes[1, 1].legend()\n        axes[1, 1].grid(True, alpha=0.3)\n        \n        plt.tight_layout()\n        
        if save_path:\n            fig.savefig(save_path, dpi=300, bbox_inches='tight')\n            logger.info(f"Training metrics plot saved to {save_path}")\n        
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
        ax1.set_title(f'Predicted vs Actual: {element_name}')\n        ax1.legend()\n        ax1.grid(True, alpha=0.3)\n        \n        # Calculate and display R²\n        r2 = np.corrcoef(y_true, y_pred)[0, 1] ** 2\n        ax1.text(0.05, 0.95, f'R² = {r2:.3f}', transform=ax1.transAxes, \n                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))\n        \n        # Residuals plot\n        residuals = y_pred - y_true\n        ax2.scatter(y_pred, residuals, alpha=0.6, s=50)\n        ax2.axhline(y=0, color='r', linestyle='--')\n        ax2.set_xlabel(f'Predicted {element_name} Concentration')\n        ax2.set_ylabel('Residuals')\n        ax2.set_title(f'Residuals Plot: {element_name}')\n        ax2.grid(True, alpha=0.3)\n        \n        plt.tight_layout()\n        \n        if save_path:\n            fig.savefig(save_path, dpi=300, bbox_inches='tight')\n            logger.info(f"Predictions plot saved to {save_path}")\n        \n        return fig
    
    def plot_feature_importance(self, importance: np.ndarray, feature_names: List[str] = None,
                               element_name: str = "Element", top_n: int = 20, 
                               save_path: str = None) -> plt.Figure:\n        \"\"\"
        Plot feature importance.\n        \n        Args:\n            importance: Feature importance values\n            feature_names: Names of features (pixel numbers)\n            element_name: Name of the element\n            top_n: Number of top features to display\n            save_path: Optional path to save the plot\n            \n        Returns:\n            Matplotlib figure object\n        \"\"\"\n        if feature_names is None:\n            feature_names = [f'Pixel_{i}' for i in range(len(importance))]\n        \n        # Get top features\n        top_indices = np.argsort(importance)[-top_n:]\n        top_importance = importance[top_indices]\n        top_names = [feature_names[i] for i in top_indices]\n        \n        # Create plot\n        fig, ax = plt.subplots(figsize=(12, 8))\n        \n        bars = ax.barh(range(len(top_importance)), top_importance, alpha=0.7)\n        ax.set_yticks(range(len(top_importance)))\n        ax.set_yticklabels(top_names)\n        ax.set_xlabel('Importance')\n        ax.set_title(f'Top {top_n} Feature Importance: {element_name}')\n        ax.grid(True, alpha=0.3)\n        \n        # Color bars by importance level\n        for i, bar in enumerate(bars):\n            bar.set_color(plt.cm.viridis(top_importance[i] / top_importance.max()))\n        \n        plt.tight_layout()\n        \n        if save_path:\n            fig.savefig(save_path, dpi=300, bbox_inches='tight')\n            logger.info(f"Feature importance plot saved to {save_path}")\n        \n        return fig
    
    def plot_data_overview(self, concentration_data: pd.DataFrame, 
                          intensity_data: pd.DataFrame, save_path: str = None) -> plt.Figure:\n        \"\"\"
        Plot overview of the loaded data.\n        \n        Args:\n            concentration_data: Concentration DataFrame\n            intensity_data: Intensity DataFrame\n            save_path: Optional path to save the plot\n            \n        Returns:\n            Matplotlib figure object\n        \"\"\"\n        fig, axes = plt.subplots(2, 2, figsize=(15, 10))\n        fig.suptitle('Data Overview', fontsize=16, fontweight='bold')\n        \n        # Concentration data heatmap\n        if concentration_data.shape[0] <= 50 and concentration_data.shape[1] <= 20:\n            sns.heatmap(concentration_data.T, ax=axes[0, 0], cmap='viridis', \n                       cbar_kws={'label': 'Concentration'})\n            axes[0, 0].set_title('Concentration Data Heatmap')\n            axes[0, 0].set_xlabel('Samples')\n            axes[0, 0].set_ylabel('Elements')\n        else:\n            # If too large, show correlation matrix instead\n            corr_matrix = concentration_data.corr()\n            sns.heatmap(corr_matrix, ax=axes[0, 0], cmap='coolwarm', center=0,\n                       square=True, cbar_kws={'label': 'Correlation'})\n            axes[0, 0].set_title('Element Correlation Matrix')\n        \n        # Concentration distribution\n        conc_flat = concentration_data.values.flatten()\n        conc_flat = conc_flat[~np.isnan(conc_flat)]\n        axes[0, 1].hist(conc_flat, bins=30, alpha=0.7, color='skyblue', edgecolor='black')\n        axes[0, 1].set_title('Concentration Value Distribution')\n        axes[0, 1].set_xlabel('Concentration')\n        axes[0, 1].set_ylabel('Frequency')\n        axes[0, 1].grid(True, alpha=0.3)\n        \n        # Intensity data overview\n        if intensity_data.shape[0] <= 20:\n            # Show first few samples if data is small enough\n            for i, (sample_name, row) in enumerate(intensity_data.head(5).iterrows()):\n                axes[1, 0].plot(row.values, alpha=0.7, label=f'Sample {i+1}')\n            axes[1, 0].set_title('Intensity Profiles (First 5 Samples)')\n            axes[1, 0].set_xlabel('Pixel Number')\n            axes[1, 0].set_ylabel('Intensity')\n            axes[1, 0].legend()\n        else:\n            # Show average intensity profile\n            mean_intensity = intensity_data.mean(axis=0)\n            std_intensity = intensity_data.std(axis=0)\n            pixels = range(len(mean_intensity))\n            \n            axes[1, 0].plot(pixels, mean_intensity, 'b-', label='Mean Intensity')\n            axes[1, 0].fill_between(pixels, \n                                   mean_intensity - std_intensity,\n                                   mean_intensity + std_intensity,\n                                   alpha=0.3, label='±1 std')\n            axes[1, 0].set_title('Average Intensity Profile')\n            axes[1, 0].set_xlabel('Pixel Number')\n            axes[1, 0].set_ylabel('Intensity')\n            axes[1, 0].legend()\n        \n        axes[1, 0].grid(True, alpha=0.3)\n        \n        # Intensity distribution\n        intensity_flat = intensity_data.values.flatten()\n        intensity_flat = intensity_flat[~np.isnan(intensity_flat)]\n        axes[1, 1].hist(intensity_flat, bins=30, alpha=0.7, color='lightcoral', edgecolor='black')\n        axes[1, 1].set_title('Intensity Value Distribution')\n        axes[1, 1].set_xlabel('Intensity')\n        axes[1, 1].set_ylabel('Frequency')\n        axes[1, 1].grid(True, alpha=0.3)\n        \n        plt.tight_layout()\n        \n        if save_path:\n            fig.savefig(save_path, dpi=300, bbox_inches='tight')\n            logger.info(f"Data overview plot saved to {save_path}")\n        \n        return fig
    
    def plot_model_comparison(self, comparison_df: pd.DataFrame, save_path: str = None) -> plt.Figure:\n        \"\"\"
        Plot comparison of different model types.\n        \n        Args:\n            comparison_df: DataFrame from compare_models function\n            save_path: Optional path to save the plot\n            \n        Returns:\n            Matplotlib figure object\n        \"\"\"\n        fig, axes = plt.subplots(1, 3, figsize=(18, 6))\n        fig.suptitle('Model Type Comparison', fontsize=16, fontweight='bold')\n        \n        model_types = comparison_df['model_type']\n        \n        # R² comparison\n        bars1 = axes[0].bar(model_types, comparison_df['test_r2'], alpha=0.7, color='skyblue')\n        if 'cv_r2_mean' in comparison_df.columns:\n            axes[0].errorbar(model_types, comparison_df['cv_r2_mean'], \n                            yerr=comparison_df['cv_r2_std'], fmt='o', color='red')\n        axes[0].set_title('R² Score Comparison')\n        axes[0].set_ylabel('R² Score')\n        axes[0].grid(True, alpha=0.3)\n        \n        # Add value labels on bars\n        for bar, value in zip(bars1, comparison_df['test_r2']):\n            axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,\n                        f'{value:.3f}', ha='center', va='bottom')\n        \n        # RMSE comparison\n        bars2 = axes[1].bar(model_types, comparison_df['test_rmse'], alpha=0.7, color='lightcoral')\n        axes[1].set_title('RMSE Comparison')\n        axes[1].set_ylabel('RMSE')\n        axes[1].grid(True, alpha=0.3)\n        \n        for bar, value in zip(bars2, comparison_df['test_rmse']):\n            axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,\n                        f'{value:.3f}', ha='center', va='bottom')\n        \n        # MAE comparison\n        bars3 = axes[2].bar(model_types, comparison_df['test_mae'], alpha=0.7, color='lightgreen')\n        axes[2].set_title('MAE Comparison')\n        axes[2].set_ylabel('MAE')\n        axes[2].grid(True, alpha=0.3)\n        \n        for bar, value in zip(bars3, comparison_df['test_mae']):\n            axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,\n                        f'{value:.3f}', ha='center', va='bottom')\n        \n        plt.tight_layout()\n        \n        if save_path:\n            fig.savefig(save_path, dpi=300, bbox_inches='tight')\n            logger.info(f"Model comparison plot saved to {save_path}")\n        \n        return fig
    
    def plot_concentration_predictions(self, predictions_df: pd.DataFrame, 
                                     actual_df: pd.DataFrame = None,
                                     sample_names: List[str] = None,
                                     save_path: str = None) -> plt.Figure:\n        \"\"\"
        Plot predicted concentrations for all elements.\n        \n        Args:\n            predictions_df: DataFrame with predicted concentrations\n            actual_df: DataFrame with actual concentrations (optional)\n            sample_names: Names of samples\n            save_path: Optional path to save the plot\n            \n        Returns:\n            Matplotlib figure object\n        \"\"\"\n        n_elements = len(predictions_df.columns)\n        n_cols = min(3, n_elements)\n        n_rows = (n_elements + n_cols - 1) // n_cols\n        \n        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 4*n_rows))\n        if n_elements == 1:\n            axes = [axes]\n        elif n_rows == 1:\n            axes = [axes]\n        else:\n            axes = axes.flatten()\n        \n        fig.suptitle('Concentration Predictions by Element', fontsize=16, fontweight='bold')\n        \n        for i, element in enumerate(predictions_df.columns):\n            if i >= len(axes):\n                break\n                \n            ax = axes[i]\n            \n            # Plot predictions\n            x_pos = range(len(predictions_df))\n            pred_values = predictions_df[element].values\n            \n            bars = ax.bar(x_pos, pred_values, alpha=0.7, label='Predicted', color='skyblue')\n            \n            # Plot actual values if available\n            if actual_df is not None and element in actual_df.columns:\n                actual_values = actual_df[element].values\n                ax.scatter(x_pos, actual_values, color='red', s=50, label='Actual', zorder=5)\n            \n            ax.set_title(f'{element} Concentrations')\n            ax.set_ylabel('Concentration')\n            \n            if sample_names and len(sample_names) <= 10:\n                ax.set_xticks(x_pos)\n                ax.set_xticklabels(sample_names, rotation=45, ha='right')\n            else:\n                ax.set_xlabel('Sample Index')\n            \n            ax.legend()\n            ax.grid(True, alpha=0.3)\n        \n        # Hide unused subplots\n        for i in range(n_elements, len(axes)):\n            axes[i].set_visible(False)\n        \n        plt.tight_layout()\n        \n        if save_path:\n            fig.savefig(save_path, dpi=300, bbox_inches='tight')\n            logger.info(f"Concentration predictions plot saved to {save_path}")\n        \n        return fig
    
    def plot_intensity_heatmap(self, intensity_data: pd.DataFrame, 
                              sample_subset: int = 20, pixel_subset: int = 100,\n                              save_path: str = None) -> plt.Figure:\n        \"\"\"
        Plot intensity data as a heatmap.\n        \n        Args:\n            intensity_data: Intensity DataFrame\n            sample_subset: Number of samples to show (if data is large)\n            pixel_subset: Number of pixels to show (if data is large)\n            save_path: Optional path to save the plot\n            \n        Returns:\n            Matplotlib figure object\n        \"\"\"\n        # Subset data if it's too large\n        if intensity_data.shape[0] > sample_subset:\n            data_subset = intensity_data.iloc[:sample_subset]\n        else:\n            data_subset = intensity_data\n        \n        if data_subset.shape[1] > pixel_subset:\n            # Sample pixels evenly across the range\n            pixel_indices = np.linspace(0, data_subset.shape[1]-1, pixel_subset, dtype=int)\n            data_subset = data_subset.iloc[:, pixel_indices]\n        \n        fig, ax = plt.subplots(figsize=(15, 8))\n        \n        sns.heatmap(data_subset, ax=ax, cmap='viridis', \n                   cbar_kws={'label': 'Intensity'})\n        \n        ax.set_title(f'Intensity Data Heatmap ({data_subset.shape[0]} samples, {data_subset.shape[1]} pixels)')\n        ax.set_xlabel('Pixel Number')\n        ax.set_ylabel('Sample')\n        \n        plt.tight_layout()\n        \n        if save_path:\n            fig.savefig(save_path, dpi=300, bbox_inches='tight')\n            logger.info(f"Intensity heatmap saved to {save_path}")\n        \n        return fig
    
    def create_summary_report(self, metrics: Dict[str, Dict], 
                             data_summary: Dict, save_path: str = None) -> str:\n        \"\"\"
        Create a text summary report of the analysis.\n        \n        Args:\n            metrics: Training metrics for each element\n            data_summary: Summary of loaded data\n            save_path: Optional path to save the report\n            \n        Returns:\n            Text report as string\n        \"\"\"\n        report_lines = []\n        report_lines.append(\"=\" * 60)\n        report_lines.append(\"INTENSITY PREDICTOR - ANALYSIS REPORT\")\n        report_lines.append(\"=\" * 60)\n        report_lines.append(\"\")\n        \n        # Data summary\n        report_lines.append(\"DATA SUMMARY:\")\n        report_lines.append(\"-\" * 20)\n        if 'concentration' in data_summary:\n            conc_info = data_summary['concentration']\n            report_lines.append(f\"Concentration data: {conc_info['shape'][0]} samples × {conc_info['shape'][1]} elements\")\n            report_lines.append(f\"Elements: {', '.join(conc_info['elements'])}\")\n        \n        if 'intensity' in data_summary:\n            int_info = data_summary['intensity']\n            report_lines.append(f\"Intensity data: {int_info['shape'][0]} samples × {int_info['pixel_count']} pixels\")\n        \n        if 'aligned' in data_summary:\n            aligned_info = data_summary['aligned']\n            report_lines.append(f\"Common samples for training: {aligned_info['common_samples']}\")\n        \n        report_lines.append(\"\")\n        \n        # Model performance\n        report_lines.append(\"MODEL PERFORMANCE:\")\n        report_lines.append(\"-\" * 20)\n        \n        for element, element_metrics in metrics.items():\n            report_lines.append(f\"\\n{element.upper()}:\")\n            report_lines.append(f\"  Test R²:    {element_metrics['test_r2']:.4f}\")\n            report_lines.append(f\"  Test RMSE:  {element_metrics['test_rmse']:.4f}\")\n            report_lines.append(f\"  Test MAE:   {element_metrics['test_mae']:.4f}\")\n            \n            if 'cv_scores' in element_metrics:\n                cv_r2 = element_metrics['cv_scores']['r2']\n                report_lines.append(f\"  CV R²:      {cv_r2.mean():.4f} ± {cv_r2.std():.4f}\")\n        \n        report_lines.append(\"\")\n        report_lines.append(\"=\" * 60)\n        \n        report_text = \"\\n\".join(report_lines)\n        \n        if save_path:\n            with open(save_path, 'w') as f:\n                f.write(report_text)\n            logger.info(f\"Summary report saved to {save_path}\")\n        \n        return report_text
