#!/usr/bin/env python3
"""
Demo script to test the Intensity Predictor functionality with sample data.
"""

import os
import sys

# Add current directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from data_loader import DataLoader
from ml_model import IntensityPredictor, MultiElementPredictor, compare_models
from visualizer import ModelVisualizer
import pandas as pd
import numpy as np

def run_demo():
    """Run a complete demo of the intensity predictor functionality."""
    print("Intensity Predictor - Demo")
    print("=" * 50)
    
    # Check if sample data exists
    sample_dir = os.path.join(current_dir, "sample_data")
    conc_file = os.path.join(sample_dir, "concentration_data.xlsx")
    intensity_file = os.path.join(sample_dir, "intensity_data.xlsx")
    test_file = os.path.join(sample_dir, "test_intensity_data.xlsx")
    
    if not all(os.path.exists(f) for f in [conc_file, intensity_file, test_file]):
        print("Sample data not found. Generating...")
        from generate_sample_data import main as generate_data
        generate_data()
    
    # Initialize components
    data_loader = DataLoader()
    visualizer = ModelVisualizer()
    
    print("\\n1. Loading and aligning data...")
    # Load data
    conc_data = data_loader.load_concentration_data(conc_file)
    intensity_data = data_loader.load_intensity_data(intensity_file)
    aligned_conc, aligned_intensity = data_loader.align_data()
    
    # Show data summary
    summary = data_loader.get_data_summary()
    print(f"   Concentration data: {summary['concentration']['shape']}")
    print(f"   Intensity data: {summary['intensity']['shape']}")
    print(f"   Common samples: {summary['aligned']['common_samples']}")
    
    print("\\n2. Training single-element model (Fe)...")
    # Train model for Iron (Fe)
    X, y = data_loader.get_training_data('Fe')
    
    model = IntensityPredictor(model_type='random_forest')
    metrics = model.train(X, y, perform_cv=True)
    
    print(f"   Fe model - Test R²: {metrics['test_r2']:.3f}")
    print(f"   Fe model - Test RMSE: {metrics['test_rmse']:.3f}")
    
    print("\\n3. Training multi-element model...")
    # Train models for all elements
    multi_model = MultiElementPredictor(model_type='random_forest')
    all_metrics = multi_model.train(X, aligned_conc, perform_cv=True)
    
    print("   Multi-element results:")
    for element, element_metrics in all_metrics.items():
        print(f"     {element}: R² = {element_metrics['test_r2']:.3f}")
    
    print("\\n4. Comparing model types for Cu...")
    # Compare different models for Copper
    X_cu, y_cu = data_loader.get_training_data('Cu')
    comparison_df = compare_models(X_cu, y_cu, ['linear', 'random_forest'])
    
    print("   Model comparison results:")
    for _, row in comparison_df.iterrows():
        print(f"     {row['model_type']}: R² = {row['test_r2']:.3f}, RMSE = {row['test_rmse']:.3f}")
    
    print("\\n5. Making predictions on test data...")
    # Load test data and make predictions
    test_intensity_df = pd.read_excel(test_file, index_col=0)
    test_intensity_df = test_intensity_df.loc[:, ~test_intensity_df.columns.str.contains('^Unnamed')]
    
    X_test = test_intensity_df.values
    predictions_df = multi_model.predict(X_test)
    predictions_df.index = test_intensity_df.index
    
    print("   Sample predictions:")
    print(predictions_df.head())
    
    print("\\n6. Generating visualizations...")
    # Save some plots
    plots_dir = os.path.join(sample_dir, "demo_plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    # Data overview plot
    fig1 = visualizer.plot_data_overview(aligned_conc, aligned_intensity)
    fig1.savefig(os.path.join(plots_dir, "data_overview.png"), dpi=300, bbox_inches='tight')
    print(f"   Data overview saved to: {plots_dir}/data_overview.png")
    
    # Training metrics plot
    fig2 = visualizer.plot_training_metrics(all_metrics)
    fig2.savefig(os.path.join(plots_dir, "training_metrics.png"), dpi=300, bbox_inches='tight')
    print(f"   Training metrics saved to: {plots_dir}/training_metrics.png")
    
    # Model comparison plot
    fig3 = visualizer.plot_model_comparison(comparison_df)
    fig3.savefig(os.path.join(plots_dir, "model_comparison.png"), dpi=300, bbox_inches='tight')
    print(f"   Model comparison saved to: {plots_dir}/model_comparison.png")
    
    # Feature importance (if available)
    importance = model.get_feature_importance()
    if importance is not None:
        fig4 = visualizer.plot_feature_importance(importance, element_name='Fe')
        fig4.savefig(os.path.join(plots_dir, "feature_importance_fe.png"), dpi=300, bbox_inches='tight')
        print(f"   Feature importance saved to: {plots_dir}/feature_importance_fe.png")
    
    print("\\n7. Generating analysis report...")
    report_text = visualizer.create_summary_report(all_metrics, summary)
    report_file = os.path.join(sample_dir, "demo_analysis_report.txt")
    
    with open(report_file, 'w') as f:
        f.write(report_text)
    print(f"   Analysis report saved to: {report_file}")
    
    print("\\n8. Saving models...")
    # Save models
    models_dir = os.path.join(sample_dir, "demo_models")
    os.makedirs(models_dir, exist_ok=True)
    
    # Save single model
    model.save_model(os.path.join(models_dir, "fe_model.joblib"))
    print(f"   Fe model saved to: {models_dir}/fe_model.joblib")
    
    # Save multi-element model
    multi_model.save_models(os.path.join(models_dir, "multi_element_model"))
    print(f"   Multi-element models saved to: {models_dir}/multi_element_model_*.joblib")
    
    print("\\n" + "=" * 50)
    print("DEMO COMPLETED SUCCESSFULLY!")
    print("=" * 50)
    print(f"\\nGenerated files in: {sample_dir}")
    print("- Sample Excel data files")
    print("- Demo plots (PNG images)")
    print("- Analysis report (TXT)")
    print("- Trained models (JOBLIB)")
    print("\\nYou can now run the GUI application:")
    print("  python3 run_app.py")
    print("\\nOr use the generated sample data with your own workflow.")

if __name__ == "__main__":
    try:
        run_demo()
    except Exception as e:
        print(f"Demo failed: {e}")
        import traceback
        traceback.print_exc()
