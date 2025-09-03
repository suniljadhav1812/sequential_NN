# Intensity Predictor - Element Concentration Analysis

A desktop application for training machine learning models to predict element concentrations from intensity data.

## Overview

This application reads two Excel files:
1. **Concentration Data**: Contains element concentrations with element names in the first row and sample names in the first column
2. **Intensity Data**: Contains pixel intensity values with pixel numbers in the first row and sample names in the first column

The app trains machine learning models to predict concentration values from intensity measurements.

## Features

- **Data Loading**: Load and preview Excel data files
- **Multiple ML Models**: Support for Linear Regression, Random Forest, and Neural Networks
- **Training Modes**: Single element, all elements, or model comparison
- **Visualization**: Interactive plots for data overview, training metrics, and feature importance
- **Predictions**: Make predictions on new intensity data
- **Export/Import**: Save trained models and export results

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Quick Installation
1. Navigate to the application directory:
   ```bash
   cd /Users/suniljadhav/intensity_predictor_app
   ```

2. Run the installation script:
   ```bash
   python install.py
   ```

### Manual Installation
Alternatively, install dependencies manually:
```bash
pip install -r requirements.txt
```

## Usage

### 1. Start the Application
```bash
python main_app.py
```

### 2. Load Data
1. Go to the **Data Loading** tab
2. Select your concentration Excel file (elements in columns, samples in rows)
3. Select your intensity Excel file (pixels in columns, samples in rows)
4. Click **Load Data** to import and align the data
5. Click **Show Data Overview** to visualize your data

### 3. Train Model
1. Go to the **Model Training** tab
2. Choose your model type:
   - **Random Forest**: Good for non-linear relationships, provides feature importance
   - **Neural Network**: Can capture complex patterns but may require more data
   - **Linear**: Simple and fast, good baseline
3. Select training mode:
   - **Single Element**: Train for one specific element
   - **All Elements**: Train separate models for all elements
   - **Compare Models**: Compare different model types
4. Adjust advanced options if needed
5. Click **Train Model**

### 4. Make Predictions
1. Go to the **Predictions** tab
2. Select a new intensity data file for prediction
3. Click **Make Predictions**
4. View results in the table
5. Click **Export Results** to save predictions as Excel

### 5. Analyze Results
1. Go to the **Results** tab
2. Click **Show Training Metrics** to view performance plots
3. Click **Show Feature Importance** to see which pixels are most important
4. Click **Generate Report** to create a comprehensive analysis report

## Data Format Requirements

### Concentration Data Excel File
```
        | Element_1 | Element_2 | Element_3 | ...
Sample_1|    10.5   |    2.3    |    15.7   | ...
Sample_2|    8.2    |    3.1    |    12.4   | ...
Sample_3|    12.1   |    1.9    |    18.2   | ...
...     |    ...    |    ...    |    ...    | ...
```

### Intensity Data Excel File
```
        | Pixel_1 | Pixel_2 | Pixel_3 | ...
Sample_1|  1205.3 |  1156.7 |  1089.2 | ...
Sample_2|  1134.8 |  1298.1 |  1167.5 | ...
Sample_3|  1289.4 |  1076.3 |  1245.8 | ...
...     |   ...   |   ...   |   ...   | ...
```

**Important**: Sample names must match between the two files for proper data alignment.

## Generate Sample Data

To test the application with sample data:
```bash
python generate_sample_data.py
```

This creates sample Excel files in the `sample_data/` directory:
- `concentration_data.xlsx` - Sample concentration data
- `intensity_data.xlsx` - Sample intensity data  
- `test_intensity_data.xlsx` - Additional data for prediction testing

## Model Performance

The application provides several metrics to evaluate model performance:
- **R² Score**: Coefficient of determination (higher is better, 1.0 is perfect)
- **RMSE**: Root Mean Square Error (lower is better)
- **MAE**: Mean Absolute Error (lower is better)
- **Cross-Validation**: K-fold validation scores for robust evaluation

## Tips for Best Results

1. **Data Quality**: Ensure your data is clean with minimal missing values
2. **Sample Alignment**: Make sure sample names match exactly between files
3. **Data Size**: More samples generally lead to better model performance
4. **Model Selection**: 
   - Start with Random Forest for most cases
   - Use Neural Networks if you have large datasets (>1000 samples)
   - Try Linear Regression for quick baselines
5. **Feature Selection**: Use feature importance plots to identify key pixels

## Troubleshooting

### Common Issues

1. **"No common samples found"**: Check that sample names match between Excel files
2. **Model won't train**: Ensure data is loaded and aligned properly
3. **Poor performance**: Try different model types or increase training data
4. **GUI freezing**: Large datasets may take time to process - check the progress bar

### Log Files
The application logs important events and errors. Check the training output panel for detailed information.

## File Structure

```
intensity_predictor_app/
├── main_app.py              # Main GUI application
├── data_loader.py           # Excel data loading functions
├── ml_model.py              # Machine learning models
├── visualizer.py            # Plotting and visualization
├── install.py               # Installation script
├── generate_sample_data.py  # Sample data generator
├── requirements.txt         # Python dependencies
├── README.md               # This file
└── sample_data/            # Generated sample data (after running generator)
    ├── concentration_data.xlsx
    ├── intensity_data.xlsx
    └── test_intensity_data.xlsx
```

## Technical Details

The application uses:
- **pandas & openpyxl**: Excel file reading and data manipulation
- **scikit-learn**: Machine learning algorithms and evaluation
- **matplotlib & seaborn**: Data visualization
- **tkinter**: GUI framework (built into Python)
- **numpy**: Numerical computations
- **joblib**: Model serialization

## License

This project is provided as-is for educational and research purposes.
