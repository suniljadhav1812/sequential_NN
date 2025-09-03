# Quick Start Guide

## Installation & First Run

1. **Install dependencies:**
   ```bash
   cd /Users/suniljadhav/intensity_predictor_app
   python install.py
   ```

2. **Generate sample data (for testing):**
   ```bash
   python generate_sample_data.py
   ```

3. **Launch the application:**
   ```bash
   python run_app.py
   ```

## Step-by-Step First Use

### 1. Load Your Data
- Click **Data Loading** tab
- Browse and select your concentration Excel file
- Browse and select your intensity Excel file  
- Click **Load Data**
- Review the data summary and click **Show Data Overview**

### 2. Train a Model
- Click **Model Training** tab
- Choose model type (Random Forest recommended for beginners)
- Select an element to predict
- Choose "single_element" training mode
- Click **Train Model**
- Wait for training to complete (progress bar will show status)

### 3. View Results
- Click **Results** tab
- Click **Show Training Metrics** to see performance graphs
- Click **Generate Report** for detailed analysis

### 4. Make Predictions
- Click **Predictions** tab
- Select new intensity data file
- Click **Make Predictions**
- View predicted concentrations in the table
- Click **Export Results** to save as Excel

## Using Sample Data

If you generated sample data, the files are located in:
- `sample_data/concentration_data.xlsx` - Training concentration data
- `sample_data/intensity_data.xlsx` - Training intensity data
- `sample_data/test_intensity_data.xlsx` - Test data for predictions

Use the first two files to train your model, then use the test file to make predictions.

## Tips for Success

1. **Start Simple**: Begin with Random Forest and single element training
2. **Check Data Quality**: Use the data overview to ensure your data looks reasonable
3. **Monitor Performance**: Aim for R² scores > 0.7 for good predictions
4. **Save Your Models**: Always save successful models for future use
5. **Compare Models**: Use "compare_models" mode to find the best approach

## Troubleshooting

- **Import Errors**: Run `python install.py` again
- **No Common Samples**: Ensure sample names match exactly between files
- **Poor Performance**: Try different model types or check data quality
- **GUI Issues**: Restart the application if it becomes unresponsive
