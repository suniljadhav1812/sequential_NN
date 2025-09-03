#!/usr/bin/env python3
"""
Generate sample data for testing the Intensity Predictor application.
"""

import os
import pandas as pd
import numpy as np
from typing import Tuple

def create_sample_dir() -> str:
    """Create sample data directory."""
    sample_dir = os.path.join(os.path.dirname(__file__), "sample_data")
    os.makedirs(sample_dir, exist_ok=True)
    return sample_dir

def generate_concentration_data(n_samples: int = 50, elements: list = None) -> pd.DataFrame:
    """
    Generate sample concentration data.
    
    Args:
        n_samples: Number of samples to generate
        elements: List of element names
        
    Returns:
        DataFrame with concentration data
    """
    if elements is None:
        elements = ['Fe', 'Cu', 'Zn', 'Pb', 'Ni', 'Cr', 'Mn', 'Ti']
    
    # Generate sample names
    sample_names = [f'Sample_{i:03d}' for i in range(1, n_samples + 1)]
    
    # Generate realistic concentration data
    # Different elements have different concentration ranges
    element_ranges = {
        'Fe': (100, 50000),    # Iron: high concentrations
        'Cu': (10, 1000),      # Copper: medium concentrations  
        'Zn': (50, 500),       # Zinc: medium concentrations
        'Pb': (1, 100),        # Lead: low-medium concentrations
        'Ni': (5, 200),        # Nickel: low-medium concentrations
        'Cr': (10, 300),       # Chromium: low-medium concentrations
        'Mn': (50, 2000),      # Manganese: medium concentrations
        'Ti': (100, 5000)      # Titanium: medium-high concentrations
    }
    
    concentration_data = {}
    
    for element in elements:
        if element in element_ranges:
            min_conc, max_conc = element_ranges[element]
        else:
            min_conc, max_conc = (1, 100)  # Default range
        
        # Generate log-normal distribution for realistic concentration data
        mean_log = np.log((min_conc + max_conc) / 2)
        std_log = 0.5
        concentrations = np.exp(np.random.normal(mean_log, std_log, n_samples))
        
        # Clip to reasonable range
        concentrations = np.clip(concentrations, min_conc, max_conc)
        
        concentration_data[element] = concentrations
    
    df = pd.DataFrame(concentration_data, index=sample_names)
    return df

def generate_intensity_data(concentration_data: pd.DataFrame, n_pixels: int = 200,
                           noise_level: float = 0.1) -> pd.DataFrame:
    """
    Generate sample intensity data that correlates with concentration data.
    
    Args:
        concentration_data: DataFrame with concentration values
        n_pixels: Number of pixels to generate
        noise_level: Amount of noise to add (0-1)
        
    Returns:
        DataFrame with intensity data
    """
    n_samples = len(concentration_data)
    sample_names = concentration_data.index
    pixel_names = [f'Pixel_{i:03d}' for i in range(1, n_pixels + 1)]
    
    # Create intensity data that correlates with concentrations
    intensity_data = np.zeros((n_samples, n_pixels))
    
    for i, (sample_name, conc_row) in enumerate(concentration_data.iterrows()):
        # Base intensity level
        base_intensity = np.random.normal(1000, 100)
        
        # Create pixel-specific responses to different elements
        sample_intensity = np.full(n_pixels, base_intensity)
        
        for j, element in enumerate(concentration_data.columns):
            # Different elements affect different pixel ranges
            element_pixels = slice(j * (n_pixels // len(concentration_data.columns)),
                                 (j + 1) * (n_pixels // len(concentration_data.columns)))
            
            # Intensity response proportional to concentration
            response_factor = 0.1 + 0.5 * np.random.random()  # Random sensitivity
            concentration = conc_row[element]
            
            # Add element-specific signal
            element_signal = concentration * response_factor
            sample_intensity[element_pixels] += element_signal
            
            # Add some cross-talk to other pixels
            cross_talk = element_signal * 0.1 * np.random.random(n_pixels)
            sample_intensity += cross_talk
        
        # Add noise
        noise = np.random.normal(0, noise_level * sample_intensity.mean(), n_pixels)
        sample_intensity += noise
        
        # Ensure positive values
        sample_intensity = np.maximum(sample_intensity, 10)
        
        intensity_data[i] = sample_intensity
    
    df = pd.DataFrame(intensity_data, index=sample_names, columns=pixel_names)
    return df

def generate_test_intensity_data(base_intensity_data: pd.DataFrame, n_test_samples: int = 10) -> pd.DataFrame:
    """Generate test intensity data for prediction testing."""
    test_sample_names = [f'Test_{i:03d}' for i in range(1, n_test_samples + 1)]
    
    # Generate variations of existing intensity patterns
    test_data = []
    
    for i in range(n_test_samples):
        # Select a random reference sample
        ref_sample = base_intensity_data.sample(1).iloc[0]
        
        # Add some variation
        variation_factor = 0.8 + 0.4 * np.random.random()  # 0.8 to 1.2 factor
        noise = np.random.normal(0, 0.05 * ref_sample.mean(), len(ref_sample))
        
        test_sample = ref_sample * variation_factor + noise
        test_sample = np.maximum(test_sample, 10)  # Ensure positive values
        
        test_data.append(test_sample)
    
    test_df = pd.DataFrame(test_data, index=test_sample_names, columns=base_intensity_data.columns)
    return test_df

def main():
    """Generate all sample data files."""
    print("Generating sample data for Intensity Predictor app...")
    
    # Create sample data directory
    sample_dir = create_sample_dir()
    
    # Generate concentration data
    print("Generating concentration data...")
    concentration_df = generate_concentration_data(n_samples=50)
    conc_file = os.path.join(sample_dir, "concentration_data.xlsx")
    concentration_df.to_excel(conc_file)
    print(f"✓ Concentration data saved to: {conc_file}")
    print(f"  Shape: {concentration_df.shape}")
    print(f"  Elements: {', '.join(concentration_df.columns)}")
    
    # Generate intensity data
    print("\nGenerating intensity data...")
    intensity_df = generate_intensity_data(concentration_df, n_pixels=200)
    intensity_file = os.path.join(sample_dir, "intensity_data.xlsx")
    intensity_df.to_excel(intensity_file)
    print(f"✓ Intensity data saved to: {intensity_file}")
    print(f"  Shape: {intensity_df.shape}")
    
    # Generate test intensity data
    print("\nGenerating test intensity data...")
    test_intensity_df = generate_test_intensity_data(intensity_df, n_test_samples=10)
    test_file = os.path.join(sample_dir, "test_intensity_data.xlsx")
    test_intensity_df.to_excel(test_file)
    print(f"✓ Test intensity data saved to: {test_file}")
    print(f"  Shape: {test_intensity_df.shape}")
    
    print("\nSample data generation completed!")
    print(f"\nFiles created in: {sample_dir}")
    print("\nYou can now test the application with these files.")
    
    # Display sample data preview
    print("\n" + "="*60)
    print("CONCENTRATION DATA PREVIEW:")
    print("="*60)
    print(concentration_df.head())
    
    print("\n" + "="*60)
    print("INTENSITY DATA PREVIEW (first 5 samples, first 10 pixels):")
    print("="*60)
    print(intensity_df.iloc[:5, :10])

if __name__ == "__main__":
    main()
