"""
Data loading module for reading Excel files containing concentration and intensity data.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, Optional
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """Class to handle loading and preprocessing of Excel data files."""
    
    def __init__(self):
        self.concentration_data = None
        self.intensity_data = None
        self.aligned_data = None
    
    def load_concentration_data(self, file_path: str, sheet_name: str = None) -> pd.DataFrame:
        """
        Load concentration data from Excel file.
        
        Expected format:
        - First row: element names
        - First column: sample names
        - Values: concentration data for each element in each sample
        
        Args:
            file_path: Path to the Excel file
            sheet_name: Name of the sheet (optional)
            
        Returns:
            DataFrame with samples as rows and elements as columns
        """
        try:
            # Read the Excel file
            df = pd.read_excel(file_path, sheet_name=sheet_name, index_col=0)
            
            # Ensure we have proper column names (elements)
            if len(df.columns) == 0:
                raise ValueError("No element names found in first row")
            
            # Clean up any unnamed columns
            df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
            
            # Remove any completely empty rows or columns
            df = df.dropna(how='all', axis=0).dropna(how='all', axis=1)
            
            self.concentration_data = df
            logger.info(f"Loaded concentration data: {df.shape[0]} samples, {df.shape[1]} elements")
            logger.info(f"Elements: {list(df.columns)}")
            logger.info(f"Sample names: {list(df.index[:5])}...")  # Show first 5 samples
            
            return df
            
        except Exception as e:
            logger.error(f"Error loading concentration data: {str(e)}")
            raise
    
    def load_intensity_data(self, file_path: str, sheet_name: str = None) -> pd.DataFrame:
        """
        Load intensity data from Excel file.
        
        Expected format:
        - First row: pixel numbers
        - First column: sample names
        - Values: intensity data for each pixel in each sample
        
        Args:
            file_path: Path to the Excel file
            sheet_name: Name of the sheet (optional)
            
        Returns:
            DataFrame with samples as rows and pixels as columns
        """
        try:
            # Read the Excel file
            df = pd.read_excel(file_path, sheet_name=sheet_name, index_col=0)
            
            # Ensure we have proper column names (pixels)
            if len(df.columns) == 0:
                raise ValueError("No pixel numbers found in first row")
            
            # Clean up any unnamed columns
            df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
            
            # Remove any completely empty rows or columns
            df = df.dropna(how='all', axis=0).dropna(how='all', axis=1)
            
            self.intensity_data = df
            logger.info(f"Loaded intensity data: {df.shape[0]} samples, {df.shape[1]} pixels")
            logger.info(f"Pixel range: {df.columns[0]} to {df.columns[-1]}")
            logger.info(f"Sample names: {list(df.index[:5])}...")  # Show first 5 samples
            
            return df
            
        except Exception as e:
            logger.error(f"Error loading intensity data: {str(e)}")
            raise
    
    def align_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Align concentration and intensity data by sample names.
        
        Returns:
            Tuple of (aligned_concentration_data, aligned_intensity_data)
        """
        if self.concentration_data is None or self.intensity_data is None:
            raise ValueError("Both concentration and intensity data must be loaded first")
        
        # Find common samples
        common_samples = list(set(self.concentration_data.index) & 
                            set(self.intensity_data.index))
        
        if len(common_samples) == 0:
            raise ValueError("No common samples found between concentration and intensity data")
        
        logger.info(f"Found {len(common_samples)} common samples")
        
        # Align data by common samples
        aligned_conc = self.concentration_data.loc[common_samples].copy()
        aligned_intensity = self.intensity_data.loc[common_samples].copy()
        
        # Sort both by index to ensure alignment
        aligned_conc = aligned_conc.sort_index()
        aligned_intensity = aligned_intensity.sort_index()
        
        # Check for missing values
        conc_missing = aligned_conc.isnull().sum().sum()
        intensity_missing = aligned_intensity.isnull().sum().sum()
        
        logger.info(f"Missing values - Concentration: {conc_missing}, Intensity: {intensity_missing}")
        
        self.aligned_data = {
            'concentration': aligned_conc,
            'intensity': aligned_intensity,
            'common_samples': common_samples
        }
        
        return aligned_conc, aligned_intensity
    
    def get_training_data(self, element: str = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare training data for machine learning.
        
        Args:
            element: Specific element to predict (if None, uses all elements)
            
        Returns:
            Tuple of (X, y) where X is intensity data and y is concentration data
        """
        if self.aligned_data is None:
            raise ValueError("Data must be aligned first using align_data()")
        
        conc_data = self.aligned_data['concentration']
        intensity_data = self.aligned_data['intensity']
        
        # Use intensity data as features (X)
        X = intensity_data.values
        
        # Use concentration data as targets (y)
        if element:
            if element not in conc_data.columns:
                raise ValueError(f"Element '{element}' not found in concentration data")
            y = conc_data[element].values
        else:
            y = conc_data.values
        
        # Remove samples with missing values
        if element:
            mask = ~(np.isnan(X).any(axis=1) | np.isnan(y))
        else:
            mask = ~(np.isnan(X).any(axis=1) | np.isnan(y).any(axis=1))
        
        X_clean = X[mask]
        y_clean = y[mask]
        
        logger.info(f"Training data shape: X={X_clean.shape}, y={y_clean.shape}")
        
        return X_clean, y_clean
    
    def get_data_summary(self) -> Dict:
        """Get summary information about loaded data."""
        summary = {}
        
        if self.concentration_data is not None:
            summary['concentration'] = {
                'shape': self.concentration_data.shape,
                'elements': list(self.concentration_data.columns),
                'samples': list(self.concentration_data.index)
            }
        
        if self.intensity_data is not None:
            summary['intensity'] = {
                'shape': self.intensity_data.shape,
                'pixel_count': self.intensity_data.shape[1],
                'samples': list(self.intensity_data.index)
            }
        
        if self.aligned_data is not None:
            summary['aligned'] = {
                'common_samples': len(self.aligned_data['common_samples']),
                'sample_names': self.aligned_data['common_samples'][:10]  # Show first 10
            }
        
        return summary
