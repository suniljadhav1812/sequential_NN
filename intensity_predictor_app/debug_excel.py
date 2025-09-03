#!/usr/bin/env python3
"""
Debug script to check Excel file reading.
"""

import pandas as pd
import os

def debug_excel_reading():
    sample_dir = "/Users/suniljadhav/intensity_predictor_app/sample_data"
    conc_file = os.path.join(sample_dir, "concentration_data.xlsx")
    
    print(f"Checking file: {conc_file}")
    print(f"File exists: {os.path.exists(conc_file)}")
    
    if os.path.exists(conc_file):
        # Try different ways to read the file
        print("\\nAttempt 1: Read without index_col")
        try:
            df1 = pd.read_excel(conc_file)
            print(f"Success! Type: {type(df1)}, Shape: {df1.shape}")
            print("First few rows:")
            print(df1.head())
        except Exception as e:
            print(f"Failed: {e}")
        
        print("\\nAttempt 2: Read with index_col=0")
        try:
            df2 = pd.read_excel(conc_file, index_col=0)
            print(f"Success! Type: {type(df2)}, Shape: {df2.shape}")
            print("First few rows:")
            print(df2.head())
        except Exception as e:
            print(f"Failed: {e}")
        
        print("\\nAttempt 3: Check sheet names")
        try:
            xl_file = pd.ExcelFile(conc_file)
            print(f"Sheet names: {xl_file.sheet_names}")
        except Exception as e:
            print(f"Failed: {e}")

if __name__ == "__main__":
    debug_excel_reading()
