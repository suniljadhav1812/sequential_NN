#!/usr/bin/env python3
"""
Simple launcher for the Intensity Predictor application.
"""

import sys
import os

# Add current directory to path so imports work
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

try:
    from main_app import main
    
    if __name__ == "__main__":
        print("Starting Intensity Predictor Application...")
        main()
        
except ImportError as e:
    print(f"Error importing modules: {e}")
    print("Please make sure all dependencies are installed:")
    print("  python install.py")
    sys.exit(1)
except Exception as e:
    print(f"Error starting application: {e}")
    sys.exit(1)
