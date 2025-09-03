#!/usr/bin/env python3
"""
Installation script for the Intensity Predictor application.
"""

import subprocess
import sys
import os

def install_requirements():
    """Install required packages."""
    requirements_file = os.path.join(os.path.dirname(__file__), 'requirements.txt')
    
    print("Installing required packages...")
    try:
        subprocess.check_call([
            sys.executable, '-m', 'pip', 'install', '-r', requirements_file
        ])
        print("✓ All packages installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed to install packages: {e}")
        return False

def check_python_version():
    """Check if Python version is compatible."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"✗ Python 3.8+ required, found {version.major}.{version.minor}")
        return False
    else:
        print(f"✓ Python version {version.major}.{version.minor} is compatible")
        return True

def main():
    """Main installation function."""
    print("Intensity Predictor App - Installation")
    print("=" * 40)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Install requirements
    if not install_requirements():
        sys.exit(1)
    
    print("\\nInstallation completed successfully!")
    print("\\nTo run the application:")
    print("  python main_app.py")
    print("\\nTo generate sample data for testing:")
    print("  python generate_sample_data.py")

if __name__ == "__main__":
    main()
