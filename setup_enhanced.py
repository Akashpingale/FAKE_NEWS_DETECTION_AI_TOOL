"""
Setup script for Enhanced Fake News Detector
This script will install required dependencies and download necessary data
"""
import os
import subprocess
import sys
import importlib.util

def check_module_installed(module_name):
    """Check if a Python module is installed"""
    return importlib.util.find_spec(module_name) is not None

def install_dependencies():
    """Install required dependencies"""
    print("Installing required dependencies...")
    
    # Essential dependencies
    dependencies = [
        "streamlit",          # For web interface
        "pandas",             # For data handling
        "matplotlib",         # For visualizations
        "seaborn",            # For enhanced visualizations
        "nltk",               # For NLP utilities
        "scikit-learn",       # For machine learning utilities
        "tqdm"                # For progress bars
    ]
    
    # Optional transformer dependencies (will be skipped if installation fails)
    transformer_deps = [
        "transformers",       # For advanced NLP models
        "torch",              # PyTorch for deep learning
    ]
    
    # Create models directory
    if not os.path.exists("models"):
        os.makedirs("models")
    
    # Install essential dependencies
    for package in dependencies:
        if not check_module_installed(package):
            print(f"Installing {package}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        else:
            print(f"{package} is already installed")
    
    # Try to install transformer dependencies (may fail on some systems)
    for package in transformer_deps:
        if not check_module_installed(package):
            try:
                print(f"Attempting to install {package}...")
                subprocess.check_call([sys.executable, "-m", "pip", "install", package])
                print(f"{package} installed successfully")
            except Exception as e:
                print(f"Warning: Failed to install {package}: {e}")
                print(f"The system will fall back to the simpler detection model")
        else:
            print(f"{package} is already installed")
    
    print("Dependency installation complete")

def download_nltk_data():
    """Download required NLTK data"""
    print("Downloading NLTK data...")
    
    try:
        import nltk
        
        # Download essential NLTK data
        nltk.download('punkt')
        nltk.download('stopwords')
        nltk.download('wordnet')
        
        print("NLTK data downloaded successfully")
    except Exception as e:
        print(f"Error downloading NLTK data: {e}")
        print("Some text preprocessing features may not work correctly")

def setup_sample_data():
    """Set up sample dataset for analysis"""
    print("Setting up sample data...")
    
    # Create data directory if it doesn't exist
    if not os.path.exists("data"):
        os.makedirs("data")
    
    # Import necessary modules
    try:
        from advanced_model import create_sample_dataset
        create_sample_dataset()
        print("Sample dataset created successfully")
    except Exception as e:
        print(f"Error creating sample dataset: {e}")
        print("You may need to create sample data manually")

def setup_env_file():
    """Create .env file for environment variables"""
    env_path = ".env"
    
    if not os.path.exists(env_path):
        with open(env_path, "w") as f:
            f.write("# Environment variables for Fake News Detector\n")
            f.write("MODEL_TYPE=high_confidence\n")
            f.write("CONFIDENCE_THRESHOLD=0.7\n")
        
        print(".env file created")
    else:
        print(".env file already exists")

def create_readme():
    """Create README file"""
    readme_path = "README.md"
    
    if not os.path.exists(readme_path):
        with open(readme_path, "w") as f:
            f.write("# Enhanced Fake News Detector\n\n")
            f.write("An advanced AI-powered fake news detection system with high accuracy.\n\n")
            f.write("## Features\n\n")
            f.write("- Deep text analysis using NLP\n")
            f.write("- High confidence predictions\n")
            f.write("- Beautiful web interface\n")
            f.write("- Detailed analysis reports\n\n")
            f.write("## Getting Started\n\n")
            f.write("1. Run `setup_enhanced.py` to install dependencies\n")
            f.write("2. Run `run_enhanced.bat` to launch the application\n\n")
            f.write("## Requirements\n\n")
            f.write("- Python 3.8 or higher\n")
            f.write("- Internet connection for initial setup\n")
        
        print("README file created")
    else:
        print("README file already exists")

def create_run_script():
    """Create run script for launching the application"""
    bat_path = "run_enhanced.bat"
    
    with open(bat_path, "w") as f:
        f.write("@echo off\n")
        f.write("echo ===============================================\n")
        f.write("echo Enhanced Fake News Detector - Launching Web UI\n")
        f.write("echo ===============================================\n\n")
        f.write("echo Starting Streamlit server...\n")
        f.write("start \"\" http://localhost:8501\n")
        f.write("streamlit run enhanced_app.py\n\n")
        f.write("pause\n")
    
    print(f"Run script created: {bat_path}")

def main():
    """Main setup function"""
    print("===================================================")
    print("Enhanced Fake News Detector - Setup")
    print("===================================================")
    
    install_dependencies()
    download_nltk_data()
    setup_sample_data()
    setup_env_file()
    create_readme()
    create_run_script()
    
    print("\nSetup complete!")
    print("You can now run the application by executing 'run_enhanced.bat'")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error during setup: {e}")
        print("Please fix the error and try again")
        sys.exit(1)
