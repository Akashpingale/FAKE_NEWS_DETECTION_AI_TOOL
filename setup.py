import subprocess
import sys
import os

def install_dependencies():
    print("Installing dependencies...")
    packages = [
        "numpy==1.23.5", 
        "pandas==1.5.3", 
        "scikit-learn==1.0.2", 
        "nltk==3.8.1", 
        "streamlit==1.24.0"
    ]
    
    for package in packages:
        print(f"Installing {package}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
    
    print("All dependencies installed successfully.")

def download_nltk_data():
    print("Downloading NLTK data...")
    import nltk
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('wordnet')
    print("NLTK data downloaded successfully.")

def create_sample_dataset():
    print("Creating sample dataset...")
    import pandas as pd
    import os
    
    # Create data directory if it doesn't exist
    if not os.path.exists("data"):
        os.makedirs("data")
    
    # Create a simple sample dataset
    data = {
        'text': [
            "Scientists discover new treatment for cancer that shows promising results in clinical trials.",
            "Breaking: Celebrity secretly gives birth to alien baby, claims it was abducted by UFO.",
            "New research shows that regular exercise can improve mental health and reduce stress.",
            "5G towers are actually mind control devices designed by the government.",
            "World leaders agree on new climate change initiatives at UN summit.",
            "Doctors don't want you to know this one weird trick that cures all diseases.",
            "Study reveals benefits of Mediterranean diet for heart health.",
            "SHOCKING: Water companies secretly adding mind-control chemicals to tap water.",
            "New educational policy aims to improve literacy rates among children.",
            "Secret document reveals shadowy global elite controlling world events."
        ],
        'label': [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]  # 0 = real, 1 = fake
    }
    
    df = pd.DataFrame(data)
    df.to_csv("data/sample_dataset.csv", index=False)
    print("Sample dataset created successfully.")

def setup_model_directory():
    if not os.path.exists("models"):
        os.makedirs("models")

if __name__ == "__main__":
    install_dependencies()
    download_nltk_data()
    create_sample_dataset()
    setup_model_directory()
    print("\nSetup completed successfully. You can now run the system with: python train_model.py")
