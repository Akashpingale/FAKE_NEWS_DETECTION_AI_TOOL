import pandas as pd
import os
import joblib
from src.preprocessor import TextPreprocessor
from src.model import FakeNewsDetector

def train_model():
    print("Loading dataset...")
    try:
        # Load the dataset
        df = pd.read_csv("data/sample_dataset.csv")
        
        # Initialize preprocessor and model
        preprocessor = TextPreprocessor()
        detector = FakeNewsDetector()
        
        print("Preprocessing text data...")
        # Preprocess the text data
        processed_texts = preprocessor.prepare_features(df['text'].tolist())
        
        print("Training model...")
        # Train the model
        results = detector.train(processed_texts, df['label'].tolist())
        
        print(f"Model trained with accuracy: {results['accuracy']:.4f}")
        
        # Create model directory if it doesn't exist
        if not os.path.exists("models"):
            os.makedirs("models")
        
        # Save the model and vectorizer
        print("Saving model...")
        detector.save_model("models/fake_news_model.joblib", "models/vectorizer.joblib")
        
        print("Model saved successfully!")
        print("\nYou can now run the Streamlit app with: python -m streamlit run app.py")
        
    except Exception as e:
        print(f"Error during training: {str(e)}")

if __name__ == "__main__":
    train_model()
