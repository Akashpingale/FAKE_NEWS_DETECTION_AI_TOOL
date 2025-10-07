"""
Advanced Fake News Detection Model using Transformers
"""
import os
import re
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Text preprocessing utilities
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Transformers for advanced NLP
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import Trainer, TrainingArguments
from transformers import pipeline

# For caching model predictions
import joblib

# Import tqdm for progress bars
from tqdm import tqdm

class AdvancedTextPreprocessor:
    """Advanced text preprocessing for fake news detection"""
    
    def __init__(self):
        # Download required NLTK resources
        try:
            nltk.data.find('tokenizers/punkt')
            nltk.data.find('corpora/stopwords')
            nltk.data.find('corpora/wordnet')
        except LookupError:
            nltk.download('punkt')
            nltk.download('stopwords')
            nltk.download('wordnet')
        
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
    def clean_text(self, text):
        """Basic cleaning of text"""
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'https?://\S+|www\.\S+', '', text)
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Remove special characters and numbers
        text = re.sub(r'[^\w\s]', '', text)
        text = re.sub(r'\d+', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def deep_process(self, text):
        """Deep processing for traditional ML models"""
        # Clean the text first
        text = self.clean_text(text)
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and lemmatize
        processed_tokens = [
            self.lemmatizer.lemmatize(token) 
            for token in tokens 
            if token not in self.stop_words
        ]
        
        return ' '.join(processed_tokens)
    
    def process_for_transformer(self, text):
        """Minimal processing for transformer models"""
        # For transformer models, we do minimal preprocessing
        # as the model handles most linguistic features
        
        # Just clean the text to remove noise
        return self.clean_text(text)

class TransformerFakeNewsDetector:
    """Fake news detector using transformer models like BERT"""
    
    def __init__(self, model_name="distilbert-base-uncased"):
        self.model_name = model_name
        self.preprocessor = AdvancedTextPreprocessor()
        self.tokenizer = None
        self.model = None
        self.classifier = None
        
    def setup_model(self):
        """Set up the transformer model and tokenizer"""
        print(f"Setting up model: {self.model_name}")
        
        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, 
            num_labels=2
        )
        
        # Set up text classification pipeline
        self.classifier = pipeline(
            "text-classification", 
            model=self.model, 
            tokenizer=self.tokenizer
        )
        
        print("Model setup complete")
        
    def train(self, train_texts, train_labels, validation_texts=None, validation_labels=None, epochs=3):
        """Train the transformer model on fake news data"""
        # Set up model if not already done
        if self.tokenizer is None or self.model is None:
            self.setup_model()
        
        print("Preparing data for training...")
        
        # Create training dataset
        train_encodings = self.tokenizer(
            train_texts, 
            truncation=True, 
            padding=True, 
            max_length=512,
            return_tensors="pt"
        )
        
        # Create validation dataset if provided
        if validation_texts is not None and validation_labels is not None:
            val_encodings = self.tokenizer(
                validation_texts, 
                truncation=True, 
                padding=True, 
                max_length=512,
                return_tensors="pt"
            )
        
        # Create dataset class
        class NewsDataset(torch.utils.data.Dataset):
            def __init__(self, encodings, labels):
                self.encodings = encodings
                self.labels = labels

            def __getitem__(self, idx):
                item = {key: val[idx] for key, val in self.encodings.items()}
                item['labels'] = self.labels[idx]
                return item

            def __len__(self):
                return len(self.labels)
        
        # Convert to dataset objects
        train_dataset = NewsDataset(train_encodings, train_labels)
        
        if validation_texts is not None and validation_labels is not None:
            val_dataset = NewsDataset(val_encodings, validation_labels)
        else:
            val_dataset = None
        
        # Set up training arguments
        training_args = TrainingArguments(
            output_dir="./results",
            num_train_epochs=epochs,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=8,
            warmup_steps=500,
            weight_decay=0.01,
            logging_dir="./logs",
            logging_steps=10,
            evaluation_strategy="epoch" if val_dataset else "no",
        )
        
        # Initialize trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset
        )
        
        print("Starting training...")
        trainer.train()
        print("Training complete")
        
        # Evaluate if validation data was provided
        if val_dataset:
            print("Evaluating model...")
            eval_results = trainer.evaluate()
            print(f"Evaluation results: {eval_results}")
        
        return trainer
    
    def fine_tune_from_pretrained(self, model_path):
        """Fine-tune from a pretrained fake news model"""
        print(f"Loading pretrained model from: {model_path}")
        
        # Load the pretrained model
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        # Set up classifier pipeline
        self.classifier = pipeline(
            "text-classification", 
            model=self.model, 
            tokenizer=self.tokenizer
        )
        
        print("Model loaded successfully")
    
    def predict_with_transformers(self, text, threshold=0.5):
        """
        Predict using transformer models
        Returns: (prediction, confidence)
            prediction: 0 for real, 1 for fake
            confidence: confidence score (0-1)
        """
        # Set up model if not already done
        if self.classifier is None:
            self.setup_model()
        
        # Preprocess the text
        processed_text = self.preprocessor.process_for_transformer(text)
        
        # Get prediction from transformer model
        result = self.classifier(processed_text)[0]
        
        # Extract label and confidence
        label = result['label']
        confidence = result['score']
        
        # Map label to 0 (real) or 1 (fake)
        prediction = 1 if label == "LABEL_1" else 0
        
        return prediction, confidence
    
    def predict_offline(self, text):
        """
        Fallback prediction using keyword-based approach
        for when transformer models are not available
        """
        # Keywords that strongly indicate fake news
        fake_indicators = {
            'conspiracy': 5, 'secret': 5, 'shocking': 5, 'coverup': 5,
            'illuminati': 8, 'alien': 6, 'chemtrail': 8, 'lizard': 7,
            'mind control': 6, 'exposed': 6, 'microchip': 6, 'elite': 5,
            'shadow government': 7, 'propaganda': 6, 'ufo': 7
        }
        
        # Keywords that strongly indicate real news
        real_indicators = {
            'study': 5, 'research': 5, 'evidence': 5, 'according': 4,
            'university': 5, 'published': 5, 'scientist': 5, 'percent': 3,
            'analysis': 4, 'expert': 4, 'data': 4, 'survey': 4,
            'report': 3, 'journal': 5, 'professor': 5, 'source': 3
        }
        
        # Preprocess text
        processed_text = self.preprocessor.deep_process(text).lower()
        
        # Calculate scores
        fake_score = 0
        real_score = 0
        
        for word, weight in fake_indicators.items():
            if word in processed_text:
                fake_score += weight
        
        for word, weight in real_indicators.items():
            if word in processed_text:
                real_score += weight
        
        # Calculate confidence
        if fake_score == 0 and real_score == 0:
            return 0, 0.5  # Default when no indicators found
        
        total_score = fake_score + real_score
        fake_prob = fake_score / total_score if total_score > 0 else 0.5
        
        # Enhance confidence
        if fake_prob > 0.5:
            enhanced_prob = min(0.95, 0.5 + (fake_prob - 0.5) * 2)
            return 1, enhanced_prob
        else:
            enhanced_prob = max(0.05, fake_prob)
            return 0, enhanced_prob
    
    def predict(self, text):
        """
        Main prediction function
        Tries to use transformer model, falls back to keyword-based approach
        """
        try:
            # Try to use transformer model
            if self.classifier is not None:
                return self.predict_with_transformers(text)
            else:
                # Try to set up model
                self.setup_model()
                return self.predict_with_transformers(text)
        except Exception as e:
            print(f"Transformer prediction failed: {e}")
            print("Falling back to offline prediction")
            return self.predict_offline(text)
    
    def save_model(self, output_dir):
        """Save the trained model and tokenizer"""
        # Create output directory if it doesn't exist
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # Save model and tokenizer
        if self.model is not None and self.tokenizer is not None:
            self.model.save_pretrained(output_dir)
            self.tokenizer.save_pretrained(output_dir)
            print(f"Model saved to {output_dir}")
        else:
            print("No model to save. Please train or load a model first.")
    
    def load_model(self, model_dir):
        """Load a saved model"""
        if os.path.exists(model_dir):
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
                self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
                
                # Set up classifier pipeline
                self.classifier = pipeline(
                    "text-classification", 
                    model=self.model, 
                    tokenizer=self.tokenizer
                )
                
                print(f"Model loaded from {model_dir}")
                return True
            except Exception as e:
                print(f"Error loading model: {e}")
                return False
        else:
            print(f"Model directory {model_dir} does not exist")
            return False

def create_sample_dataset():
    """Create a sample dataset for training"""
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
            "Secret document reveals shadowy global elite controlling world events.",
            "Research team discovers ancient ruins beneath the ocean floor.",
            "Man discovers he's been living with alien implant for 20 years.",
            "New transportation system could reduce commute times by 50%.",
            "Government hiding evidence of bigfoot in national parks.",
            "Scientists develop more efficient solar panels for renewable energy.",
            "NASA covering up evidence of ancient civilization on Mars.",
            "Economic experts predict growth in sustainable industries.",
            "Chemtrails contain government mind control substances.",
            "New study links regular sleep patterns to improved cognitive function.",
            "Time travelers from future visiting us now, claims conspiracy theorist."
        ],
        'label': [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    }
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Create data directory if it doesn't exist
    if not os.path.exists("data"):
        os.makedirs("data")
    
    # Save to CSV
    df.to_csv("data/advanced_sample_dataset.csv", index=False)
    
    return df

def load_or_create_dataset():
    """Load dataset if exists, create if not"""
    dataset_path = "data/advanced_sample_dataset.csv"
    
    if os.path.exists(dataset_path):
        df = pd.read_csv(dataset_path)
        print(f"Loaded dataset with {len(df)} examples")
    else:
        print("Creating sample dataset...")
        df = create_sample_dataset()
        print(f"Created dataset with {len(df)} examples")
    
    return df

def evaluate_model(model, texts, labels):
    """Evaluate model performance"""
    predictions = []
    confidences = []
    
    for text in tqdm(texts, desc="Evaluating"):
        pred, conf = model.predict(text)
        predictions.append(pred)
        confidences.append(conf)
    
    # Calculate metrics
    accuracy = accuracy_score(labels, predictions)
    report = classification_report(labels, predictions)
    
    print(f"Accuracy: {accuracy:.4f}")
    print("Classification Report:")
    print(report)
    
    return accuracy, predictions, confidences
