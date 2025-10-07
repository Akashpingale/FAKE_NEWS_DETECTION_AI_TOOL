"""
Simple Fake News Detector
No external dependencies required
"""
import os
import re
import math
import csv
from collections import Counter, defaultdict

class SimpleTextProcessor:
    def __init__(self):
        self.stop_words = {
            'a', 'an', 'the', 'and', 'or', 'but', 'is', 'are', 'was', 'were', 
            'in', 'on', 'at', 'to', 'for', 'with', 'by', 'about', 'against', 
            'between', 'into', 'through', 'during', 'before', 'after', 'above', 
            'below', 'from', 'up', 'down', 'of', 'off', 'over', 'under', 'again', 
            'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why', 
            'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 
            'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 
            'than', 'too', 'very', 'can', 'will', 'just', 'should', 'now'
        }
    
    def preprocess_text(self, text):
        """Basic text preprocessing"""
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters and numbers
        text = re.sub(r'[^a-z\s]', '', text)
        
        # Tokenize (simple split by space)
        tokens = text.split()
        
        # Remove stopwords
        tokens = [token for token in tokens if token not in self.stop_words]
        
        return tokens

class SimpleFakeNewsDetector:
    def __init__(self):
        self.vocabulary = set()
        self.class_word_counts = {0: Counter(), 1: Counter()}
        self.class_doc_counts = {0: 0, 1: 0}
        self.preprocessor = SimpleTextProcessor()
        
    def train(self, texts, labels):
        """Train the naive Bayes classifier"""
        for text, label in zip(texts, labels):
            tokens = self.preprocessor.preprocess_text(text)
            self.vocabulary.update(tokens)
            
            # Update class document count
            self.class_doc_counts[label] += 1
            
            # Update word counts for this class
            for token in tokens:
                self.class_word_counts[label][token] += 1
    
    def predict(self, text):
        """Predict class for a text using Naive Bayes"""
        tokens = self.preprocessor.preprocess_text(text)
        
        # Calculate prior probabilities
        total_docs = self.class_doc_counts[0] + self.class_doc_counts[1]
        prior_0 = self.class_doc_counts[0] / total_docs
        prior_1 = self.class_doc_counts[1] / total_docs
        
        # Calculate likelihood
        total_words_0 = sum(self.class_word_counts[0].values())
        total_words_1 = sum(self.class_word_counts[1].values())
        vocab_size = len(self.vocabulary)
        
        # Initialize log probabilities with priors
        log_prob_0 = math.log(prior_0)
        log_prob_1 = math.log(prior_1)
        
        # Add log probabilities for each token
        for token in tokens:
            # Laplace smoothing
            count_token_0 = self.class_word_counts[0].get(token, 0) + 1
            count_token_1 = self.class_word_counts[1].get(token, 0) + 1
            
            # Update log probabilities
            log_prob_0 += math.log(count_token_0 / (total_words_0 + vocab_size))
            log_prob_1 += math.log(count_token_1 / (total_words_1 + vocab_size))
        
        # Return prediction and confidence
        fake_prob = math.exp(log_prob_1) / (math.exp(log_prob_0) + math.exp(log_prob_1))
        return 1 if log_prob_1 > log_prob_0 else 0, fake_prob

def create_sample_dataset():
    """Create a simple sample dataset"""
    if not os.path.exists("data"):
        os.makedirs("data")
    
    with open("data/simple_dataset.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label"])
        
        # Example data: real news (0) and fake news (1)
        data = [
            ["Scientists discover new treatment for cancer that shows promising results in clinical trials.", 0],
            ["Breaking: Celebrity secretly gives birth to alien baby, claims it was abducted by UFO.", 1],
            ["New research shows that regular exercise can improve mental health and reduce stress.", 0],
            ["5G towers are actually mind control devices designed by the government.", 1],
            ["World leaders agree on new climate change initiatives at UN summit.", 0],
            ["Doctors don't want you to know this one weird trick that cures all diseases.", 1],
            ["Study reveals benefits of Mediterranean diet for heart health.", 0],
            ["SHOCKING: Water companies secretly adding mind-control chemicals to tap water.", 1],
            ["New educational policy aims to improve literacy rates among children.", 0],
            ["Secret document reveals shadowy global elite controlling world events.", 1]
        ]
        
        for item in data:
            writer.writerow(item)

def train_and_evaluate():
    """Train the model and evaluate on test examples"""
    # Create sample dataset if it doesn't exist
    if not os.path.exists("data/simple_dataset.csv"):
        create_sample_dataset()
    
    # Load dataset
    texts, labels = [], []
    with open("data/simple_dataset.csv", "r") as f:
        reader = csv.reader(f)
        next(reader)  # Skip header
        for row in reader:
            texts.append(row[0])
            labels.append(int(row[1]))
    
    # Train the model
    detector = SimpleFakeNewsDetector()
    detector.train(texts, labels)
    
    # Evaluate on the same data (for demonstration)
    correct = 0
    for text, true_label in zip(texts, labels):
        pred_label, prob = detector.predict(text)
        if pred_label == true_label:
            correct += 1
    
    accuracy = correct / len(texts)
    print(f"Training accuracy: {accuracy:.2f}")
    
    return detector

def interactive_mode(detector):
    """Interactive mode for classifying user input"""
    print("\n=== Fake News Detector Interactive Mode ===")
    print("Enter a news headline or article to classify (or 'q' to quit):")
    
    while True:
        text = input("\nEnter text: ")
        if text.lower() == 'q':
            break
        
        pred_label, prob = detector.predict(text)
        
        if pred_label == 1:
            print(f"⚠️ LIKELY FAKE NEWS (Confidence: {prob:.2f})")
        else:
            print(f"✅ LIKELY RELIABLE (Confidence: {1-prob:.2f})")

if __name__ == "__main__":
    print("=== Simple Fake News Detector ===")
    print("Creating dataset and training model...")
    
    detector = train_and_evaluate()
    
    # Test a few examples
    test_examples = [
        "Scientists have found evidence of water on Mars.",
        "Politicians are actually lizard people in disguise.",
        "New study shows correlation between diet and longevity.",
        "Secret microchips being implanted through vaccines."
    ]
    
    print("\n=== Example Classifications ===")
    for example in test_examples:
        pred_label, prob = detector.predict(example)
        result = "FAKE NEWS" if pred_label == 1 else "RELIABLE"
        confidence = prob if pred_label == 1 else 1-prob
        print(f'"{example}"\n→ {result} (Confidence: {confidence:.2f})\n')
    
    # Start interactive mode
    interactive_mode(detector)
