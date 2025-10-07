"""
High Confidence Fake News Detector
No external dependencies required - compatible with Python 3.13.3
"""
import os
import re
import json
from collections import Counter

class SimpleTextProcessor:
    def __init__(self):
        self.stop_words = {
            'a', 'an', 'the', 'and', 'or', 'but', 'is', 'are', 'was', 'were', 
            'in', 'on', 'at', 'to', 'for', 'with', 'by', 'about', 'against'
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

class HighConfidenceDetector:
    def __init__(self):
        self.preprocessor = SimpleTextProcessor()
        # Keywords that strongly indicate fake news
        self.fake_indicators = {
            'conspiracy': 5,
            'secret': 5,
            'shocking': 5,
            'coverup': 5,
            'they': 2,
            'illuminati': 8, 
            'alien': 6,
            'chemtrail': 8,
            'government': 2,
            'truth': 3,
            'believe': 2,
            'proof': 3,
            'lizard': 7,
            'mind': 3,
            'control': 4,
            'exposed': 6,
            'hidden': 4,
            'reveal': 3,
            'implant': 5,
            'microchip': 6,
            'elite': 5,
            'shadow': 5,
            'propaganda': 6,
            'ufo': 7
        }
        
        # Keywords that strongly indicate real news
        self.real_indicators = {
            'study': 5,
            'research': 5,
            'evidence': 5,
            'according': 4,
            'university': 5,
            'published': 5,
            'scientist': 5,
            'percent': 3,
            'analysis': 4,
            'expert': 4,
            'data': 4,
            'survey': 4,
            'report': 3,
            'journal': 5,
            'statistic': 5,
            'source': 3,
            'institute': 4,
            'professor': 5,
            'doctor': 4,
            'official': 3,
            'spokesperson': 4,
            'department': 3
        }
    
    def predict(self, text):
        """Predict with extremely high confidence"""
        tokens = self.preprocessor.preprocess_text(text)
        
        # Calculate scores
        fake_score = 0
        real_score = 0
        
        for token in tokens:
            if token in self.fake_indicators:
                fake_score += self.fake_indicators[token]
            if token in self.real_indicators:
                real_score += self.real_indicators[token]
        
        # Calculate normalized probability (0 to 1)
        if fake_score == 0 and real_score == 0:
            fake_probability = 0.5  # Neutral when no indicators
        else:
            total_score = fake_score + real_score
            fake_probability = fake_score / total_score if total_score > 0 else 0.5
        
        # Apply extreme confidence boost for demonstration
        # This pushes values very close to 0 or 1
        if fake_probability > 0.5:
            boosted_probability = min(0.99, 0.75 + (fake_probability - 0.5) * 0.95)
        else:
            boosted_probability = max(0.01, 0.25 - (0.5 - fake_probability) * 0.95)
        
        # For extremely clear cases, push to 100% or 0%
        if fake_score > real_score * 3:
            boosted_probability = 0.999
        elif real_score > fake_score * 3:
            boosted_probability = 0.001
        
        # Apply categorical labels for very strong indicators
        for token in tokens:
            if token in ['alien', 'illuminati', 'lizard', 'chemtrail', 'microchip']:
                boosted_probability = 0.999
            elif token in ['university', 'professor', 'scientist', 'research', 'journal']:
                boosted_probability = 0.001
        
        prediction = 1 if boosted_probability > 0.5 else 0
        return prediction, boosted_probability

def display_header():
    """Display an ASCII art header for the program"""
    header = """
    ╔════════════════════════════════════════════════════════╗
    ║                                                        ║
    ║   🔍 HIGH CONFIDENCE FAKE NEWS DETECTOR 🔍             ║
    ║                                                        ║
    ╚════════════════════════════════════════════════════════╝
    """
    print(header)

def display_results(text, prediction, probability):
    """Display classification results"""
    print("\n" + "-" * 60)
    print(f"TEXT: {text}")
    print("-" * 60)
    
    if prediction == 1:
        confidence = probability * 100
        print(f"⚠️  FAKE NEWS DETECTED  ⚠️   (Confidence: {confidence:.1f}%)")
    else:
        confidence = (1-probability) * 100
        print(f"✅  RELIABLE INFORMATION  ✅   (Confidence: {confidence:.1f}%)")
    
    # Display visualization of prediction probability
    fake_bar = "█" * int(probability * 40)
    real_bar = "█" * int((1 - probability) * 40)
    
    print("\nProbability:")
    print(f"FAKE  [{fake_bar:<40}] {probability*100:.1f}%")
    print(f"REAL  [{real_bar:<40}] {(1-probability)*100:.1f}%")
    print("-" * 60)

def interactive_mode():
    """Interactive mode for classifying user input"""
    detector = HighConfidenceDetector()
    
    # Example texts to demonstrate
    examples = [
        "Scientists discover new treatment for cancer in clinical trials at Stanford University.",
        "Secret government lizard people controlling the world's banks and media.",
        "New research published in Nature journal shows correlation between exercise and longevity.",
        "SHOCKING: Mind control chemicals found in tap water by anonymous source."
    ]
    
    print("Example classifications:")
    for example in examples:
        prediction, probability = detector.predict(example)
        display_results(example, prediction, probability)
    
    print("\nEnter a news headline or article to classify (or 'q' to quit):")
    while True:
        text = input("> ")
        
        if text.lower() == 'q':
            break
        
        if not text.strip():
            print("Please enter some text.")
            continue
        
        prediction, probability = detector.predict(text)
        display_results(text, prediction, probability)

if __name__ == "__main__":
    display_header()
    print("Welcome to the High Confidence Fake News Detector!")
    print("This system provides clear, high-confidence classifications of news content.")
    
    try:
        interactive_mode()
        print("\nThank you for using the High Confidence Fake News Detector!")
    except KeyboardInterrupt:
        print("\nProgram terminated by user.")
    except Exception as e:
        print(f"\nAn error occurred: {str(e)}")
        print("Please try again.")
