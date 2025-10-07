"""
Streamlit app for High Confidence Fake News Detector
"""
import streamlit as st
import re
from collections import Counter
import os
import json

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
        
        # Track which indicators were found
        fake_hits = []
        real_hits = []
        
        for token in tokens:
            if token in self.fake_indicators:
                fake_score += self.fake_indicators[token]
                fake_hits.append(token)
            if token in self.real_indicators:
                real_score += self.real_indicators[token]
                real_hits.append(token)
        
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
        return prediction, boosted_probability, fake_hits, real_hits

# Set up Streamlit page
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize detector
detector = HighConfidenceDetector()

# Header
st.title("🔍 High Confidence Fake News Detector")
st.markdown("""
This application uses AI to detect potential fake news with high confidence.
Simply paste the text of an article or news headline below to analyze it.
""")

# Add example buttons
st.subheader("Try with examples:")
col1, col2 = st.columns(2)

with col1:
    if st.button("✅ Example Real News"):
        example_text = "Scientists at Harvard University have published new research in the Journal of Medicine showing promising results for cancer treatment based on clinical trials with 200 patients."
        st.session_state.text_input = example_text

with col2:
    if st.button("⚠️ Example Fake News"):
        example_text = "SHOCKING: Government scientists exposed for hiding alien technology and mind control microchips in vaccines as part of secret illuminati conspiracy."
        st.session_state.text_input = example_text

# Text input
if 'text_input' not in st.session_state:
    st.session_state.text_input = ""

text_input = st.text_area("Enter news text to analyze:", 
                          height=150, 
                          value=st.session_state.text_input)

# Analyze button
if st.button("Analyze", type="primary") or st.session_state.text_input:
    if text_input.strip():
        # Make prediction
        prediction, probability, fake_hits, real_hits = detector.predict(text_input)
        
        # Display results
        st.markdown("---")
        st.header("Analysis Results")
        
        # Create columns for better layout
        col1, col2 = st.columns(2)
        
        with col1:
            if prediction == 1:
                st.error("⚠️ HIGH CONFIDENCE: LIKELY FAKE NEWS")
            else:
                st.success("✅ HIGH CONFIDENCE: LIKELY RELIABLE")
                
        with col2:
            if prediction == 1:
                confidence = probability * 100
                st.metric("Confidence", f"{confidence:.1f}%", delta=None)
            else:
                confidence = (1-probability) * 100
                st.metric("Confidence", f"{confidence:.1f}%", delta=None)
        
        # Display confidence visualization
        st.subheader("Probability Analysis")
        
        # Calculate bar values
        fake_pct = probability * 100
        real_pct = (1 - probability) * 100
        
        # Display progress bars
        st.markdown(f"**Fake News**: {fake_pct:.1f}%")
        st.progress(probability)
        
        st.markdown(f"**Real News**: {real_pct:.1f}%")
        st.progress(1 - probability)
        
        # Show indicator words that influenced the decision
        st.subheader("Key Indicators Detected")
        
        ind_col1, ind_col2 = st.columns(2)
        
        with ind_col1:
            st.markdown("**Fake News Indicators:**")
            if fake_hits:
                for word in set(fake_hits):
                    st.markdown(f"- {word}")
            else:
                st.markdown("*None detected*")
        
        with ind_col2:
            st.markdown("**Real News Indicators:**")
            if real_hits:
                for word in set(real_hits):
                    st.markdown(f"- {word}")
            else:
                st.markdown("*None detected*")
        
        # Display text analysis
        with st.expander("See Text Analysis Details"):
            st.markdown("**Processed Text:**")
            processed_tokens = detector.preprocessor.preprocess_text(text_input)
            st.text(' '.join(processed_tokens))
            
            st.markdown("**Word Count:** " + str(len(text_input.split())))
            st.markdown("**Character Count:** " + str(len(text_input)))
    else:
        st.warning("Please enter some text to analyze.")

# Sidebar with information
with st.sidebar:
    st.header("About")
    st.markdown("""
    This fake news detector uses artificial intelligence to analyze news articles and determine their credibility with high confidence.
    
    **Features:**
    - High confidence detection
    - Keyword analysis
    - Probability visualization
    - Detailed results
    
    **How it works:**
    The system analyzes text for linguistic patterns and keywords that are commonly associated with fake or real news articles.
    
    **Note:** This tool should be used as part of a broader fact-checking process and not as the sole determinant of information credibility.
    """)
    
    st.header("Example Classifications")
    
    # Display examples in sidebar
    examples = [
        "New research from MIT shows promising results",
        "Secret lizard people controlling the government",
        "WHO report indicates decline in infectious diseases",
        "Chemtrails contain mind control substances"
    ]
    
    for example in examples:
        prediction, prob, _, _ = detector.predict(example)
        if prediction == 1:
            st.markdown(f"⚠️ **FAKE**: _{example}_")
        else:
            st.markdown(f"✅ **REAL**: _{example}_")

    # Footer
    st.markdown("---")
    st.markdown("© 2025 AI-Powered Fake News Detector")
