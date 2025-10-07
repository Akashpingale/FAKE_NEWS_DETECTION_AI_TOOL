import streamlit as st
import pandas as pd
from src.preprocessor import TextPreprocessor
from src.model import FakeNewsDetector
import os

# Initialize preprocessor and model
preprocessor = TextPreprocessor()
detector = FakeNewsDetector()

# Set page config
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="🔍",
    layout="wide"
)

def load_model():
    """Load the trained model if available"""
    model_path = "models/fake_news_model.joblib"
    vectorizer_path = "models/vectorizer.joblib"
    if os.path.exists(model_path) and os.path.exists(vectorizer_path):
        detector.load_model(model_path, vectorizer_path)
        return True
    return False

# UI Components
st.title("🔍 AI-Powered Fake News Detector")
st.markdown("""
This application uses machine learning to detect potential fake news articles.
Simply paste the text of an article below to analyze it.
""")

# Text input
text_input = st.text_area("Enter the news article text:", height=200)

if st.button("Analyze"):
    if text_input.strip():
        # Check if model is loaded
        if not load_model():
            st.error("Error: No trained model found. Please train the model first.")
        else:
            # Preprocess input
            processed_text = preprocessor.preprocess_text(text_input)
            
            # Make prediction
            prediction, probability = detector.predict([processed_text])
            
            # Display results
            st.header("Analysis Results")
            
            # Create columns for better layout
            col1, col2 = st.columns(2)
            
            with col1:
                if prediction[0] == 1:
                    st.error("⚠️ This article may be FAKE NEWS")
                else:
                    st.success("✅ This article appears to be RELIABLE")
                    
            with col2:
                prob_fake = probability[0][1] * 100
                st.metric("Probability of being fake news", f"{prob_fake:.1f}%")
            
            # Display confidence bars
            st.subheader("Confidence Analysis")
            probs_df = pd.DataFrame({
                'Category': ['Reliable', 'Fake'],
                'Probability': [probability[0][0] * 100, probability[0][1] * 100]
            })
            st.bar_chart(probs_df.set_index('Category'))
            
            # Display preprocessing details
            with st.expander("See preprocessing details"):
                st.write("Original text length:", len(text_input))
                st.write("Processed text length:", len(processed_text))
                st.write("Processed text:", processed_text)
    else:
        st.warning("Please enter some text to analyze.")

# Sidebar information
with st.sidebar:
    st.header("About")
    st.markdown("""
    This fake news detector uses machine learning to analyze news articles and determine their credibility.
    
    **Features:**
    - Text preprocessing
    - ML-based classification
    - Probability analysis
    - Detailed results
    
    **Note:** This tool should be used as part of a broader fact-checking process.
    """)
    
    # Model information
    st.header("Model Information")
    if load_model():
        st.success("Model loaded successfully")
    else:
        st.warning("No trained model found")
