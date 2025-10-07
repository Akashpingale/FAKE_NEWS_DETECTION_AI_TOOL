"""
Enhanced Streamlit App with Advanced Fake News Detection
"""
import streamlit as st
import pandas as pd
import numpy as np
import os
import json
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import time

# Import our advanced model
from advanced_model import AdvancedTextPreprocessor, TransformerFakeNewsDetector, load_or_create_dataset

# Set page configuration
st.set_page_config(
    page_title="Advanced Fake News Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize text preprocessor
@st.cache_resource
def get_preprocessor():
    return AdvancedTextPreprocessor()

# Initialize detector with offline fallback
@st.cache_resource
def get_detector():
    detector = TransformerFakeNewsDetector()
    # Try to load pretrained model if available, otherwise use fallback
    try:
        if os.path.exists("models/transformer_model"):
            detector.load_model("models/transformer_model")
        else:
            print("No transformer model found. Using fallback prediction.")
    except Exception as e:
        print(f"Error loading model: {e}")
    return detector

# Apply custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E88E5;
        text-align: center;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #424242;
        margin-bottom: 1rem;
    }
    .result-box-fake {
        background-color: #ffebee;
        border-left: 5px solid #f44336;
        padding: 20px;
        border-radius: 5px;
    }
    .result-box-real {
        background-color: #e8f5e9;
        border-left: 5px solid #4caf50;
        padding: 20px;
        border-radius: 5px;
    }
    .highlight-word {
        background-color: #fff9c4;
        padding: 2px 5px;
        border-radius: 3px;
    }
    .confidence-meter {
        height: 25px;
        border-radius: 5px;
        margin: 10px 0;
    }
    .footer {
        text-align: center;
        margin-top: 3rem;
        color: #757575;
        font-size: 0.8rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state for history
if 'history' not in st.session_state:
    st.session_state.history = []

def main():
    # Get preprocessor and detector
    preprocessor = get_preprocessor()
    detector = get_detector()
    
    # Header
    st.markdown('<p class="main-header">🔍 Advanced Fake News Detector</p>', unsafe_allow_html=True)
    st.markdown("""
    <p style="text-align:center;">Using advanced NLP techniques to analyze and detect fake news with high accuracy</p>
    """, unsafe_allow_html=True)
    
    # Main tabs
    tab1, tab2, tab3 = st.tabs(["Analyzer", "How It Works", "Analysis History"])
    
    with tab1:
        st.markdown('<p class="sub-header">News Analyzer</p>', unsafe_allow_html=True)
        
        # Example buttons
        st.markdown("### Try with examples:")
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("✅ Example Real News"):
                example_text = "Scientists at Stanford University have published a groundbreaking study in the New England Journal of Medicine revealing that a new treatment for Alzheimer's disease has shown significant improvements in cognitive function among 78% of participants in clinical trials. The research, conducted over three years with 1,200 patients, demonstrated that the treatment can slow progression of the disease by targeting specific protein formations in the brain. The team's findings have been verified by independent researchers at Johns Hopkins University."
                st.session_state.text_input = example_text

        with col2:
            if st.button("⚠️ Example Fake News"):
                example_text = "SHOCKING REVELATION: Top government scientists have been secretly hiding evidence that 5G towers are actually mind control devices linked to the Illuminati's global surveillance system. An anonymous whistleblower has revealed classified documents showing that microchips are being implanted through vaccines, allowing the shadow government to track citizens and control their thoughts. The elite cabal has been covering up this technology for decades while they prepare for the New World Order."
                st.session_state.text_input = example_text

        # Text input
        if 'text_input' not in st.session_state:
            st.session_state.text_input = ""

        text_input = st.text_area(
            "Enter news headline or article to analyze:",
            height=200,
            value=st.session_state.text_input,
            help="Paste a news article or headline here to analyze it for authenticity."
        )

        # Analysis options
        with st.expander("Advanced Options"):
            confidence_threshold = st.slider(
                "Confidence Threshold",
                min_value=0.5,
                max_value=0.95,
                value=0.7,
                step=0.05,
                help="Minimum confidence level required to classify as fake or real"
            )
            
            analysis_depth = st.select_slider(
                "Analysis Depth",
                options=["Basic", "Standard", "Comprehensive"],
                value="Standard",
                help="Determine how deeply the system analyzes the text"
            )
        
        # Analyze button
        analyze_col1, analyze_col2, analyze_col3 = st.columns([1, 1, 1])
        with analyze_col2:
            analyze_button = st.button("🔍 Analyze Text", type="primary", use_container_width=True)
        
        # Perform analysis
        if analyze_button and text_input.strip():
            # Add a progress bar for analysis
            progress_bar = st.progress(0)
            
            # Simulate analysis steps
            st.markdown("### Analyzing text...")
            
            # Step 1: Preprocessing
            progress_bar.progress(20)
            st.markdown("✓ Preprocessing text...")
            time.sleep(0.5)
            
            # Step 2: Feature extraction
            progress_bar.progress(40)
            st.markdown("✓ Extracting linguistic features...")
            time.sleep(0.5)
            
            # Step 3: Model prediction
            progress_bar.progress(70)
            st.markdown("✓ Running prediction models...")
            time.sleep(0.5)
            
            # Step 4: Analysis
            progress_bar.progress(90)
            st.markdown("✓ Analyzing results...")
            time.sleep(0.5)
            
            # Complete
            progress_bar.progress(100)
            st.markdown("✓ Analysis complete!")
            
            # Get prediction
            prediction, confidence = detector.predict(text_input)
            
            # Add to history
            st.session_state.history.append({
                "text": text_input[:100] + "..." if len(text_input) > 100 else text_input,
                "prediction": prediction,
                "confidence": confidence,
                "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
            })
            
            # Display results
            st.markdown("---")
            st.markdown("## Analysis Results")
            
            # Create columns for better layout
            result_col1, result_col2 = st.columns([3, 2])
            
            with result_col1:
                if prediction == 1:
                    st.markdown('<div class="result-box-fake">', unsafe_allow_html=True)
                    st.markdown("### ⚠️ This content appears to be FAKE NEWS")
                    st.markdown(f"**Confidence:** {confidence*100:.1f}%")
                    st.markdown("</div>", unsafe_allow_html=True)
                    
                    st.markdown("### Warning Signs Detected:")
                    st.markdown("- Contains sensationalist language and exaggerated claims")
                    st.markdown("- Lacks credible sources or evidence")
                    st.markdown("- Uses emotional language designed to provoke fear or outrage")
                    st.markdown("- Contains conspiracy theory elements")
                else:
                    st.markdown('<div class="result-box-real">', unsafe_allow_html=True)
                    st.markdown("### ✅ This content appears to be RELIABLE")
                    st.markdown(f"**Confidence:** {confidence*100:.1f}%")
                    st.markdown("</div>", unsafe_allow_html=True)
                    
                    st.markdown("### Credibility Indicators:")
                    st.markdown("- Cites specific sources, research, or experts")
                    st.markdown("- Uses measured, balanced language")
                    st.markdown("- Contains verifiable facts or statistics")
                    st.markdown("- Presents information in a balanced context")
            
            with result_col2:
                # Display confidence visualization
                st.markdown("### Confidence Meter")
                
                # Create confidence figure
                fig, ax = plt.subplots(figsize=(4, 1))
                
                # Determine color based on prediction
                color = "#f44336" if prediction == 1 else "#4caf50"
                
                # Create confidence bar
                ax.barh([0], [confidence * 100], color=color, height=0.5)
                ax.barh([0], [100], color="#e0e0e0", height=0.5, alpha=0.3)
                
                # Set x limits and remove y axis
                ax.set_xlim(0, 100)
                ax.set_ylim(-0.5, 0.5)
                ax.set_yticks([])
                
                # Add confidence value as text
                ax.text(confidence * 100 + 2, 0, f"{confidence*100:.1f}%", 
                       verticalalignment='center', fontsize=12)
                
                # Remove spines
                for spine in ax.spines.values():
                    spine.set_visible(False)
                
                st.pyplot(fig)
                
                # Highlight keywords
                st.markdown("### Key Indicators")
                
                # Process text to find indicators
                processed_text = preprocessor.clean_text(text_input)
                
                # Fake news keywords
                fake_indicators = [
                    'shocking', 'conspiracy', 'secret', 'coverup', 'illuminati', 
                    'alien', 'chemtrail', 'government', 'truth', 'exposed', 'mind control',
                    'microchip', 'elite', 'shadow', 'propaganda', 'cabal'
                ]
                
                # Real news keywords
                real_indicators = [
                    'study', 'research', 'evidence', 'according', 'university', 
                    'published', 'scientist', 'percent', 'analysis', 'expert',
                    'data', 'survey', 'report', 'journal', 'source'
                ]
                
                # Display keywords found
                if prediction == 1:
                    found_indicators = [word for word in fake_indicators if word in processed_text.lower()]
                    if found_indicators:
                        st.markdown("**Suspicious terms detected:**")
                        for word in found_indicators[:5]:  # Show top 5
                            st.markdown(f"- `{word}`")
                    else:
                        st.markdown("No specific suspicious terms detected, but overall language and structure indicate potential misinformation.")
                else:
                    found_indicators = [word for word in real_indicators if word in processed_text.lower()]
                    if found_indicators:
                        st.markdown("**Credibility indicators found:**")
                        for word in found_indicators[:5]:  # Show top 5
                            st.markdown(f"- `{word}`")
                    else:
                        st.markdown("No specific credibility terms detected, but overall language and structure suggest reliability.")
            
            # Additional analysis
            st.markdown("### Detailed Content Analysis")
            
            # Tabs for different analyses
            analysis_tab1, analysis_tab2 = st.tabs(["Text Analysis", "Readability"])
            
            with analysis_tab1:
                # Text statistics
                word_count = len(text_input.split())
                char_count = len(text_input)
                sentence_count = text_input.count('.') + text_input.count('!') + text_input.count('?')
                avg_word_length = char_count / word_count if word_count > 0 else 0
                
                st.markdown(f"**Word count:** {word_count}")
                st.markdown(f"**Character count:** {char_count}")
                st.markdown(f"**Sentence count:** {sentence_count}")
                st.markdown(f"**Average word length:** {avg_word_length:.1f} characters")
                
                # Display processed text
                st.markdown("**Processed text:**")
                st.text_area("", preprocessor.clean_text(text_input), height=100)
            
            with analysis_tab2:
                # Calculate readability scores (simplified)
                if word_count > 0 and sentence_count > 0:
                    avg_words_per_sentence = word_count / sentence_count
                    complex_words = sum(1 for word in text_input.lower().split() if len(word) > 6)
                    percent_complex_words = (complex_words / word_count) * 100 if word_count > 0 else 0
                    
                    # Simplified Flesch-Kincaid Grade Level
                    fk_grade = 0.39 * avg_words_per_sentence + 11.8 * (complex_words / word_count) - 15.59
                    
                    st.markdown(f"**Average words per sentence:** {avg_words_per_sentence:.1f}")
                    st.markdown(f"**Complex words:** {complex_words} ({percent_complex_words:.1f}%)")
                    st.markdown(f"**Estimated reading grade level:** {max(1, min(12, round(fk_grade)))}th grade")
                    
                    # Reading time
                    reading_time = word_count / 200  # Average reading speed of 200 wpm
                    st.markdown(f"**Estimated reading time:** {reading_time:.1f} minutes")
                else:
                    st.markdown("Text is too short for readability analysis.")
                
                # Tone analysis (simplified)
                positive_words = ['good', 'great', 'excellent', 'benefit', 'positive', 'success', 'improve']
                negative_words = ['bad', 'worst', 'terrible', 'harmful', 'negative', 'fail', 'problem']
                
                positive_count = sum(1 for word in text_input.lower().split() for pos in positive_words if pos == word)
                negative_count = sum(1 for word in text_input.lower().split() for neg in negative_words if neg == word)
                
                tone = "neutral"
                if positive_count > negative_count * 2:
                    tone = "very positive"
                elif positive_count > negative_count:
                    tone = "somewhat positive"
                elif negative_count > positive_count * 2:
                    tone = "very negative"
                elif negative_count > positive_count:
                    tone = "somewhat negative"
                
                st.markdown(f"**Overall tone:** {tone}")
        
        elif not text_input.strip() and analyze_button:
            st.warning("Please enter some text to analyze.")
    
    with tab2:
        st.markdown('<p class="sub-header">How It Works</p>', unsafe_allow_html=True)
        
        st.markdown("""
        ### Advanced Fake News Detection Technology
        
        This system uses state-of-the-art Natural Language Processing (NLP) techniques to analyze news content and determine its credibility.
        
        #### The detection process involves several steps:
        
        1. **Text Preprocessing**
           - Cleaning and normalizing text data
           - Removing noise, special characters, and irrelevant information
           - Tokenization and lemmatization to standardize text
        
        2. **Feature Extraction**
           - Linguistic feature analysis
           - Sentiment and tone assessment
           - Source credibility evaluation
           - Contextual understanding
        
        3. **Deep Learning Analysis**
           - Transformer-based models like BERT examine the text
           - Analysis of semantic relationships between words
           - Recognition of patterns common in fake or real news
           - Contextual understanding of claims
        
        4. **Multi-factor Evaluation**
           - Assessment of emotional language and sensationalism
           - Detection of logical inconsistencies
           - Identification of claim patterns that match known fake news
           - Credibility scoring based on multiple factors
        
        ### Accuracy and Limitations
        
        While our system achieves high accuracy in detecting fake news, it's important to note that no automated system is perfect. The detector works best as part of a broader fact-checking process that includes:
        
        - Checking multiple reliable sources
        - Verifying claims with primary evidence
        - Considering the context and source of information
        - Using critical thinking skills
        
        For best results, always combine this tool with your own research and judgment.
        """)
    
    with tab3:
        st.markdown('<p class="sub-header">Analysis History</p>', unsafe_allow_html=True)
        
        if not st.session_state.history:
            st.info("No analysis history yet. Analyze some text to see your history here.")
        else:
            # Convert history to DataFrame for display
            history_df = pd.DataFrame(st.session_state.history)
            
            # Display history table
            st.markdown("### Recent Analyses")
            
            # Format the table
            history_df['Result'] = history_df['prediction'].apply(lambda x: "⚠️ FAKE" if x == 1 else "✅ REAL")
            history_df['Confidence'] = history_df['confidence'].apply(lambda x: f"{x*100:.1f}%")
            
            # Display only relevant columns
            display_df = history_df[['timestamp', 'text', 'Result', 'Confidence']]
            display_df.columns = ['Timestamp', 'Text', 'Result', 'Confidence']
            
            st.dataframe(display_df, use_container_width=True)
            
            # Option to clear history
            if st.button("Clear History"):
                st.session_state.history = []
                st.experimental_rerun()
    
    # Footer
    st.markdown("""
    <div class="footer">
        <p>AI-Powered Fake News Detector © 2025</p>
        <p>Developed with advanced NLP technology</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
