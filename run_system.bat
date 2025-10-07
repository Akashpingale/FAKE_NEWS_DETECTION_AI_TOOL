@echo off
echo ===================================
echo Fake News Detector - Setup Script
echo ===================================

echo Installing dependencies...
python -m pip install --upgrade pip
pip install numpy==1.21.6
pip install pandas==1.3.5
pip install scikit-learn==1.0.2
pip install nltk==3.8.1
pip install streamlit==1.24.0
pip install joblib

echo Downloading NLTK data...
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"

echo Creating sample dataset...
python -c "import pandas as pd; import os; data = {'text': ['Scientists discover new treatment for cancer.', 'Breaking: Celebrity gives birth to alien baby.', 'New research shows exercise improves health.', '5G towers are mind control devices.', 'Leaders agree on climate initiatives.', 'One weird trick cures all diseases.', 'Mediterranean diet good for heart health.', 'Mind-control chemicals in tap water.', 'New policy aims to improve literacy.', 'Global elite controlling world events.'], 'label': [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]}; os.makedirs('data', exist_ok=True); pd.DataFrame(data).to_csv('data/sample_dataset.csv', index=False)"

echo Training model...
python -c "import pandas as pd; import os; import joblib; from src.preprocessor import TextPreprocessor; from src.model import FakeNewsDetector; df = pd.read_csv('data/sample_dataset.csv'); preprocessor = TextPreprocessor(); detector = FakeNewsDetector(); processed_texts = preprocessor.prepare_features(df['text'].tolist()); results = detector.train(processed_texts, df['label'].tolist()); os.makedirs('models', exist_ok=True); detector.save_model('models/fake_news_model.joblib', 'models/vectorizer.joblib'); print('Model trained successfully!')"

echo Starting the application...
python -m streamlit run app.py

echo ===================================
echo All done!
echo ===================================
pause
