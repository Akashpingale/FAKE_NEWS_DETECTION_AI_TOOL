@echo off
echo ===================================
echo Fake News Detector - Launching Web UI
echo ===================================

echo Installing required packages...
pip install streamlit

echo Starting Streamlit server...
start "" http://localhost:8501
streamlit run streamlit_app.py

pause
