@echo off
echo ===============================================
echo Enhanced Fake News Detector - Launching Web UI
echo ===============================================

echo Starting Streamlit server...
start "" http://localhost:8501
streamlit run enhanced_app.py

pause
