@echo off
echo Starting IMDB Sentiment Analysis App...
echo.

REM Check if streamlit is installed
where streamlit >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo Streamlit is not installed.
    echo Installing requirements...
    pip install -r requirements.txt
)

REM Run the app
echo Starting application...
streamlit run app.py
pause

