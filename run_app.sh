#!/bin/bash

# Quick start script for the Streamlit application

echo "🚀 Starting IMDB Sentiment Analysis App..."
echo ""

# Check if streamlit is installed
if ! command -v streamlit &> /dev/null
then
    echo "❌ Streamlit is not installed."
    echo "📦 Installing requirements..."
    pip install -r requirements.txt
fi

# Run the app
echo "✅ Starting application..."
streamlit run app.py

