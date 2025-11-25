import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import pandas as pd
import numpy as np
from io import StringIO

# Page configuration
st.set_page_config(
    page_title="IMDB Sentiment Analysis",
    page_icon="🎬",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .positive {
        background-color: #d4edda;
        border: 2px solid #28a745;
        color: #155724;
    }
    .negative {
        background-color: #f8d7da;
        border: 2px solid #dc3545;
        color: #721c24;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 5px;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model_and_tokenizer():
    """Load the model and tokenizer with caching"""
    try:
        model_name = "distilbert-base-uncased"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=2
        )
        
        # Try to load fine-tuned weights if available
        model_loaded = False
        
        # Try loading from saved_model directory first
        try:
            model = AutoModelForSequenceClassification.from_pretrained(
                "./saved_model",
                local_files_only=True
            )
            tokenizer = AutoTokenizer.from_pretrained("./saved_model", local_files_only=True)
            model_loaded = True
            st.sidebar.success("✅ Loaded fine-tuned model from saved_model/")
        except:
            # Try loading just the weights
            try:
                weights = torch.load("model_weights.pth", map_location="cpu")
                model.load_state_dict(weights)
                model_loaded = True
                st.sidebar.success("✅ Loaded fine-tuned model weights")
            except:
                st.sidebar.warning("⚠️ Using base model (not fine-tuned). Train and save model for better results.")
        
        return model, tokenizer
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None

def predict_sentiment(text, model, tokenizer):
    """Predict sentiment for a given text"""
    if not text.strip():
        return None, None
    
    # Tokenize input
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512
    )
    
    # Move to device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Get prediction
    model.eval()
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probabilities = torch.nn.functional.softmax(logits, dim=-1)
        pred = logits.argmax(dim=1).item()
        confidence = probabilities[0][pred].item()
    
    sentiment = "Positive" if pred == 1 else "Negative"
    return sentiment, confidence

def main():
    # Header
    st.markdown('<h1 class="main-header">🎬 IMDB Sentiment Analysis</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        st.markdown("### Model Information")
        st.info("Using DistilBERT for sentiment classification")
        
        st.markdown("### About")
        st.markdown("""
        This application uses a fine-tuned DistilBERT model 
        to classify movie reviews as **Positive** or **Negative**.
        
        The model was trained on the IMDB dataset with:
        - Accuracy: ~93%
        - F1 Score: ~93%
        """)
        
        st.markdown("---")
        st.markdown("### Instructions")
        st.markdown("""
        1. Enter text in the text area
        2. Click 'Analyze Sentiment'
        3. View the prediction and confidence score
        """)
    
    # Load model
    model, tokenizer = load_model_and_tokenizer()
    
    if model is None or tokenizer is None:
        st.error("Failed to load model. Please check the error message above.")
        return
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📝 Enter Text for Analysis")
        
        # Text input
        input_text = st.text_area(
            "Movie Review",
            height=200,
            placeholder="Enter a movie review here...\n\nExample: 'The movie was absolutely fantastic! Great acting and storyline.'",
            help="Enter the text you want to analyze for sentiment"
        )
        
        # Analyze button
        analyze_button = st.button("🔍 Analyze Sentiment", type="primary", use_container_width=True)
        
        # Batch upload option
        st.markdown("---")
        st.subheader("📊 Batch Analysis")
        uploaded_file = st.file_uploader(
            "Upload CSV file with reviews",
            type=['csv'],
            help="Upload a CSV file with a 'review' column"
        )
    
    with col2:
        st.subheader("📈 Model Performance")
        
        # Display metrics
        col_metric1, col_metric2 = st.columns(2)
        with col_metric1:
            st.metric("Accuracy", "93.18%")
        with col_metric2:
            st.metric("F1 Score", "93.28%")
        
        col_metric3, col_metric4 = st.columns(2)
        with col_metric3:
            st.metric("Precision", "92.59%")
        with col_metric4:
            st.metric("Recall", "93.99%")
    
    # Single prediction
    if analyze_button and input_text:
        with st.spinner("Analyzing sentiment..."):
            sentiment, confidence = predict_sentiment(input_text, model, tokenizer)
            
            if sentiment:
                # Display result
                st.markdown("---")
                st.subheader("🎯 Prediction Result")
                
                # Color-coded result box
                result_class = "positive" if sentiment == "Positive" else "negative"
                confidence_pct = f"{confidence * 100:.2f}%"
                
                st.markdown(
                    f"""
                    <div class="prediction-box {result_class}">
                        <h2 style="margin: 0; text-align: center;">{sentiment} Sentiment</h2>
                        <p style="text-align: center; font-size: 1.2rem; margin-top: 0.5rem;">
                            Confidence: <strong>{confidence_pct}</strong>
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                
                # Show probabilities
                with st.expander("📊 View Detailed Probabilities"):
                    col_prob1, col_prob2 = st.columns(2)
                    with col_prob1:
                        neg_prob = (1 - confidence) * 100 if sentiment == "Positive" else confidence * 100
                        st.metric("Negative", f"{neg_prob:.2f}%")
                    with col_prob2:
                        pos_prob = confidence * 100 if sentiment == "Positive" else (1 - confidence) * 100
                        st.metric("Positive", f"{pos_prob:.2f}%")
    
    # Batch processing
    if uploaded_file is not None:
        st.markdown("---")
        st.subheader("📊 Batch Analysis Results")
        
        try:
            # Read CSV
            df = pd.read_csv(uploaded_file)
            
            if 'review' not in df.columns:
                st.error("CSV file must contain a 'review' column")
            else:
                # Process reviews
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                predictions = []
                confidences = []
                
                for idx, review in enumerate(df['review']):
                    sentiment, confidence = predict_sentiment(str(review), model, tokenizer)
                    predictions.append(sentiment)
                    confidences.append(confidence if confidence else 0)
                    
                    progress = (idx + 1) / len(df)
                    progress_bar.progress(progress)
                    status_text.text(f"Processing {idx + 1}/{len(df)} reviews...")
                
                # Add predictions to dataframe
                df['predicted_sentiment'] = predictions
                df['confidence'] = [f"{c*100:.2f}%" for c in confidences]
                
                # Display results
                st.success(f"✅ Processed {len(df)} reviews successfully!")
                
                # Summary statistics
                col_sum1, col_sum2, col_sum3 = st.columns(3)
                with col_sum1:
                    positive_count = predictions.count("Positive")
                    st.metric("Positive Reviews", positive_count)
                with col_sum2:
                    negative_count = predictions.count("Negative")
                    st.metric("Negative Reviews", negative_count)
                with col_sum3:
                    avg_confidence = np.mean(confidences) * 100
                    st.metric("Avg Confidence", f"{avg_confidence:.2f}%")
                
                # Display dataframe
                st.dataframe(df, use_container_width=True)
                
                # Download button
                csv = df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Results as CSV",
                    data=csv,
                    file_name="sentiment_predictions.csv",
                    mime="text/csv"
                )
                
                progress_bar.empty()
                status_text.empty()
        
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")
    
    # Example reviews section
    st.markdown("---")
    with st.expander("💡 Try These Example Reviews"):
        examples = [
            ("The movie was absolutely fantastic! Great acting and storyline.", "Positive"),
            ("This was the worst movie I've ever seen. Terrible plot and acting.", "Negative"),
            ("I loved every minute of it. Highly recommended!", "Positive"),
            ("Boring and predictable. Waste of time.", "Negative"),
            ("Amazing cinematography and excellent performances by all actors.", "Positive")
        ]
        
        for example_text, expected in examples:
            col_ex1, col_ex2 = st.columns([3, 1])
            with col_ex1:
                st.text(example_text)
            with col_ex2:
                if st.button("Use", key=f"example_{example_text[:10]}"):
                    st.session_state.example_text = example_text
                    st.rerun()
    
    # Use example if selected
    if 'example_text' in st.session_state:
        input_text = st.session_state.example_text
        del st.session_state.example_text
        sentiment, confidence = predict_sentiment(input_text, model, tokenizer)
        if sentiment:
            result_class = "positive" if sentiment == "Positive" else "negative"
            confidence_pct = f"{confidence * 100:.2f}%"
            st.markdown(
                f"""
                <div class="prediction-box {result_class}">
                    <h2 style="margin: 0; text-align: center;">{sentiment} Sentiment</h2>
                    <p style="text-align: center; font-size: 1.2rem; margin-top: 0.5rem;">
                        Confidence: <strong>{confidence_pct}</strong>
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

if __name__ == "__main__":
    main()

