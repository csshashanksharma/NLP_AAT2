# IMDB Sentiment Analysis - Streamlit Application

A web application for sentiment analysis of movie reviews using a fine-tuned DistilBERT model.

## Features

- 🎯 **Single Text Analysis**: Analyze individual movie reviews
- 📊 **Batch Processing**: Upload CSV files for bulk sentiment analysis
- 📈 **Performance Metrics**: View model accuracy, precision, recall, and F1 score
- 🎨 **Beautiful UI**: Clean and intuitive interface with color-coded results
- ⚡ **Fast Predictions**: Optimized inference with model caching

## Installation

1. Install the required packages:
```bash
pip install -r requirements.txt
```

2. (Optional) Save your trained model from the notebook:
   
   After training in `NLP_AAT2.ipynb`, add this code to save the model:
   ```python
   # Save the trained model weights
   torch.save(trainer.model.state_dict(), "model_weights.pth")
   trainer.model.save_pretrained("./saved_model")
   tokenizer.save_pretrained("./saved_model")
   ```
   
   Or run the provided script:
   ```bash
   python save_model.py
   ```

## Usage

Run the Streamlit application:
```bash
streamlit run app.py
```

The application will open in your default web browser.

## How to Use

### Single Text Analysis
1. Enter a movie review in the text area
2. Click "Analyze Sentiment"
3. View the prediction (Positive/Negative) and confidence score

### Batch Analysis
1. Prepare a CSV file with a 'review' column
2. Click "Upload CSV file with reviews"
3. Select your CSV file
4. View results and download predictions

## Model Information

- **Model**: DistilBERT-base-uncased
- **Task**: Binary Sentiment Classification
- **Training Data**: IMDB Dataset (50,000 reviews)
- **Performance**:
  - Accuracy: 93.18%
  - Precision: 92.59%
  - Recall: 93.99%
  - F1 Score: 93.28%

## File Structure

```
NLP_AAT2/
├── app.py                 # Main Streamlit application
├── requirements.txt        # Python dependencies
├── save_model.py          # Script to save trained model
├── NLP_AAT2.ipynb         # Original Jupyter notebook
└── README.md              # This file
```

## Notes

- The app uses the base DistilBERT model by default
- To use a fine-tuned model, save your trained model weights as `model_weights.pth` in the same directory
- The model will automatically use GPU if available, otherwise CPU

## Requirements

- Python 3.8+
- Streamlit
- PyTorch
- Transformers
- Pandas
- NumPy

## License

This project is for educational purposes.

