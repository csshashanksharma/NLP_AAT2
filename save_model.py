"""
Script to save the trained model from the notebook.
Run this after training the model in the notebook.
"""
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Load the trained model (adjust path if needed)
model_name = "distilbert-base-uncased"
model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2
)

# If you have a trained model, load its weights here
# For example, if you saved it in the notebook:
# model.load_state_dict(torch.load("path_to_trained_model.pth"))

# Save model weights
torch.save(model.state_dict(), "model_weights.pth")
print("Model weights saved to model_weights.pth")

# Also save the full model and tokenizer for easier loading
model.save_pretrained("./saved_model")
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.save_pretrained("./saved_model")
print("Full model and tokenizer saved to ./saved_model")

