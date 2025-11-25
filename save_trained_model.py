"""
Add this code to your notebook after training to save the model for the Streamlit app.
Copy and paste this into a new cell in your notebook after trainer.train()
"""

# Save the trained model weights
import torch

# Save model state dict
torch.save(trainer.model.state_dict(), "model_weights.pth")
print("✅ Model weights saved to model_weights.pth")

# Optionally, save the full model and tokenizer
trainer.model.save_pretrained("./saved_model")
tokenizer.save_pretrained("./saved_model")
print("✅ Full model and tokenizer saved to ./saved_model")

# You can also save just the classifier weights if needed
# torch.save({
#     'classifier.weight': trainer.model.classifier.weight,
#     'classifier.bias': trainer.model.classifier.bias,
#     'pre_classifier.weight': trainer.model.pre_classifier.weight,
#     'pre_classifier.bias': trainer.model.pre_classifier.bias,
# }, "classifier_weights.pth")

