import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import os

# --- Configuration ---
dataset_path = "dataset/composition" 
model_path = "models/composition_model.h5"
img_size = 224
batch_size = 32

print("Loading Validation Dataset...")

# FIX: Removed shuffle=False so the 80/20 split mixes 'good' and 'poor' folders evenly!
val_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(img_size, img_size),
    batch_size=batch_size,
    label_mode='categorical'
)

class_names = val_ds.class_names
print(f"Testing on classes: {class_names}")

print("\nLoading trained model... (This might take a moment)")
try:
    model = tf.keras.models.load_model(model_path)
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

print("Running AI predictions on unseen validation data...")

y_true = []
y_pred = []

# BULLETPROOF PREDICTION METHOD: 
# Extract labels and predict on the exact same batch simultaneously.
# This guarantees 100% alignment even if Keras shuffles the data internally.
for images, labels in val_ds:
    # Predict on the current batch of images
    preds = model.predict(images, verbose=0)
    y_pred.extend(np.argmax(preds, axis=1))
    
    # Extract the true labels for this exact same batch
    y_true.extend(np.argmax(labels.numpy(), axis=1))

y_true = np.array(y_true)
y_pred = np.array(y_pred)

# ==========================================
# 1. TEXT METRICS: CLASSIFICATION REPORT
# ==========================================
print("\n" + "="*50)
print(" FINAL RESEARCH METRICS ")
print("="*50)
report = classification_report(y_true, y_pred, target_names=class_names)
print(report)

# Save the text report so you can easily copy/paste it into your paper
with open("research_metrics_report.txt", "w") as f:
    f.write("--- Composition Model Final Metrics ---\n\n")
    f.write(report)
print("\n[SUCCESS] Saved text metrics to 'research_metrics_report.txt'")

# ==========================================
# 2. VISUAL METRICS: CONFUSION MATRIX
# ==========================================
print("Generating Confusion Matrix Chart...")
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8, 6))
# Using a professional 'Blues' color map for academic papers
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_names, yticklabels=class_names,
            annot_kws={"size": 14, "weight": "bold"}) 

plt.title('Binary Composition Model - Confusion Matrix', fontsize=16, pad=15)
plt.ylabel('Actual True Label (Ground Truth)', fontsize=12)
plt.xlabel('AI Predicted Label', fontsize=12)
plt.tight_layout()

# Save as a high-resolution PNG for your Word Doc/LaTeX file
plt.savefig('binary_confusion_matrix.png', dpi=300)
print("[SUCCESS] Saved Confusion Matrix image to 'binary_confusion_matrix.png'")