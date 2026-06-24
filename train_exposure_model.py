import cv2
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# --- Configuration ---
dataset_path = "dataset/exposure" 
model_save_path = "models/exposure_model.pkl"
os.makedirs("models", exist_ok=True)

# ---------- UPGRADED 61-FEATURE EXTRACTION ----------
def extract_exposure_features(image_path):
    frame = cv2.imread(image_path)
    if frame is None:
        return None
        
    img = cv2.resize(frame, (150, 150))
    
    # Extract both LAB (Luminance) and HSV (Value/Brightness)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel = lab[:, :, 0] 
    
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v_channel = hsv[:, :, 2]
    
    # 1. Advanced Global statistics (11 features)
    features = [
        np.mean(l_channel), np.std(l_channel), 
        np.mean(v_channel), np.std(v_channel), # New: HSV Brightness
        np.sum(l_channel < 20) / l_channel.size, 
        np.sum(l_channel > 235) / l_channel.size, 
        np.percentile(l_channel, 10), 
        np.percentile(l_channel, 25), # New: Lower Quartile
        np.percentile(l_channel, 50), 
        np.percentile(l_channel, 75), # New: Upper Quartile
        np.percentile(l_channel, 90)
    ]
    
    # 2. High-Resolution Histogram (32 features)
    hist = cv2.calcHist([l_channel], [0], None, [32], [0, 256])
    features.extend(cv2.normalize(hist, hist).flatten())
    
    # 3. 3x3 Grid Analysis (18 features)
    h, w = l_channel.shape
    grid_h, grid_w = h // 3, w // 3
    for i in range(3):
        for j in range(3):
            cell = l_channel[i*grid_h : (i+1)*grid_h, j*grid_w : (j+1)*grid_w]
            features.extend([np.mean(cell), np.std(cell)])
            
    return features

# ---------- DATA LOADING ----------
print("Scanning dataset and extracting 61 advanced features per image...")
X = []
y = []
class_names = []

for class_folder in sorted(os.listdir(dataset_path)):
    folder_path = os.path.join(dataset_path, class_folder)
    if os.path.isdir(folder_path):
        class_names.append(class_folder)
        print(f"Processing folder: {class_folder}")
        
        for file in os.listdir(folder_path):
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(folder_path, file)
                features = extract_exposure_features(img_path)
                if features is not None:
                    X.append(features)
                    y.append(class_folder)

X = np.array(X)
y = np.array(y)
print(f"\nSuccessfully extracted {X.shape[1]} features from {len(X)} images.")

# ---------- TRAINING & SPLITTING ----------
print("\nSplitting data into 80% Training and 20% Validation...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("Training Heavyweight Random Forest Classifier (500 Trees)...")
# UPGRADED ALGORITHM: More trees, depth control to prevent overfitting, and parallel processing
model = RandomForestClassifier(
    n_estimators=500, 
    max_depth=25,
    min_samples_split=5,
    class_weight="balanced_subsample", 
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

# ---------- EVALUATION & CHARTS ----------
print("\nRunning AI predictions on unseen validation data...")
y_pred = model.predict(X_test)

print("\n" + "="*50)
print(" EXPOSURE MODEL FINAL METRICS ")
print("="*50)
acc = accuracy_score(y_test, y_pred)
print(f"Overall Validation Accuracy: {acc * 100:.2f}%\n")

report = classification_report(y_test, y_pred, target_names=class_names)
print(report)

with open("exposure_metrics_report.txt", "w") as f:
    f.write("--- Exposure Model Final Metrics ---\n\n")
    f.write(f"Overall Accuracy: {acc * 100:.2f}%\n\n")
    f.write(report)

print("Generating Confusion Matrix Chart...")
cm = confusion_matrix(y_test, y_pred, labels=class_names)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', 
            xticklabels=class_names, yticklabels=class_names,
            annot_kws={"size": 14, "weight": "bold"}) 
plt.title('Exposure Model - Confusion Matrix', fontsize=16, pad=15)
plt.ylabel('Actual True Label', fontsize=12)
plt.xlabel('AI Predicted Label', fontsize=12)
plt.tight_layout()
plt.savefig('exposure_confusion_matrix.png', dpi=300)
print("[SUCCESS] Saved new Confusion Matrix image!")

joblib.dump(model, model_save_path)
print(f"\n[SUCCESS] Highly accurate model saved to {model_save_path}!")