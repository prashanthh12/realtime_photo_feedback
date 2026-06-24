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
dataset_path = "dataset/blur"  # Make sure this points to your blur dataset folders
model_save_path = "models/blur_model.pkl"
os.makedirs("models", exist_ok=True)

# ---------- ADVANCED BLUR FEATURE EXTRACTION ----------
def extract_blur_features(image_path):
    frame = cv2.imread(image_path)
    if frame is None:
        return None
        
    # Resize for consistent math
    img = cv2.resize(frame, (150, 150))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 1. Laplacian Variance (The absolute standard for checking if an image is in focus)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    lap_var = laplacian.var()
    lap_max = np.max(laplacian)
    
    # 2. Sobel Edge Variance (Checks for sharp horizontal and vertical lines)
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobelx_var = sobelx.var()
    sobely_var = sobely.var()
    
    # 3. Canny Edge Density (How many sharp edges actually exist in the photo)
    edges = cv2.Canny(gray, 100, 200)
    edge_density = np.sum(edges > 0) / edges.size
    
    # Return exactly 5 highly-targeted focus features
    return [lap_var, lap_max, sobelx_var, sobely_var, edge_density]

# ---------- DATA LOADING ----------
print("Scanning dataset and extracting mathematical focus features per image...")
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
                features = extract_blur_features(img_path)
                if features is not None:
                    X.append(features)
                    y.append(class_folder)

X = np.array(X)
y = np.array(y)
print(f"\nSuccessfully extracted features from {len(X)} images.")

# ---------- TRAINING & SPLITTING ----------
print("\nSplitting data into 80% Training and 20% Validation...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("Training Blur Detection AI (Random Forest)...")
model = RandomForestClassifier(
    n_estimators=300, 
    max_depth=20,
    class_weight="balanced", 
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

# ---------- EVALUATION & CHARTS ----------
print("\nRunning AI predictions on unseen validation data...")
y_pred = model.predict(X_test)

print("\n" + "="*50)
print(" BLUR MODEL FINAL METRICS ")
print("="*50)
acc = accuracy_score(y_test, y_pred)
print(f"Overall Validation Accuracy: {acc * 100:.2f}%\n")

report = classification_report(y_test, y_pred, target_names=class_names)
print(report)

# Save the text report
with open("blur_metrics_report.txt", "w") as f:
    f.write("--- Blur Model Final Metrics ---\n\n")
    f.write(f"Overall Accuracy: {acc * 100:.2f}%\n\n")
    f.write(report)

# Generate Confusion Matrix Chart
print("Generating Confusion Matrix Chart...")
cm = confusion_matrix(y_test, y_pred, labels=class_names)
plt.figure(figsize=(8, 6))

# Using 'Greens' color map so your thesis has Blue, Orange, and Green charts!
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', 
            xticklabels=class_names, yticklabels=class_names,
            annot_kws={"size": 14, "weight": "bold"}) 

plt.title('Blur Model - Confusion Matrix', fontsize=16, pad=15)
plt.ylabel('Actual True Label (Ground Truth)', fontsize=12)
plt.xlabel('AI Predicted Label', fontsize=12)
plt.tight_layout()
plt.savefig('blur_confusion_matrix.png', dpi=300)
print("[SUCCESS] Saved Confusion Matrix image to 'blur_confusion_matrix.png'")

# ---------- SAVE MODEL ----------
joblib.dump(model, model_save_path)
print(f"\n[SUCCESS] Model successfully saved to {model_save_path}!")