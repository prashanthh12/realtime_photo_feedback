import cv2
import numpy as np
import tensorflow as tf
import joblib
import os

# Suppress TensorFlow logging spam
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

print("Loading AI Models... This might take a moment.")
# Load all three models
try:
    composition_model = tf.keras.models.load_model("models/composition_model.h5")
    exposure_model = joblib.load("models/exposure_model.pkl")
    blur_model = joblib.load("models/blur_model.pkl")
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    print("All models loaded successfully!")
except Exception as e:
    print(f"Error loading models: {e}")
    exit()

# ==========================================
# 1. EXPOSURE PIPELINE (61 Features)
# ==========================================
def extract_exposure_features(frame):
    img = cv2.resize(frame, (150, 150))
    
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel = lab[:, :, 0] 
    
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v_channel = hsv[:, :, 2]
    
    features = [
        np.mean(l_channel), np.std(l_channel), 
        np.mean(v_channel), np.std(v_channel),
        np.sum(l_channel < 20) / l_channel.size, 
        np.sum(l_channel > 235) / l_channel.size, 
        np.percentile(l_channel, 10), 
        np.percentile(l_channel, 25), 
        np.percentile(l_channel, 50), 
        np.percentile(l_channel, 75), 
        np.percentile(l_channel, 90)
    ]
    
    hist = cv2.calcHist([l_channel], [0], None, [32], [0, 256])
    features.extend(cv2.normalize(hist, hist).flatten())
    
    h, w = l_channel.shape
    grid_h, grid_w = h // 3, w // 3
    for i in range(3):
        for j in range(3):
            cell = l_channel[i*grid_h : (i+1)*grid_h, j*grid_w : (j+1)*grid_w]
            features.extend([np.mean(cell), np.std(cell)])
            
    return features

def detect_exposure(frame):
    features = extract_exposure_features(frame)
    pred = exposure_model.predict([features])[0]
    return f"Lighting: {pred}"

# ==========================================
# 2. BLUR PIPELINE (5 Features)
# ==========================================
def extract_blur_features(frame):
    img = cv2.resize(frame, (150, 150))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    lap_var = laplacian.var()
    lap_max = np.max(laplacian)
    
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobelx_var = sobelx.var()
    sobely_var = sobely.var()
    
    edges = cv2.Canny(gray, 100, 200)
    edge_density = np.sum(edges > 0) / edges.size
    
    return [lap_var, lap_max, sobelx_var, sobely_var, edge_density]

def detect_blur(frame):
    features = extract_blur_features(frame)
    pred = blur_model.predict([features])[0]
    return f"Focus: {pred}"

# ==========================================
# 3. COMPOSITION PIPELINE (Deep Learning)
# ==========================================
def check_composition(frame):
    # Environmental Check: Is the lens covered?
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if np.mean(gray) < 15:
        return "Framing: Lens Covered / Too Dark (0/100)", False, 0

    img = cv2.resize(frame, (224, 224))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Strict Inference Mode for high speed
    img = np.array(img, dtype=np.float32)
    img = np.expand_dims(img, axis=0)
    preds = composition_model(img, training=False).numpy()
    
    # Index 0 is 'good_framing'
    good_score = int(preds[0][0] * 100)
    
    if good_score >= 85:
        return f"PERFECT FRAMING! ({good_score}/100)", True, good_score
    elif good_score >= 60:
        return f"Framing: Acceptable ({good_score}/100)", False, good_score
    else:
        return f"Framing: Needs Adjustment ({good_score}/100)", False, good_score

# ==========================================
# 4. SMART GUIDANCE (Cinematic Rules)
# ==========================================
def get_framing_suggestion(frame, faces):
    h, w = frame.shape[:2]
    top_left = (w // 3, h // 3)
    top_right = (2 * w // 3, h // 3)

    if len(faces) > 0:
        faces = sorted(faces, key=lambda x: x[2]*x[3], reverse=True)
        x, y, fw, fh = faces[0]
        
        face_center_x = x + (fw // 2)
        face_center_y = y + (fh // 2)
        
        headroom = y
        ideal_headroom_min = int(h * 0.05)
        ideal_headroom_max = int(h * 0.18)
        
        if headroom < ideal_headroom_min:
            return "Guidance: Tilt UP (Fix tight headroom)"
        elif headroom > ideal_headroom_max and face_center_y > (h // 2):
            return "Guidance: Tilt DOWN (Too much headroom)"

        dist_to_tl = (face_center_x - top_left[0])**2 + (face_center_y - top_left[1])**2
        dist_to_tr = (face_center_x - top_right[0])**2 + (face_center_y - top_right[1])**2
        target_x, target_y = top_left if dist_to_tl < dist_to_tr else top_right
        
        suggestions = []
        tolerance_x, tolerance_y = w * 0.08, h * 0.08

        if abs(face_center_x - target_x) > tolerance_x:
            suggestions.append("Pan RIGHT" if face_center_x < target_x else "Pan LEFT")
        if abs(face_center_y - target_y) > tolerance_y:
            suggestions.append("Tilt DOWN" if face_center_y < target_y else "Tilt UP")
                
        if not suggestions:
            return "Guidance: Perfect Subject Alignment!"
        return "Guidance: " + " & ".join(suggestions)
            
    else:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 100, 200)
        y_coords, x_coords = np.where(edges > 0)
        
        if len(x_coords) > 0:
            mass_x = np.mean(x_coords)
            if mass_x < w * 0.40: return "Guidance: Pan LEFT to balance scene"
            elif mass_x > w * 0.60: return "Guidance: Pan RIGHT to balance scene"
            else: return "Guidance: Landscape is balanced"
                
        return "Guidance: Look for a subject"

# ==========================================
# 5. MAIN CAMERA LOOP
# ==========================================
def main():
    cap = cv2.VideoCapture(0)
    print("Camera started. Press 'Q' to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        # Get AI Predictions
        comp_msg, is_perfect, score = check_composition(frame)
        exp_msg = detect_exposure(frame)
        blur_msg = detect_blur(frame)

        # Detect Faces & Get Guidance
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        suggestion_msg = get_framing_suggestion(frame, faces)

        # --- DRAW UI OVERLAY ---
        h, w = frame.shape[:2]
        
        # Draw Rule of Thirds Grid
        cv2.line(frame, (w // 3, 0), (w // 3, h), (255, 255, 255), 1)
        cv2.line(frame, (2 * w // 3, 0), (2 * w // 3, h), (255, 255, 255), 1)
        cv2.line(frame, (0, h // 3), (w, h // 3), (255, 255, 255), 1)
        cv2.line(frame, (0, 2 * h // 3), (w, 2 * h // 3), (255, 255, 255), 1)

        # Draw Face Boxes
        for (x, y, fw, fh) in faces:
            cv2.rectangle(frame, (x, y), (x+fw, y+fh), (255, 0, 0), 2)

        # Overlay Text Background Box
        cv2.rectangle(frame, (10, 10), (500, 160), (0, 0, 0), -1)

        # Text Colors
        comp_color = (0, 255, 0) if is_perfect else (0, 255, 255) if score >= 60 else (0, 0, 255)
        exp_color = (0, 255, 0) if "good" in exp_msg.lower() else (0, 0, 255)
        blur_color = (0, 255, 0) if "sharp" in blur_msg.lower() else (0, 0, 255)

        # Render Text
        cv2.putText(frame, comp_msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, comp_color, 2)
        cv2.putText(frame, exp_msg, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, exp_color, 2)
        cv2.putText(frame, blur_msg, (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, blur_color, 2)
        cv2.putText(frame, suggestion_msg, (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Show Output
        cv2.imshow('Real-Time Photography Assistant', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()