import cv2
import os
import numpy as np

# --- Configuration ---
# Point this to the folder containing your perfectly lit images
input_dir = "dataset/exposure/Normal" 
# Point this to the folder where you want to save the overexposed ones
output_dir = "dataset/exposure/OverExposed"

os.makedirs(output_dir, exist_ok=True)

# --- Gamma Correction Math ---
def adjust_gamma(image, gamma=1.0):
    # Build a lookup table mapping the pixel values [0, 255] to their adjusted gamma values
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    # Apply the lookup table to the image
    return cv2.LUT(image, table)

print(f"Reading good images from: {input_dir}")
print("Generating automatic overexposed images...")

generated_count = 0

for img_name in os.listdir(input_dir):
    img_path = os.path.join(input_dir, img_name)
    img = cv2.imread(img_path)
    
    if img is None:
        continue

    # Generate an OVEREXPOSED image
    # A gamma of 0.4 mathematically blows out the highlights to pure white
    over_img = adjust_gamma(img, gamma=0.4)
    
    # Save the new ruined image
    save_path = os.path.join(output_dir, f"synthetic_over_{generated_count}.jpg")
    cv2.imwrite(save_path, over_img)
    generated_count += 1

print(f"Success! Generated {generated_count} Overexposed images and saved them to {output_dir}.")