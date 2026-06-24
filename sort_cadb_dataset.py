import os
import shutil
import json

# --- 1. Configuration ---
source_image_dir = r"A:\CADB_Dataset\images" 
elements_file = r"A:\CADB_Dataset\composition_elements.json"
scores_file = r"A:\CADB_Dataset\composition_scores.json"
output_base_dir = "dataset/composition"

# --- 2. All 14 CADB Categories (Ordered by Priority) ---
# Complex and specific rules are at the top. 
# Generic rules (like horizontal/vertical) are at the bottom.
categories_priority = [
    "golden_ratio",
    "rule_of_thirds",
    "symmetric",
    "vanishing_point",
    "radial",
    "diagonal",
    "triangle",
    "curved",
    "pattern",
    "fill_the_frame",
    "center",
    "horizontal",
    "vertical",
    "none"
]

# Mapping the raw JSON tags to clean folder names
target_folders = {
    "none": "00_Poor_Framing",
    "golden_ratio": "01_Golden_Ratio",
    "rule_of_thirds": "02_Rule_Of_Thirds",
    "symmetric": "03_Symmetry",
    "vanishing_point": "04_Vanishing_Point",
    "radial": "05_Radial",
    "diagonal": "06_Diagonal",
    "triangle": "07_Triangle",
    "curved": "08_Curved",
    "pattern": "09_Pattern",
    "fill_the_frame": "10_Fill_The_Frame",
    "center": "11_Center",
    "horizontal": "12_Horizontal",
    "vertical": "13_Vertical"
}

# Create all 14 folders
for folder_name in target_folders.values():
    os.makedirs(os.path.join(output_base_dir, folder_name), exist_ok=True)

print("Loading labels and human scores...")

success_count = 0
poor_count = 0

# --- 3. Parse JSON Files ---
try:
    with open(elements_file, 'r') as f:
        elements_data = json.load(f)
    with open(scores_file, 'r') as f:
        scores_data = json.load(f)
except FileNotFoundError as e:
    print(f"\n[ERROR] Missing file: {e}")
    exit()

print("Sorting all images into 14 distinct training folders...")

# Create a dictionary to track how many images go into each folder
stats = {folder: 0 for folder in target_folders.values()}

for img_filename, composition_elements in elements_data.items():
    
    target_folder = None
    
    # 1. Grab the aesthetic score
    img_info = scores_data.get(img_filename, {})
    mean_score = img_info.get("mean", 3.0)
    
    # 2. Check for objectively bad photos first
    if mean_score < 2.6 or "none" in composition_elements:
        target_folder = target_folders["none"]
        poor_count += 1
    else:
        # 3. Find the highest priority rule this image belongs to
        for rule in categories_priority:
            if rule in composition_elements:
                target_folder = target_folders[rule]
                break # Stop searching once we find the highest priority match
                
    # 4. Copy the image
    if target_folder:
        original_img_path = os.path.join(source_image_dir, img_filename)
        new_img_path = os.path.join(output_base_dir, target_folder, img_filename)
        
        if os.path.exists(original_img_path):
            shutil.copy(original_img_path, new_img_path)
            success_count += 1
            stats[target_folder] += 1

print("\n--- Sorting Complete ---")
print(f"Total successfully copied: {success_count} images.")
print("\nFolder Breakdown:")
for folder, count in stats.items():
    print(f" - {folder}: {count} images")