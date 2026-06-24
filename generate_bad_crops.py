import cv2
import os
import random

# Ensure these match the exact spelling of your folders
good_dir = "dataset/composition/good_composition"
bad_dir = "dataset/composition/poor_framing"

os.makedirs(bad_dir, exist_ok=True)

print("Generating poorly framed images from good ones...")

generated_count = 0

for img_name in os.listdir(good_dir):
    img_path = os.path.join(good_dir, img_name)
    img = cv2.imread(img_path)
    
    if img is None:
        continue
        
    h, w = img.shape[:2]
    
    # Generate a random number to decide HOW to ruin the framing
    crop_style = random.randint(1, 3)
    
    try:
        if crop_style == 1:
            # Too much headroom (crop out the bottom 40%)
            bad_img = img[0:int(h*0.6), 0:w]
        elif crop_style == 2:
            # Subject cut off at the edge (crop out the left 40%)
            bad_img = img[0:h, int(w*0.4):w]
        else:
            # Uncomfortably close/tight crop on the top right corner
            bad_img = img[0:int(h*0.7), int(w*0.3):w]
            
        # Resize it back so it's a standard size for MobileNetV2
        bad_img = cv2.resize(bad_img, (224, 224))
        
        # Save it to the poor framing folder
        new_name = f"synthetic_bad_{generated_count}.jpg"
        cv2.imwrite(os.path.join(bad_dir, new_name), bad_img)
        generated_count += 1
        
    except Exception as e:
        continue

print(f"Success! Generated {generated_count} poorly framed images.")