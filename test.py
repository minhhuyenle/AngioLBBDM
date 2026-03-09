# import os
# import cv2
# import shutil
# import numpy as np
# from PIL import Image
# from tqdm import tqdm

# def convert_to_green_channel(image_path):
#     """
#     Reads an image, converts it to a Green-only channel (using Value from HSV),
#     and returns the processed PIL image.
#     """
#     # Read image using PIL
#     pil_image = Image.open(image_path).convert('RGB')
#     img_array = np.array(pil_image)
    
#     # Convert RGB to HSV to extract intensity (Value channel)
#     # We use Value so we don't lose brightness if the original was red/blue
#     hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
#     v_channel = hsv[:, :, 2] # Channel 2 is Value (Brightness)
    
#     # Create a blank RGB image (same shape)
#     green_img = np.zeros_like(img_array)
    
#     # Assign the Value channel to the Green channel (Index 1)
#     # (0=R, 1=G, 2=B)
#     green_img[:, :, 1] = v_channel
    
#     return Image.fromarray(green_img)

# def process_dataset(source_root, target_root):
#     """
#     Clones the folder structure. 
#     - Copies 'A' folders directly.
#     - Processes 'B' folders to be Green-only.
#     """
#     # Define the structure based on your screenshot
#     subsets = ['train', 'val', 'test']
#     domains = ['A', 'B']

#     if not os.path.exists(source_root):
#         print(f"Error: Source directory '{source_root}' not found.")
#         return

#     print(f"Processing data from '{source_root}' to '{target_root}'...")

#     for subset in subsets:
#         for domain in domains:
#             src_dir = os.path.join(source_root, subset, domain)
#             tgt_dir = os.path.join(target_root, subset, domain)
            
#             # Skip if source directory doesn't exist (e.g. if 'test' is missing)
#             if not os.path.exists(src_dir):
#                 continue

#             # Create target directory
#             os.makedirs(tgt_dir, exist_ok=True)

#             # Get list of valid image files
#             files = [
#                 f for f in os.listdir(src_dir) 
#                 if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'))
#             ]
            
#             print(f"Processing {subset}/{domain} ({len(files)} images)...")

#             for filename in tqdm(files):
#                 src_file = os.path.join(src_dir, filename)
#                 tgt_file = os.path.join(tgt_dir, filename)

#                 if domain == 'A':
#                     # Domain A: Just copy exactly (Fast)
#                     shutil.copy2(src_file, tgt_file)
                
#                 elif domain == 'B':
#                     # Domain B: Convert to Green
#                     green_image = convert_to_green_channel(src_file)
#                     green_image.save(tgt_file)

#     print(f"\nDone! New dataset created at: {os.path.abspath(target_root)}")

# # --- CONFIGURATION ---
# # Make sure this matches your folder name exactly
# source_folder = "VS_depth3"  
# target_folder = "VS_single2 "

# if __name__ == "__main__":
#     process_dataset(source_folder, target_folder)

import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

# --- CONFIGURATION ---
INPUT_DIR = "VS_depth/train/B"  # Your original GT images
OUTPUT_DIR = "VS_depth/train/B_norm" # Where to save normalized versions
EXTENSIONS = ('.png', '.jpg', '.tif', '.tiff')

def percentile_norm(img_channel):
    """
    Normalizes a single channel using percentile stretching.
    Maps the 2nd percentile to 0 and 99.8th percentile to 255.
    """
    # 1. Calculate limits
    # We use 2% for lower bound to kill background glow
    # We use 99.8% for upper bound to ignore hot pixels but keep bright structures
    low, high = np.percentile(img_channel, (2, 99.8))
    
    # Avoid division by zero if image is solid color
    if high == low:
        return img_channel

    # 2. Stretch values: (x - low) / (high - low) * 255
    # np.interp automatically clips values below 'low' and above 'high'
    img_norm = np.interp(img_channel, (low, high), (0, 255))
    
    return img_norm.astype(np.uint8)

def process_images():
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    
    files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(EXTENSIONS)]
    print(f"Processing {len(files)} images...")

    for fname in tqdm(files):
        path = os.path.join(INPUT_DIR, fname)
        
        # Read image (handling both Grayscale and RGB)
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        
        if img is None:
            continue

        # Check if Grayscale or Color
        if len(img.shape) == 2:
            # Grayscale
            img_norm = percentile_norm(img)
        else:
            # RGB/BGR: Normalize each channel independently
            # This fixes "color balance" issues too!
            channels = cv2.split(img)
            norm_channels = [percentile_norm(c) for c in channels]
            img_norm = cv2.merge(norm_channels)

        # Save
        out_path = os.path.join(OUTPUT_DIR, fname)
        cv2.imwrite(out_path, img_norm)

if __name__ == "__main__":
    process_images()