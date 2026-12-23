from pathlib import Path
import numpy as np
from PIL import Image

# Setup input/output paths. Stress Test - 1-Document.jpg
INPUT_IMAGE = Path("2-Document.jpg")  # Replace with any invoice or photo. 
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------
# 1. Load an image and inspect it as a NumPy array
# ---------------------------------------------------------
pil_img = Image.open(INPUT_IMAGE).convert("RGB")
img = np.array(pil_img)

print(f"Array shape (Height, Width, Channels): {img.shape}")
print(f"Data type: {img.dtype}")
print(f"Top-left pixel [R, G, B]: {img[0, 0]}")

height, width, channels = img.shape

# ---------------------------------------------------------
# 2. Crop & Redact using pure array slicing (y before x)
# ---------------------------------------------------------
# Crop the top 25% of the image (e.g., invoice header / vendor name)
header_crop = img[0 : int(height * 0.25), 0:width]
Image.fromarray(header_crop).save(OUTPUT_DIR / "1_cropped_header.png")

# Redact a region by copying the array and setting a slice to black [0, 0, 0]
redacted = img.copy()
redacted[int(height * 0.30) : int(height * 0.40), 50:300] = 0
Image.fromarray(redacted).save(OUTPUT_DIR / "2_redacted_box.png")

# ---------------------------------------------------------
# 3. Practical OCR Trick #1: Grayscale + Binary Threshold
# ---------------------------------------------------------
# Convert RGB (H, W, 3) to Grayscale (H, W) by averaging color channels
gray = img.mean(axis=2).astype(np.uint8)
Image.fromarray(gray).save(OUTPUT_DIR / "3_grayscale.png")

# Threshold: pixels brighter than 160 -> white (255), darker -> black (0)
threshold = 160
binary = np.where(gray > threshold, 255, 0).astype(np.uint8)
Image.fromarray(binary).save(OUTPUT_DIR / "4_threshold_binary.png")

# ---------------------------------------------------------
# 4. Practical OCR Trick #2: Safe Brightness Boost (np.clip)
# ---------------------------------------------------------
# Convert to int16 first to prevent uint8 overflow wrap-around
brightened = np.clip(img.astype(np.int16) + 50, 0, 255).astype(np.uint8)
Image.fromarray(brightened).save(OUTPUT_DIR / "5_brightened.png")

print(f"Done! Saved 5 processed images to '{OUTPUT_DIR}/'.")