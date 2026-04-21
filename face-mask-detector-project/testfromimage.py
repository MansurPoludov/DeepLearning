import numpy as np
import cv2
from tensorflow.keras.models import load_model
import tkinter as tk
from tkinter import filedialog
import os

# ======================
# Load Model
# ======================

model = load_model("best_model.h5")

# ======================
# Create File Picker
# ======================

root = tk.Tk()
root.withdraw()  # Hide main window

file_path = filedialog.askopenfilename(
    title="Select an Image",
    filetypes=[("Image Files", "*.jpg *.jpeg *.png")]
)

if not file_path:
    print("No file selected.")
    exit()

# ======================
# Load Selected Image
# ======================

img = cv2.imread(file_path)

if img is None:
    print("Error loading image.")
    exit()

display_img = img.copy()

# Resize for model
img_resized = cv2.resize(img, (150, 150))
img_resized = img_resized / 255.0
img_resized = np.reshape(img_resized, (1, 150, 150, 3))

# ======================
# Predict
# ======================

prediction = model.predict(img_resized)
class_index = np.argmax(prediction)
confidence = np.max(prediction)

# ======================
# Label + Color
# ======================

if class_index == 0:
    label = f"Mask 😷 ({confidence*100:.2f}%)"
    color = (0, 255, 0)
else:
    label = f"No Mask ❌ ({confidence*100:.2f}%)"
    color = (0, 0, 255)

# ======================
# Put Text on Image
# ======================

cv2.putText(display_img, label, (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1, color, 2)

cv2.rectangle(display_img,
              (0, 0),
              (display_img.shape[1], display_img.shape[0]),
              color, 4)

# ======================
# Show Result
# ======================

window_title = f"Mask Detection - {os.path.basename(file_path)}"
cv2.imshow(window_title, display_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
