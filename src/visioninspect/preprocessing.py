from __future__ import annotations
import cv2, numpy as np

def preprocess_image_bgr(image_bgr, image_size=64):
    image_bgr = cv2.resize(image_bgr, (image_size, image_size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(gray)
    edges = cv2.Canny(enhanced, 40, 120)
    stacked = np.stack([enhanced, edges, gray], axis=-1).astype(np.float32) / 255.0
    return np.transpose(stacked, (2,0,1))
