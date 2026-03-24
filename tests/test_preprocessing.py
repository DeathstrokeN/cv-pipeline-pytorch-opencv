from pathlib import Path
import cv2
from src.visioninspect.preprocessing import preprocess_image_bgr

def test_preprocess_shape():
    p = next(Path("data/processed/test/circle").glob("*.png"))
    img = cv2.imread(str(p))
    x = preprocess_image_bgr(img, 64)
    assert x.shape == (3, 64, 64)
