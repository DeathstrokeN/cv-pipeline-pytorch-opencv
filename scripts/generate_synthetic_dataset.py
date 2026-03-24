from __future__ import annotations
import math, random
from pathlib import Path
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

CLASSES = ["circle", "square", "triangle", "star"]
SPLITS = {"train": 80, "val": 20, "test": 20}
SIZE = 64
SEED = 42

def star_points(cx, cy, r1, r2):
    pts = []
    for i in range(10):
        a = i * math.pi / 5 - math.pi / 2
        r = r1 if i % 2 == 0 else r2
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts

def make_image(class_name, path, rng):
    img = Image.new("RGB", (SIZE, SIZE), (220, 220, 220))
    d = ImageDraw.Draw(img)
    cx, cy = SIZE // 2 + rng.randint(-5, 5), SIZE // 2 + rng.randint(-5, 5)
    s = rng.randint(12, 18)
    col = tuple(rng.randint(20, 80) for _ in range(3))
    if class_name == "circle":
        d.ellipse((cx-s, cy-s, cx+s, cy+s), fill=col)
    elif class_name == "square":
        d.rectangle((cx-s, cy-s, cx+s, cy+s), fill=col)
    elif class_name == "triangle":
        d.polygon([(cx, cy-s), (cx-s, cy+s), (cx+s, cy+s)], fill=col)
    elif class_name == "star":
        d.polygon(star_points(cx, cy, s, max(5, s // 2)), fill=col)
    if rng.random() < 0.6:
        img = img.rotate(rng.uniform(-20, 20), fillcolor=(220, 220, 220))
    if rng.random() < 0.4:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 1.2)))
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.85, 1.15))
    arr = np.array(img).astype(np.float32)
    arr = np.clip(arr + rng.uniform(2, 10) * np.random.randn(*arr.shape), 0, 255).astype(np.uint8)
    cv2.imwrite(str(path), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))

def main():
    root = Path("data/processed")
    random.seed(SEED)
    np.random.seed(SEED)
    for split, n in SPLITS.items():
        for c in CLASSES:
            out = root / split / c
            out.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                make_image(c, out / f"{c}_{i:04d}.png", random.Random(SEED + len(split) * 100 + len(c) * 10 + i))
    print("Synthetic dataset generated.")

if __name__ == "__main__":
    main()
