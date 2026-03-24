from __future__ import annotations
from pathlib import Path
import cv2, torch
from torch.utils.data import Dataset
from .preprocessing import preprocess_image_bgr

class ShapeDataset(Dataset):
    def __init__(self, root_dir, classes, image_size=64):
        self.root_dir = Path(root_dir)
        self.classes = classes
        self.image_size = image_size
        self.class_to_idx = {c:i for i,c in enumerate(classes)}
        self.samples = []
        for c in classes:
            for p in sorted((self.root_dir / c).glob("*.png")):
                self.samples.append((p, self.class_to_idx[c]))
        if not self.samples:
            raise RuntimeError(f"No images found in {self.root_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        p, label = self.samples[idx]
        image = cv2.imread(str(p), cv2.IMREAD_COLOR)
        x = preprocess_image_bgr(image, self.image_size)
        return torch.tensor(x, dtype=torch.float32), torch.tensor(label, dtype=torch.long), str(p)
