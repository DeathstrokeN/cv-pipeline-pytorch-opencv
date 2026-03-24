from __future__ import annotations
import argparse, torch
import torch.nn as nn
from pathlib import Path
from sklearn.metrics import classification_report
from .datasets import ShapeDataset
from .model import SimpleVisionCNN
from .train import run_epoch
from .utils import load_config, get_device

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="configs/default_config.yaml")
    p.add_argument("--checkpoint", type=str, default="results/best_model.pt")
    args = p.parse_args()

    cfg = load_config(args.config)
    device = get_device(cfg)
    ds = ShapeDataset(Path(cfg["data_dir"]) / "test", cfg["classes"], image_size=cfg["image_size"])
    loader = torch.utils.data.DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False)
    model = SimpleVisionCNN(num_classes=len(cfg["classes"])).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    m = run_epoch(model, loader, crit, opt, device, False)
    print(f"Test accuracy: {m['acc']:.4f}")
    print(classification_report(m["targets"], m["preds"], target_names=cfg["classes"], digits=4))

if __name__ == "__main__":
    main()
