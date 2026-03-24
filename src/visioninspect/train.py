from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, classification_report
from torch.utils.data import DataLoader
from .datasets import ShapeDataset
from .model import SimpleVisionCNN
from .utils import load_config, set_seed, get_device, ensure_dir, save_json, plot_training_curves

def run_epoch(model, loader, criterion, optimizer, device, train):
    model.train() if train else model.eval()
    total_loss = 0.0
    total_acc = 0.0
    ys, ps = [], []
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        if train:
            optimizer.zero_grad()
        with torch.set_grad_enabled(train):
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                loss.backward()
                optimizer.step()
        pred = torch.argmax(logits, dim=1)
        total_loss += loss.item() * x.size(0)
        total_acc += (pred == y).float().mean().item() * x.size(0)
        ys += y.detach().cpu().tolist()
        ps += pred.detach().cpu().tolist()
    n = len(loader.dataset)
    return {"loss": total_loss / n, "acc": total_acc / n, "targets": ys, "preds": ps}

def plot_confusion(cm, classes, path):
    plt.figure(figsize=(5,4))
    plt.imshow(cm, cmap="Blues")
    plt.xticks(range(len(classes)), classes, rotation=45, ha="right")
    plt.yticks(range(len(classes)), classes)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion matrix")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()

def sample_predictions(model, dataset, classes, device, path):
    idxs = np.linspace(0, len(dataset)-1, 8, dtype=int)
    fig, axes = plt.subplots(2, 4, figsize=(10,5))
    for ax, idx in zip(axes.ravel(), idxs):
        x, y, _ = dataset[idx]
        with torch.no_grad():
            p = int(torch.argmax(model(x.unsqueeze(0).to(device)), dim=1).item())
        ax.imshow(x[0].numpy(), cmap="gray")
        ax.set_title(f"T:{classes[int(y)]}\nP:{classes[p]}")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()

def activation_maps(model, dataset, classes, device, path):
    conv_layer = None
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            conv_layer = m
    feats = []
    def fh(_, __, out):
        feats.append(out.detach())
    h = conv_layer.register_forward_hook(fh)

    fig, axes = plt.subplots(4, 2, figsize=(8, 12))
    idxs = np.linspace(0, len(dataset)-1, 4, dtype=int)
    for r, idx in enumerate(idxs):
        feats.clear()
        x, _, _ = dataset[idx]
        with torch.no_grad():
            logits = model(x.unsqueeze(0).to(device))
            pred = int(torch.argmax(logits, dim=1).item())
        fmap = feats[-1][0].mean(dim=0).cpu().numpy()
        fmap = np.maximum(fmap, 0)
        fmap = (fmap - fmap.min()) / (fmap.max() + 1e-8)
        fmap = torch.nn.functional.interpolate(
            torch.tensor(fmap).unsqueeze(0).unsqueeze(0),
            size=x[0].shape,
            mode="bilinear",
            align_corners=False,
        ).squeeze().numpy()
        axes[r,0].imshow(x[0].numpy(), cmap="gray")
        axes[r,0].set_title(f"Input | pred={classes[pred]}")
        axes[r,0].axis("off")
        axes[r,1].imshow(x[0].numpy(), cmap="gray")
        axes[r,1].imshow(fmap, alpha=0.5, cmap="jet")
        axes[r,1].set_title("Activation map")
        axes[r,1].axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    h.remove()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default_config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    set_seed(config["seed"])
    device = get_device(config)
    results = ensure_dir(config["results_dir"])

    train_ds = ShapeDataset(Path(config["data_dir"]) / "train", config["classes"], image_size=config["image_size"])
    val_ds = ShapeDataset(Path(config["data_dir"]) / "val", config["classes"], image_size=config["image_size"])
    test_ds = ShapeDataset(Path(config["data_dir"]) / "test", config["classes"], image_size=config["image_size"])
    train_loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=config["batch_size"], shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=config["batch_size"], shuffle=False, num_workers=0)

    model = SimpleVisionCNN(num_classes=len(config["classes"])).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = -1.0

    for epoch in range(config["epochs"]):
        tr = run_epoch(model, train_loader, criterion, optimizer, device, True)
        va = run_epoch(model, val_loader, criterion, optimizer, device, False)
        history["train_loss"].append(tr["loss"])
        history["val_loss"].append(va["loss"])
        history["train_acc"].append(tr["acc"])
        history["val_acc"].append(va["acc"])
        print(f"Epoch {epoch+1}/{config['epochs']} | train_acc={tr['acc']:.4f} | val_acc={va['acc']:.4f}")
        if va["acc"] > best_val_acc:
            best_val_acc = va["acc"]
            torch.save(model.state_dict(), results / "best_model.pt")

    model.load_state_dict(torch.load(results / "best_model.pt", map_location=device))
    te = run_epoch(model, test_loader, criterion, optimizer, device, False)
    cm = confusion_matrix(te["targets"], te["preds"])
    report = classification_report(te["targets"], te["preds"], target_names=config["classes"], digits=4)

    save_json({"best_val_acc": best_val_acc, "test_loss": te["loss"], "test_acc": te["acc"]}, results / "metrics.json")
    (results / "classification_report.txt").write_text(report, encoding="utf-8")
    plot_training_curves(history, results / "training_curves.png")
    plot_confusion(cm, config["classes"], results / "confusion_matrix.png")
    sample_predictions(model, test_ds, config["classes"], device, results / "sample_predictions.png")
    activation_maps(model, test_ds, config["classes"], device, results / "activation_maps.png")
    print(report)

if __name__ == "__main__":
    main()
