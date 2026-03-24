from __future__ import annotations
import argparse, cv2, torch
from .model import SimpleVisionCNN
from .preprocessing import preprocess_image_bgr

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--checkpoint", default="results/best_model.pt")
    args = p.parse_args()
    classes = ["circle", "square", "triangle", "star"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img = cv2.imread(args.image, cv2.IMREAD_COLOR)
    x = torch.tensor(preprocess_image_bgr(img), dtype=torch.float32).unsqueeze(0).to(device)
    model = SimpleVisionCNN(num_classes=len(classes)).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        pred = int(torch.argmax(logits, dim=1).item())
    print(f"Predicted class: {classes[pred]}")
    for c, p in zip(classes, probs):
        print(f"{c}: {p:.4f}")

if __name__ == "__main__":
    main()
