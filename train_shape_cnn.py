"""Train the AirCanvas shape CNN (circle / hexagon / square / triangle) in PyTorch.

Run in Colab or locally:  python train_shape_cnn.py
Outputs: shape_cnn.pt (best val weights), confusion matrix + per-class report.
"""
import os
import urllib.request

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms as T

CLASSES = ["circle", "hexagon", "square", "triangle"]
PER_CLASS = 15_000  # paper: ~15k per class -> ~60k total
URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{}.npy"


class ShapeCNN(nn.Module):
    """Conv32-BN-Pool -> Conv64-BN-Pool -> Dense128 -> Dropout0.3 -> Dense4 (paper Fig. 2)."""

    def __init__(self, n_classes=4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 5 * 5, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, n_classes),  # softmax is folded into CrossEntropyLoss
        )

    def forward(self, x):
        return self.head(self.features(x))


class ShapeData(Dataset):
    def __init__(self, x, y, augment=False):
        self.x, self.y, self.augment = x, y, augment
        # paper: rotation up to 10 deg, shift up to 10%, zoom up to 10%
        self.aug = T.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1))

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        img = self.x[i]
        if self.augment:
            img = self.aug(img)
        return img, self.y[i]


def load_quickdraw():
    os.makedirs("data", exist_ok=True)
    xs, ys = [], []
    for label, name in enumerate(CLASSES):
        path = f"data/{name}.npy"
        if not os.path.exists(path):
            print("downloading", name)
            urllib.request.urlretrieve(URL.format(name), path)
        arr = np.load(path)[:PER_CLASS].astype(np.float32) / 255.0  # (N, 784), white strokes on black
        xs.append(arr.reshape(-1, 1, 28, 28))
        ys.append(np.full(len(arr), label))
    return torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ys)).long()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, ys = [], []
    for x, y in loader:
        preds.append(model(x.to(device)).argmax(1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(preds).numpy()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    x, y = load_quickdraw()

    # 80 / 10 / 10 so the reported number comes from data never used for model selection
    n = len(x)
    n_train, n_val = int(0.8 * n), int(0.1 * n)
    idx = torch.randperm(n)
    tr, va, te = idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]
    train_dl = DataLoader(ShapeData(x[tr], y[tr], augment=True), batch_size=32, shuffle=True)
    val_dl = DataLoader(ShapeData(x[va], y[va]), batch_size=256)
    test_dl = DataLoader(ShapeData(x[te], y[te]), batch_size=256)

    model = ShapeCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    best = 0.0
    for epoch in range(20):
        model.train()
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
        yt, yp = evaluate(model, val_dl, device)
        acc = (yt == yp).mean()
        print(f"epoch {epoch + 1:2d}  val acc {acc:.4f}")
        if acc > best:
            best = acc
            torch.save(model.state_dict(), "shape_cnn.pt")

    model.load_state_dict(torch.load("shape_cnn.pt", map_location=device))
    yt, yp = evaluate(model, test_dl, device)
    from sklearn.metrics import classification_report, confusion_matrix
    print("TEST accuracy:", (yt == yp).mean())
    print(classification_report(yt, yp, target_names=CLASSES, digits=4))
    print(confusion_matrix(yt, yp))


if __name__ == "__main__":
    main()
