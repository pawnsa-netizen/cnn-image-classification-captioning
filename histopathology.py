"""Train the original scratch CNN with patient-disjoint IDC patch splits."""
import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score,
                             RocCurveDisplay, f1_score, accuracy_score, precision_score, recall_score)
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.utils.data import DataLoader, Dataset


class Patches(Dataset):
    def __init__(self, records, indices):
        self.records = [records[i] for i in indices]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path, _, label = self.records[index]
        with Image.open(path) as image:
            pixels = np.asarray(image.convert("RGB").resize((50, 50)), dtype=np.float32)
        return torch.from_numpy(pixels.transpose(2, 0, 1) / 255), label


def build_model():
    layers = []
    for inputs, outputs in [(3, 32), (32, 64), (64, 128)]:
        layers.extend([nn.Conv2d(inputs, outputs, 3, padding=1),
                       nn.BatchNorm2d(outputs), nn.ReLU(), nn.MaxPool2d(2)])
    return nn.Sequential(nn.Sequential(*layers), nn.Flatten(), nn.Dropout(.5),
                         nn.Linear(128 * 6 * 6, 256), nn.ReLU(),
                         nn.Dropout(.5), nn.Linear(256, 2))


def run(model, loader, loss_fn, device, optimizer=None):
    model.train(optimizer is not None)
    actual, probabilities = [], []
    total = 0
    with torch.set_grad_enabled(optimizer is not None):
        for images, labels in loader:
            labels = labels.to(device)
            logits = model(images.to(device))
            loss = loss_fn(logits, labels)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * len(labels)
            actual.extend(labels.tolist())
            probabilities.extend(logits.detach().softmax(1)[:, 1].tolist())
    return np.array(actual), np.array(probabilities), total / len(actual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--out", type=Path, default=Path("runs/idc"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.manual_seed(42)
    records = []
    seen = set()
    for path in sorted(args.dataset.rglob("*.png")):
        match = re.fullmatch(r"(\d+)_idx\d+_x\d+_y\d+_class([01])", path.stem)
        if match and path.name not in seen:
            seen.add(path.name)
            records.append((path, match[1], int(match[2])))
    if not records:
        parser.error("No IDC patches with patient IDs found")
    patients = np.array([row[1] for row in records])
    indices = np.arange(len(records))
    train, hold = next(GroupShuffleSplit(test_size=.3, random_state=42)
                       .split(indices, groups=patients))
    val_idx, test_idx = next(GroupShuffleSplit(test_size=.5, random_state=43)
                             .split(hold, groups=patients[hold]))
    splits = [train, hold[val_idx], hold[test_idx]]
    assert not any(set(patients[a]) & set(patients[b])
                   for a, b in [(splits[0], splits[1]), (splits[1], splits[2]),
                                (splits[0], splits[2])])
    if any({records[i][2] for i in part} != {0, 1} for part in splits):
        parser.error("Each patient partition must contain both labels")
    loaders = [DataLoader(Patches(records, part), batch_size=32, shuffle=i == 0)
               for i, part in enumerate(splits)]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model().to(device)
    count = np.bincount([records[i][2] for i in train])
    loss = nn.CrossEntropyLoss(weight=torch.tensor(len(train) / (2 * count),
                                                    dtype=torch.float32, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    args.out.mkdir(parents=True, exist_ok=True)
    best = -1
    history = []
    checkpoint = args.out / "best.pt"
    for epoch in range(args.epochs):
        ty, ts, tl = run(model, loaders[0], loss, device, optimizer)
        vy, vs, vl = run(model, loaders[1], loss, device)
        score = f1_score(vy, vs >= .5, zero_division=0)
        row = {"epoch": epoch + 1, "train_loss": tl, "val_loss": vl}
        for key, labels, prob in [("train", ty, ts), ("val", vy, vs)]:
            predicted = prob >= .5
            row.update({f"{key}_accuracy": accuracy_score(labels, predicted),
                        f"{key}_precision": precision_score(labels, predicted, zero_division=0),
                        f"{key}_recall": recall_score(labels, predicted, zero_division=0),
                        f"{key}_f1": f1_score(labels, predicted, zero_division=0),
                        f"{key}_auc": roc_auc_score(labels, prob)})
        history.append(row)
        if score > best:
            best = score
            torch.save(model.state_dict(), checkpoint)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    y, scores, _ = run(model, loaders[2], loss, device)
    pred = scores >= .5
    result = {"classification": classification_report(y, pred, output_dict=True,
                                                        zero_division=0),
              "confusion_matrix": confusion_matrix(y, pred).tolist(),
              "roc_auc": roc_auc_score(y, scores), "history": history,
              "patch_counts": [len(part) for part in splits],
              "patient_counts": [len(set(patients[part])) for part in splits]}
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2))
    RocCurveDisplay.from_predictions(y, scores)
    plt.savefig(args.out / "roc.png", bbox_inches="tight")
    plt.close()
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    for ax, metric in zip(axes.flat, ["loss", "accuracy", "precision", "recall", "f1", "auc"]):
        for split in ["train", "val"]:
            ax.plot([row["epoch"] for row in history],
                    [row[f"{split}_{metric}"] for row in history], label=split)
        ax.set(xlabel="Epoch", ylabel=metric)
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.out / "training.png")
    plt.close(fig)
    for predicted_class in [False, True]:
        matches = np.flatnonzero(pred == predicted_class)
        if len(matches):
            save_cam(model, loaders[2].dataset, matches[0], args.out, device)


def save_cam(model, dataset, index, out, device):
    image, label = dataset[index]
    activation = model[0][:11](image[None].to(device))
    logits = model[1:](model[0][11:](activation))
    selected = logits.argmax(1).item()
    gradients, = torch.autograd.grad(logits[0, selected], activation)
    heat = (gradients.mean((2, 3), keepdim=True) * activation).sum(1).relu()
    heat = nn.functional.interpolate(heat[:, None], (50, 50), mode="bilinear",
                                     align_corners=False)[0, 0].detach().cpu().numpy()
    plt.imshow(image.permute(1, 2, 0))
    plt.imshow(heat / max(float(heat.max()), 1e-12), cmap="magma", alpha=.45)
    plt.title(f"Patch label {label}, predicted class {selected}")
    plt.axis("off")
    plt.savefig(out / f"gradcam-class-{selected}.png", bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
