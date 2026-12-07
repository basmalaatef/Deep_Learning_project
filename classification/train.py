import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from classification import config as C
from classification.dataset import load_split, build_classes, SherdDataset
from classification.model import build_model
from preprocessing.preprocessing import train_transform, eval_transform


def run_epoch(model, loader, device, criterion, optimizer=None):
    train = optimizer is not None
    model.train(train)
    if train and C.FREEZE_BACKBONE:
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
    loss_sum, preds, labels = 0.0, [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * len(y)
            preds += out.argmax(1).cpu().tolist()
            labels += y.cpu().tolist()
    acc = float(np.mean(np.array(preds) == np.array(labels)))
    f1 = f1_score(labels, preds, average="macro", zero_division=0)
    return loss_sum / len(labels), acc, f1


def main():
    torch.manual_seed(C.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train_df, val_df = load_split("train"), load_split("validation")
    classes = build_classes(train_df)
    print("Classes:", len(classes), classes)

    train_ds = SherdDataset(train_df, classes, train_transform)
    val_ds = SherdDataset(val_df, classes, eval_transform)
    print("Train images:", len(train_ds), "| Val images:", len(val_ds))

    train_loader = DataLoader(train_ds, C.BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, C.BATCH_SIZE, shuffle=False, num_workers=0)

    counts = np.bincount(train_ds.labels, minlength=len(classes)).clip(min=1)
    weights = torch.tensor(len(train_ds.labels) / (len(classes) * counts), dtype=torch.float)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))

    model = build_model(len(classes)).to(device)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=C.LR
    )

    (C.MODELS_DIR / "classes.json").write_text(json.dumps(classes, indent=2))
    best_f1 = -1
    for epoch in range(1, C.EPOCHS + 1):
        tl, ta, tf = run_epoch(model, train_loader, device, criterion, optimizer)
        vl, va, vf = run_epoch(model, val_loader, device, criterion)
        print(f"Epoch {epoch}: train loss {tl:.3f} acc {ta:.3f} | "
              f"val loss {vl:.3f} acc {va:.3f} macroF1 {vf:.3f}")
        if vf > best_f1:
            best_f1 = vf
            torch.save(model.state_dict(), C.MODELS_DIR / "best_model.pth")
            print("  saved best model")


if __name__ == "__main__":
    main()