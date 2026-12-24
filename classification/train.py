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


def run_epoch(model, loader, device, criterion, optimizer=None, scaler=None):
    train = optimizer is not None
    use_amp = scaler is not None
    model.train(train)
    if train and C.FREEZE_BACKBONE:
        # frozen BatchNorm layers keep their pretrained statistics
        for name, m in model.named_modules():
            if isinstance(m, nn.BatchNorm2d):
                if C.UNFREEZE_LAYER4 and name.startswith("layer4"):
                    continue
                m.eval()
    loss_sum, preds, labels = 0.0, [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                out = model(x)
                loss = criterion(out, y)
            if train:
                optimizer.zero_grad()
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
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
    print("Device:", device)
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train_df, val_df = load_split("train"), load_split("validation")
    classes = build_classes(train_df)
    print("Classes:", len(classes), classes)

    train_ds = SherdDataset(train_df, classes, train_transform)
    val_ds = SherdDataset(val_df, classes, eval_transform)
    print("Train images:", len(train_ds), "| Val images:", len(val_ds))

    loader_args = dict(
        num_workers=C.NUM_WORKERS,
        pin_memory=(device == "cuda"),
        persistent_workers=C.NUM_WORKERS > 0,
    )
    train_loader = DataLoader(train_ds, C.BATCH_SIZE, shuffle=True, **loader_args)
    val_loader = DataLoader(val_ds, C.BATCH_SIZE, shuffle=False, **loader_args)

    counts = np.bincount(train_ds.labels, minlength=len(classes)).clip(min=1)
    weights = torch.tensor(len(train_ds.labels) / (len(classes) * counts), dtype=torch.float)
    criterion = nn.CrossEntropyLoss(
        weight=weights.to(device), label_smoothing=C.LABEL_SMOOTHING
    )

    model = build_model(len(classes)).to(device)
    print("Pretrained weights:", C.PRETRAINED, "| Frozen backbone:", C.FREEZE_BACKBONE)

    if C.FREEZE_BACKBONE:
        # transfer learning: new head, optionally layer4 with a smaller lr
        groups = [{"params": model.fc.parameters(), "lr": C.LR}]
        if C.UNFREEZE_LAYER4:
            groups.append({"params": model.layer4.parameters(), "lr": C.LR_LAYER4})
        optimizer = torch.optim.Adam(groups, weight_decay=C.WEIGHT_DECAY)
    else:
        # training from scratch: all layers are trained
        optimizer = torch.optim.Adam(
            model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY
        )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=C.EPOCHS)

    # mixed precision only on GPU (faster, less memory)
    scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None

    (C.MODELS_DIR / "classes.json").write_text(json.dumps(classes, indent=2))
    best_f1 = -1
    bad_epochs = 0
    for epoch in range(1, C.EPOCHS + 1):
        tl, ta, tf = run_epoch(model, train_loader, device, criterion, optimizer, scaler)
        vl, va, vf = run_epoch(model, val_loader, device, criterion)
        scheduler.step()
        print(f"Epoch {epoch}: train loss {tl:.3f} acc {ta:.3f} | "
              f"val loss {vl:.3f} acc {va:.3f} macroF1 {vf:.3f}")
        if vf > best_f1:
            best_f1 = vf
            bad_epochs = 0
            torch.save(model.state_dict(), C.MODELS_DIR / "best_model.pth")
            print("  saved best model")
        else:
            bad_epochs += 1
            if bad_epochs >= C.PATIENCE:
                print("Early stopping.")
                break


if __name__ == "__main__":
    main()