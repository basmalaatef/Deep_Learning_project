import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
from classification import config as C
from classification.dataset import load_split, SherdDataset
from classification.model import build_model
from preprocessing.preprocessing import eval_transform


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    classes = json.loads((C.MODELS_DIR / "classes.json").read_text())
    ds = SherdDataset(load_split("test"), classes, eval_transform)
    loader = DataLoader(ds, C.BATCH_SIZE, shuffle=False, num_workers=0)

    # pretrained=False: no ImageNet download, the trained weights are loaded below
    model = build_model(len(classes), pretrained=False).to(device)
    model.load_state_dict(
        torch.load(C.MODELS_DIR / "best_model.pth", map_location=device)
    )
    model.eval()

    preds = []
    with torch.no_grad():
        for x, _ in loader:
            preds += model(x.to(device)).argmax(1).cpu().tolist()

    idx = list(range(len(classes)))
    print(classification_report(ds.labels, preds, labels=idx,
                                target_names=classes, zero_division=0))
    cm = confusion_matrix(ds.labels, preds, labels=idx)
    np.savetxt(C.MODELS_DIR / "confusion_matrix.csv", cm, fmt="%d", delimiter=",")
    print("Confusion matrix saved.")


if __name__ == "__main__":
    main()