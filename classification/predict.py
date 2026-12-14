import json
import torch
import torch.nn as nn
from classification import config as C
from classification.model import build_model
from preprocessing.preprocessing import load_image, eval_transform

_model, _classes = None, None


def _load():
    global _model, _classes
    if _model is None:
        _classes = json.loads((C.MODELS_DIR / "classes.json").read_text())
        _model = build_model(len(_classes))
        _model.load_state_dict(torch.load(C.MODELS_DIR / "best_model.pth", map_location="cpu"))
        _model.eval()
    return _model, _classes


def _tensor(image_path):
    return eval_transform(load_image(str(image_path))).unsqueeze(0)


def predict(image_path):
    model, classes = _load()
    with torch.no_grad():
        probs = torch.softmax(model(_tensor(image_path)), dim=1)[0]
    i = int(probs.argmax())
    return classes[i], float(probs[i])


def get_embedding(image_path):
    model, _ = _load()
    fc = model.fc
    model.fc = nn.Identity()
    try:
        with torch.no_grad():
            emb = model(_tensor(image_path))[0]
    finally:
        model.fc = fc
        return emb.numpy()   # 512-dim feature vector (ResNet18)
def predict_topk(image_path, k=3):
    model, classes = _load()
    with torch.no_grad():
        probs = torch.softmax(model(_tensor(image_path)), dim=1)[0]
    top = torch.topk(probs, min(k, len(classes)))
    return [(classes[int(i)], float(p)) for p, i in zip(top.values, top.indices)]