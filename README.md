# ARCHA: Archaeological Vessel Analysis with Deep Learning

ARCHA uses deep learning to help analyse archaeological artifacts: given an image,
the system identifies the vessel type, then searches for similar pieces that may
belong to the same original object.

## Classification model

Predicts the vessel type from an image (9 classes: Dr18, Dr24-25, Dr27, Dr29,
Dr33, Dr35, Dr36, Dr37, Dr38).

- Data: Pilot whole-vessels dataset (3767 train / 781 val / 760 test images),
  split by `container_id`, so no vessel appears in two splits.
- Model: ResNet18 implemented from scratch in `classification/resnet.py`, with
  ImageNet weights loaded into it. `layer4` and the new `fc` head are trained,
  the rest is frozen. Class-weighted loss.
- Preprocessing: `preprocessing/preprocessing.py` (pad to square, 224x224,
  ImageNet normalization).

### Results (validation)

| Experiment | Val macro-F1 |
|---|---|
| Frozen backbone, train `fc` only | 0.544 |
| + unfreeze `layer4` (lr 1e-4) | 0.806 (acc 0.837) |

Val/test contain only 24 vessels each, so small differences are noise.
Train accuracy (0.97) is well above val (0.81): there is overfitting.
Test results: to be added.

### Setup

```
pip install -r requirements.txt
copy classification\local_config.example.py classification\local_config.py
```
Edit `classification/local_config.py` with the path of the folder containing
`train.csv`, `validation.csv`, `test.csv` and the folder that contains `Images/`.

### Train / evaluate

```
python -m classification.train
python -m classification.evaluate      # run once, on the final model
```

### Use in the pipeline

Put `best_model.pth` (shared on Drive) in `models/`; `classes.json` is in the repo.

```python
from classification.predict import predict, predict_topk, get_embedding
predict(path)          # (class_name, confidence)
predict_topk(path, 3)  # [(class_name, prob), ...]
get_embedding(path)    # numpy vector, 512 dims
```

### Limitation

The model was trained on whole vessels, while the project goal is matching
broken sherds, so performance on small fragments may be lower.