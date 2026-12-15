from pathlib import Path

# Local paths live in classification/local_config.py (not committed).
try:
    from classification.local_config import CSV_DIR, IMAGES_ROOT
except ImportError as e:
    raise ImportError(
        "Create classification/local_config.py from local_config.example.py"
    ) from e

LABEL_COL = "label"
PATH_COL = "image_path"

MIN_IMAGES = 10
BATCH_SIZE = 32
EPOCHS = 15
LR = 1e-3
UNFREEZE_LAYER4 = True
LR_LAYER4 = 1e-4
FREEZE_BACKBONE = True
PRETRAINED = True
SEED = 42
MODELS_DIR = Path("models")

LABEL_SMOOTHING = 0.1
WEIGHT_DECAY = 1e-4
PATIENCE = 4
NUM_WORKERS = 4