from pathlib import Path
import random
from collections import defaultdict
import pandas as pd

BASE_DIR = Path(r"D:\Pilot_whole_vessels_Collected_images-main")
OUT_DIR = Path(r"D:\new_dataset")
OUT_DIR.mkdir(parents=True, exist_ok=True)

if not BASE_DIR.exists():
    d_folders = [p.name for p in Path("D:\\").iterdir()] if Path("D:\\").exists() else []
    raise SystemExit(f"Folder not found: {BASE_DIR}\nAvailable on D:\\ -> {d_folders}")

# البحث تلقائياً عن فولدر Images حتى لو متكرر جوه فولدر تاني
if (BASE_DIR / "Images").is_dir():
    IMAGES_DIR = BASE_DIR / "Images"
else:
    found = [p for p in BASE_DIR.rglob("Images") if p.is_dir()]
    if not found:
        raise SystemExit(f"Could not find 'Images' folder inside {BASE_DIR}")
    IMAGES_DIR = found[0]

ACTUAL_ROOT = IMAGES_DIR.parent
print(f"Found Images folder at: {IMAGES_DIR}")
print(f"ACTUAL_IMAGES_ROOT (for local_config.py): {ACTUAL_ROOT}")

exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
class_to_pots = defaultdict(lambda: defaultdict(list))

for img_path in IMAGES_DIR.rglob("*"):
    if img_path.is_file() and img_path.suffix.lower() in exts:
        rel_parts = img_path.relative_to(IMAGES_DIR).parts
        if len(rel_parts) < 2:
            continue
        label = rel_parts[0]
        pot_id = rel_parts[1] if len(rel_parts) > 2 else img_path.stem
        rel_path = img_path.relative_to(ACTUAL_ROOT).as_posix()
        class_to_pots[label][pot_id].append({
            "image_path": rel_path,
            "label": label,
            "pot_id": pot_id,
        })

if not class_to_pots:
    raise SystemExit(f"No images found inside {IMAGES_DIR}")

random.seed(42)
train_rows, val_rows, test_rows = [], [], []

for label, pots_dict in sorted(class_to_pots.items()):
    pot_ids = list(pots_dict.keys())
    random.shuffle(pot_ids)
    n_pots = len(pot_ids)

    n_val = max(1, round(0.15 * n_pots)) if n_pots >= 3 else 0
    n_test = max(1, round(0.15 * n_pots)) if n_pots >= 3 else 0
    n_train = n_pots - n_val - n_test

    for pid in pot_ids[:n_train]:
        train_rows.extend(pots_dict[pid])
    for pid in pot_ids[n_train:n_train + n_val]:
        val_rows.extend(pots_dict[pid])
    for pid in pot_ids[n_train + n_val:]:
        test_rows.extend(pots_dict[pid])

random.shuffle(train_rows)
random.shuffle(val_rows)
random.shuffle(test_rows)

train_df = pd.DataFrame(train_rows)
val_df = pd.DataFrame(val_rows)
test_df = pd.DataFrame(test_rows)

train_df.to_csv(OUT_DIR / "train.csv", index=False)
val_df.to_csv(OUT_DIR / "validation.csv", index=False)
test_df.to_csv(OUT_DIR / "test.csv", index=False)

print(f"\nTotal classes found: {len(class_to_pots)}")
print(f"Classes: {sorted(class_to_pots.keys())}")
print(f"Saved -> train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)} to {OUT_DIR}")
print("\nTrain distribution per class:")
print(train_df["label"].value_counts().sort_index())
