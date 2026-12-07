import pandas as pd
from torch.utils.data import Dataset
from classification import config as C
from preprocessing.preprocessing import load_image


def clean_label(x):
    if pd.isna(x):
        return None
    x = str(x).replace("?", "").strip().strip("_").strip()
    if not x or "_or_" in x or "/" in x:
        return None
    return x


def load_split(name):
    df = pd.read_csv(C.CSV_DIR / f"{name}.csv")
    df["label"] = df[C.LABEL_COL].map(clean_label)
    df = df.dropna(subset=["label"])
    df["path"] = df["Image_Path"].str.replace(C.OLD_PREFIX, C.NEW_PREFIX, regex=False)
    return df.reset_index(drop=True)


def build_classes(train_df, min_images=None):
    min_images = C.MIN_IMAGES if min_images is None else min_images
    counts = train_df["label"].value_counts()
    return sorted(counts[counts >= min_images].index.tolist())


class SherdDataset(Dataset):
    def __init__(self, df, classes, transform):
        class_to_idx = {c: i for i, c in enumerate(classes)}
        df = df[df["label"].isin(class_to_idx)].reset_index(drop=True)
        self.paths = df["path"].tolist()
        self.labels = [class_to_idx[l] for l in df["label"]]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            img = load_image(self.paths[i])
        except Exception:
            return self[(i + 1) % len(self)]   # صورة تالفة: خد اللي بعدها
        return self.transform(img), self.labels[i]