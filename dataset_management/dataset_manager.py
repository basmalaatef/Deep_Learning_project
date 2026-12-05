from pathlib import Path

import cv2
import pandas as pd


# ==============================
# 1. DATASET PATHS
# ==============================

PROJECT_DIR = Path(__file__).resolve().parent

EXCEL_PATH = Path(
    r"C:\Users\LAP CARE\Downloads\Daxinzhuang-18K\Daxinzhuang-18K\Daxinzhuang_AI_Archaeological_Sherd_Metadata.xlsx"
)

PHOTO_ROOT = Path(
    r"C:\Users\LAP CARE\Downloads\Daxinzhuang-18K\Daxinzhuang-18K\Daxinzhuang_Sherd_Photos"
)

OUTPUT_DIR = PROJECT_DIR / "processed"
OUTPUT_DIR.mkdir(exist_ok=True)


# ==============================
# 2. LOAD METADATA
# ==============================

def load_metadata(sheet_name="Shandong"):

    if not EXCEL_PATH.exists():
        raise FileNotFoundError(f"Excel file not found: {EXCEL_PATH}")

    df = pd.read_excel(
        EXCEL_PATH,
        sheet_name=sheet_name
    )

    # Remove the placeholder row
    df = df[
        df["Sherd_ID"].astype(str).str.strip()
        != "Suggested_Sequential_ID"
    ].copy()

    df.reset_index(drop=True, inplace=True)

    print(f"Metadata loaded successfully: {sheet_name}")
    print(f"Number of records: {len(df)}")

    return df
# ==============================
# 3. BUILD IMAGE INDEX
# ==============================

def build_photo_index():

    photo_index = {}

    supported_formats = {
        ".jpg", ".jpeg", ".png",
        ".tif", ".tiff", ".bmp"
    }

    if not PHOTO_ROOT.exists():
        raise FileNotFoundError(
            f"Photo folder not found: {PHOTO_ROOT}"
        )

    for file_path in PHOTO_ROOT.rglob("*"):

        if (
            file_path.is_file()
            and file_path.suffix.lower() in supported_formats
        ):

            image_name = file_path.stem.lower()

            if image_name not in photo_index:
                photo_index[image_name] = []

            photo_index[image_name].append(file_path)

    print("Photo index built successfully!")
    print("Unique image names:", len(photo_index))
    print(
        "Total image files:",
        sum(len(paths) for paths in photo_index.values())
    )

    return photo_index
# ==============================
# 4. PARSE IMAGE REFERENCES
# ==============================

def parse_photo_refs(value):

    if pd.isna(value):
        return []

    references = []

    parts = str(value).split(";")

    for part in parts:

        filename = part.strip().replace("\\", "/")
        filename = Path(filename).name
        filename = Path(filename).stem

        if not filename:
            continue

        pieces = filename.split(",")

        if len(pieces) == 1:
            references.append(filename)

        else:
            prefix = pieces[0].rsplit("_", 1)[0]

            references.append(pieces[0])

            for number in pieces[1:]:
                number = number.strip()

                if number:
                    references.append(
                        prefix + "_" + number
                    )

    return references
# ==============================
# 5. BUILD IMAGE DATASET
# ==============================

def build_image_dataset(df, photo_index):

    image_records = []
    missing_refs = []
    ambiguous_refs = []

    for _, row in df.iterrows():

        sherd_id = str(row["Sherd_ID"]).strip()

        photo_columns = [
            ("Exterior_Photo", "Exterior"),
            ("Interior_Photo", "Interior")
        ]

        for column, view in photo_columns:

            references = parse_photo_refs(row[column])

            for image_name in references:

                matches = photo_index.get(
                    image_name.lower(), []
                )

                if len(matches) == 0:

                    missing_refs.append({
                        "Sherd_ID": sherd_id,
                        "Image_Name": image_name,
                        "View": view
                    })

                    continue

                if len(matches) > 1:

                    ambiguous_refs.append({
                        "Sherd_ID": sherd_id,
                        "Image_Name": image_name,
                        "Candidate_Count": len(matches),
                        "Candidate_Paths": " ; ".join(
                            str(path) for path in matches
                        )
                    })
                                    # Keep every candidate and record its matching status
                match_status = "AMBIGUOUS" if len(matches) > 1 else "FOUND"

                for image_path in matches:

                    image_records.append({
                        "Sherd_ID": sherd_id,
                        "Image_Name": image_name,
                        "Image_Path": str(image_path),
                        "View": view,
                        "Match_Status": match_status,
                        "Sherd_Part": row["Sherd_Part"],
                        "Inferred_Vessel_Type": row["Inferred_Vessel_Type"]
                    })

                

    image_df = pd.DataFrame(image_records)
    missing_df = pd.DataFrame(missing_refs)
    ambiguous_df = pd.DataFrame(ambiguous_refs)

    print("Image dataset created!")
    print("Image records:", len(image_df))
    print("Missing references:", len(missing_df))
    print("Ambiguous references:", len(ambiguous_df))

    return image_df, missing_df, ambiguous_df
# ==============================
# 6. READ AND PREPROCESS IMAGES
# ==============================

def read_image(image_path, image_size=None):

    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Warning: Could not read image: {image_path}")
        return None

    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    if image_size is not None:
        image = cv2.resize(image, image_size)

    return image
# ==============================
# 7. ORGANIZE LABELS
# ==============================

def organize_labels(image_df):

    image_df = image_df.copy()

    image_df["Sherd_Part"] = (
        image_df["Sherd_Part"].astype("string").str.strip()
    )

    image_df["Inferred_Vessel_Type"] = (
        image_df["Inferred_Vessel_Type"]
        .astype("string")
        .str.strip()
    )

    part_labels = sorted(
        image_df["Sherd_Part"].dropna().unique().tolist()
    )

    vessel_labels = sorted(
        image_df["Inferred_Vessel_Type"]
        .dropna()
        .unique()
        .tolist()
    )

    print("Sherd Part classes:", len(part_labels))
    print("Vessel Type classes:", len(vessel_labels))

    return image_df, part_labels, vessel_labels
# ==============================
# 7. ORGANIZE LABELS
# ==============================

def organize_labels(image_df):

    image_df = image_df.copy()

    image_df["Sherd_Part"] = (
        image_df["Sherd_Part"].astype("string").str.strip()
    )

    image_df["Inferred_Vessel_Type"] = (
        image_df["Inferred_Vessel_Type"]
        .astype("string")
        .str.strip()
    )

    part_labels = sorted(
        image_df["Sherd_Part"].dropna().unique().tolist()
    )

    vessel_labels = sorted(
        image_df["Inferred_Vessel_Type"]
        .dropna()
        .unique()
        .tolist()
    )

    print("Sherd Part classes:", len(part_labels))
    print("Vessel Type classes:", len(vessel_labels))

    return image_df, part_labels, vessel_labels
# ==============================
# 8. SPLIT DATASET
# ==============================

from sklearn.model_selection import GroupShuffleSplit

def split_dataset(image_df, random_state=42):

    # Exclude ambiguous image matches from model datasets
    clean_df = image_df[
        image_df["Match_Status"] == "FOUND"
    ].copy()

    excluded_count = len(image_df) - len(clean_df)

    print("Ambiguous image records excluded:", excluded_count)
    print("Confirmed image records:", len(clean_df))

    sherds = clean_df[
        ["Sherd_ID", "Sherd_Part"]
    ].drop_duplicates(subset="Sherd_ID").copy()

    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.30,
        random_state=random_state
    )

    train_idx, remaining_idx = next(
        first_split.split(
            sherds,
            groups=sherds["Sherd_ID"]
        )
    )

    train_ids = set(sherds.iloc[train_idx]["Sherd_ID"])
    remaining = sherds.iloc[remaining_idx]

    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=random_state
    )

    val_idx, test_idx = next(
        second_split.split(
            remaining,
            groups=remaining["Sherd_ID"]
        )
    )

    val_ids = set(remaining.iloc[val_idx]["Sherd_ID"])
    test_ids = set(remaining.iloc[test_idx]["Sherd_ID"])

    train_df = clean_df[
        clean_df["Sherd_ID"].isin(train_ids)
    ].copy()

    val_df = clean_df[
        clean_df["Sherd_ID"].isin(val_ids)
    ].copy()

    test_df = clean_df[
        clean_df["Sherd_ID"].isin(test_ids)
    ].copy()

    print("Train sherds:", len(train_ids))
    print("Validation sherds:", len(val_ids))
    print("Test sherds:", len(test_ids))

    return train_df, val_df, test_df
# ==============================
# 9. SAVE PROCESSED DATA
# ==============================
def save_dataset(
    df,
    image_df,
    train_df,
    val_df,
    test_df,
    missing_df,
    ambiguous_df,
    unreadable_images,
    sheet_name
):

    dataset_dir = OUTPUT_DIR / sheet_name
    dataset_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        dataset_dir / "metadata_clean.csv",
        index=False
    )

    image_df.to_csv(
        dataset_dir / "image_dataset.csv",
        index=False
    )

    train_df.to_csv(
        dataset_dir / "train.csv",
        index=False
    )

    val_df.to_csv(
        dataset_dir / "validation.csv",
        index=False
    )

    test_df.to_csv(
        dataset_dir / "test.csv",
        index=False
    )

    missing_df.to_csv(
        dataset_dir / "missing_images.csv",
        index=False
    )

    ambiguous_df.to_csv(
        dataset_dir / "ambiguous_images.csv",
        index=False
    )
    pd.DataFrame({
        "Image_Path": unreadable_images
    }).to_csv(
        dataset_dir / "unreadable_images.csv",
        index=False
    )
        # Label distribution report
    distribution_records = []

    datasets = {
        "Train": train_df,
        "Validation": val_df,
        "Test": test_df
    }

    for dataset_name, dataset in datasets.items():

        for label_column in [
            "Sherd_Part",
            "Inferred_Vessel_Type"
        ]:

            grouped = dataset.groupby(
                label_column,
                dropna=False
            )

            for label, group in grouped:

                distribution_records.append({
                    "Dataset": dataset_name,
                    "Label_Type": label_column,
                    "Label": str(label),
                    "Image_Count": len(group),
                    "Sherd_Count": group["Sherd_ID"].nunique()
                })

    pd.DataFrame(distribution_records).to_csv(
        dataset_dir / "label_distribution.csv",
        index=False
    )


    print(f"Dataset saved successfully in: {dataset_dir}")
    # ==============================
# 10. MAIN PIPELINE
# ==============================

def run_pipeline(sheet_name="Shandong"):

    print("\nStarting ARCHA Dataset Pipeline...")
    print("=" * 45)

    # 1. Load metadata
    df = load_metadata(sheet_name)

    # 2. Build image index
    photo_index = build_photo_index()

    # 3. Build image dataset
    image_df, missing_df, ambiguous_df = (
        build_image_dataset(df, photo_index)
    )

    # 4. Organize labels
    image_df, part_labels, vessel_labels = (
        organize_labels(image_df)
    )

    # 5. Split dataset
    train_df, val_df, test_df = split_dataset(image_df)
    check_data_leakage(train_df, val_df, test_df)
    unreadable_images = check_image_integrity(image_df)

    # 6. Save all outputs
    save_dataset(
        df,
        image_df,
        train_df,
        val_df,
        test_df,
        missing_df,
        ambiguous_df,
        unreadable_images,
        sheet_name
    )

    print("=" * 45)
    print("ARCHA Dataset Pipeline completed!")

    return image_df, train_df, val_df, test_df
# ==============================
# 11. CHECK DATA LEAKAGE
# ==============================

def check_data_leakage(train_df, val_df, test_df):

    train_ids = set(train_df["Sherd_ID"])
    val_ids = set(val_df["Sherd_ID"])
    test_ids = set(test_df["Sherd_ID"])

    train_val = train_ids & val_ids
    train_test = train_ids & test_ids
    val_test = val_ids & test_ids

    print("\nDATA LEAKAGE CHECK")
    print("=" * 35)

    print("Train & Validation overlap:", len(train_val))
    print("Train & Test overlap:", len(train_test))
    print("Validation & Test overlap:", len(val_test))

    if not train_val and not train_test and not val_test:
        print("SUCCESS: No Sherd_ID leakage detected!")
    else:
        print("WARNING: Data leakage detected!")
# ==============================
# 12. CHECK IMAGE INTEGRITY
# ==============================

def check_image_integrity(image_df):

    unreadable = []

    image_paths = image_df["Image_Path"].dropna().unique()
    total = len(image_paths)

    print("\nIMAGE INTEGRITY CHECK")
    print("=" * 35)
    print("Total images to check:", total)

    for index, image_path in enumerate(image_paths, start=1):

        image = cv2.imread(str(image_path))

        if image is None:
            unreadable.append(image_path)

        if index % 500 == 0 or index == total:
            percentage = (index / total) * 100
            print(
                f"Checked: {index}/{total} "
                f"({percentage:.1f}%)"
            )

    print("Unreadable images:", len(unreadable))

    if len(unreadable) == 0:
        print("SUCCESS: All images are readable!")
    else:
        print("WARNING: Some images could not be read.")

    return unreadable
# ==============================
# 13. RUN PROJECT
# ==============================

if __name__ == "__main__":

    run_pipeline("Shandong")
    run_pipeline("Specimens")