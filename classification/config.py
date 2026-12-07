from pathlib import Path

LABEL_COL = "Inferred_Vessel_Type"   # الـ target (لازم الفريق يأكد)
CSV_DIR = Path(r"E:\data\processed\Shandong")

# مسار الصور في الـ CSV (جهاز زميلك) والمسار الجديد عند اللي هيشغّل
OLD_PREFIX = r"C:\Users\LAP CARE\Downloads\Daxinzhuang-18K\Daxinzhuang-18K"
NEW_PREFIX = r"E:\data\Daxinzhuang-18K"   # غيّريه لما الصور توصل

MIN_IMAGES = 30        # أي كلاس أقل من كده في train بيتشال
BATCH_SIZE = 32
EPOCHS = 10
LR = 1e-3
FREEZE_BACKBONE = True
PRETRAINED = True
SEED = 42
MODELS_DIR = Path("models")