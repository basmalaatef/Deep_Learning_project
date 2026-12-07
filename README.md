# Deep_Learning_project
Deep Learning group project
## Classification model
- Target: Inferred_Vessel_Type (Shandong sheet only)
- Label cleaning: remove "?", drop ambiguous labels ("_or_", "/"),
  drop classes with < 10 train images (MIN_IMAGES in classification/config.py)
- Result: 6 classes (Li, Large_Mouth_Zun, Jar, Gui, Dou, Basin), 755 labeled images
- Model: ResNet50 (ImageNet pretrained), class-weighted loss, macro-F1 for model selection
- Train: python -m classification.train
- Evaluate (test set, once): python -m classification.evaluate
- Use: classification/predict.py -> predict(path), get_embedding(path)
- Note: set CSV_DIR and NEW_PREFIX in classification/config.py to your local paths