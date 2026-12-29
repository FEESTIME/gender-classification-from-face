# Gender Detection from Face Images

## Overview
A machine learning project that predicts a person's gender (man or woman) from a face image. Built as a baseline face-gender classifier using OpenCV for preprocessing and scikit-learn for modeling.

## Dataset
Located in `gender_dataset_face/`:

| Class | Count |
|-------|-------|
| man   | 1,173 |
| woman | 1,134 |
| **Total** | **2,307** |

## Approach
1. **Preprocessing** — Convert each face image to grayscale, resize to `64×64`, flatten to a 4,096-feature vector, and normalize with `StandardScaler`.
2. **Model** — `LinearSVC` (linear Support Vector Classifier) from scikit-learn.
3. **Evaluation** — Stratified 80/20 train/test split preserving class balance.

## Results

| Metric | Value |
|--------|-------|
| Test accuracy | **~81%** |
| Man — precision / recall / F1 | 0.82 / 0.80 / 0.81 |
| Woman — precision / recall / F1 | 0.80 / 0.82 / 0.81 |
| Confusion matrix (rows = true, cols = predicted) | Man: 189 correct / 46 wrong<br>Woman: 186 correct / 41 wrong |

## Project Structure
```
gend/
├── gender_dataset_face/
│   ├── man/          # male face images
│   └── woman/        # female face images
├── model/
│   └── gender_model.joblib   # trained model (clf + scaler + img_size)
├── train_gender.py           # re-runnable training script
├── .venv/                    # isolated Python environment
└── README.md                 # this file
```

## Usage

### Train the model
```bash
/home/ashfaaq/fcc/gend/.venv/bin/python train_gender.py
```

### Run inference on a new face image
```bash
/home/ashfaaq/fcc/gend/.venv/bin/python -c "
import joblib, cv2, numpy as np

m = joblib.load('model/gender_model.joblib')
img = cv2.imread('path/to/face.jpg', cv2.IMREAD_GRAYSCALE)
img = cv2.resize(img, m['img_size']).flatten().astype('float32').reshape(1, -1)
pred = m['clf'].predict(m['scaler'].transform(img))[0]
print('man' if pred == 0 else 'woman')
"
```

## Requirements
- Python 3.12
- opencv-python-headless
- numpy
- scikit-learn
- pillow

Dependencies are pre-installed in `.venv/`.

## License
Educational / project demonstration (DataMites PRAICP-1001-GenderDetc).