import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

BASE = '/home/ashfaaq/fcc/gend/gender_dataset_face'
IMG_SIZE = (64, 64)

def load_images():
    X, y, paths = [], [], []
    for label, cls in enumerate(['man', 'woman']):
        folder = os.path.join(BASE, cls)
        for fn in sorted(os.listdir(folder)):
            if not fn.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            fp = os.path.join(folder, fn)
            img = cv2.imread(fp, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)
            X.append(img.flatten().astype('float32'))
            y.append(label)
            paths.append(fp)
    return np.array(X), np.array(y), paths

print('Loading images...')
X, y, paths = load_images()
print('Loaded:', X.shape, 'classes:', dict(zip(*np.unique(y, return_counts=True))))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

print('Training LinearSVC...')
clf = LinearSVC(max_iter=5000, random_state=42)
clf.fit(X_train_s, y_train)

pred = clf.predict(X_test_s)
acc = accuracy_score(y_test, pred)
print('Test accuracy: {:.4f}'.format(acc))
print(confusion_matrix(y_test, pred))
print(classification_report(y_test, pred, target_names=['man', 'woman']))

os.makedirs('/home/ashfaaq/fcc/gend/model', exist_ok=True)
joblib.dump({'clf': clf, 'scaler': scaler, 'img_size': IMG_SIZE},
            '/home/ashfaaq/fcc/gend/model/gender_model.joblib')
print('Saved model to /home/ashfaaq/fcc/gend/model/gender_model.joblib')
