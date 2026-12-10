import os
import json
from typing import Tuple, Dict

import numpy as np
import cv2
import tensorflow as tf

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'model')
MODEL_PATH = os.path.join(MODEL_DIR, 'emotion_model.h5')
LABELS_PATH = os.path.join(MODEL_DIR, 'labels.json')


def load_model_and_labels(model_path: str = MODEL_PATH, labels_path: str = LABELS_PATH):
    model = tf.keras.models.load_model(model_path)
    with open(labels_path, 'r') as f:
        idx_to_label = json.load(f)
    # Convert to ordered list by index
    num_classes = len(idx_to_label)
    class_names = [idx_to_label[str(i)] if isinstance(idx_to_label, dict) and str(i) in idx_to_label else idx_to_label[i] for i in range(num_classes)]
    return model, class_names


def detect_largest_face(image_bgr: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    face_cascade = cv2.CascadeClassifier(cascade_path)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(60, 60))
    if len(faces) == 0:
        h, w = image_bgr.shape[:2]
        return image_bgr, (0, 0, w, h)
    # pick largest by area
    x, y, w, h = sorted(faces, key=lambda r: r[2]*r[3], reverse=True)[0]
    face = image_bgr[y:y+h, x:x+w]
    return face, (x, y, w, h)


def preprocess(img_bgr: np.ndarray, target_size: int = 128) -> np.ndarray:
    img_resized = cv2.resize(img_bgr, (target_size, target_size))
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    arr = img_rgb.astype('float32') / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr


def predict_image(image_path: str, model=None, class_names=None, target_size: int = 128) -> Dict:
    if model is None or class_names is None:
        model, class_names = load_model_and_labels()
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f'Cannot read image: {image_path}')
    face, box = detect_largest_face(img)
    inp = preprocess(face, target_size=target_size)
    probs = model.predict(inp, verbose=0)[0]
    idx = int(np.argmax(probs))
    return {
        'label': class_names[idx],
        'confidence': float(probs[idx]),
        'probs': probs.tolist(),
        'class_names': class_names,
        'box': {'x': box[0], 'y': box[1], 'w': box[2], 'h': box[3]},
    }


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Predict classroom emotion for an image')
    parser.add_argument('image', help='Path to image file')
    parser.add_argument('--size', type=int, default=128, help='Model input size')
    args = parser.parse_args()

    model, class_names = load_model_and_labels()
    out = predict_image(args.image, model=model, class_names=class_names, target_size=args.size)
    print(json.dumps(out, indent=2))
