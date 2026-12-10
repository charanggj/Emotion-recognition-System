import os
import json
import random
import math
from typing import Tuple, List

import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt

# Emotion classes and folder names
EMOTION_CLASSES = [
    "attentive_focused",
    "interested_curious",
    "happy_satisfied",
    "excited_motivated",
    "confident",
    "neutral_calm",
    "thinking_reflective",
    "confused",
    "frustrated",
    "bored",
    "tired_sleepy",
    "distracted",
    "disinterested_unmotivated",
    "anxious_nervous",
]

RNG = np.random.default_rng(42)


def _rand_color(lo=120, hi=255):
    return int(RNG.integers(lo, hi)), int(RNG.integers(lo, hi)), int(RNG.integers(lo, hi))


def draw_face(img: np.ndarray, emotion: str) -> np.ndarray:
    h, w = img.shape[:2]
    center = (w // 2 + int(RNG.integers(-5, 6)), h // 2 + int(RNG.integers(-5, 6)))
    radius = min(h, w) // 3

    # Face background
    face_color = (RNG.integers(180, 230), RNG.integers(200, 240), RNG.integers(180, 230))
    cv2.circle(img, center, radius, tuple(map(int, face_color)), thickness=-1)

    # Eyes positions
    eye_y = center[1] - radius // 3 + int(RNG.integers(-3, 4))
    eye_dx = radius // 2
    left_eye = (center[0] - eye_dx, eye_y)
    right_eye = (center[0] + eye_dx, eye_y)

    # Base eye size
    eye_size = max(2, radius // 10)

    # Eyebrows base
    brow_y = eye_y - eye_size * 2

    # Mouth base
    mouth_y = center[1] + radius // 3
    mouth_w = radius

    # Emotion-driven modifiers
    def draw_eyes(style="normal"):
        if style == "closed":
            cv2.line(img, (left_eye[0]-eye_size, left_eye[1]), (left_eye[0]+eye_size, left_eye[1]), (0, 0, 0), 2)
            cv2.line(img, (right_eye[0]-eye_size, right_eye[1]), (right_eye[0]+eye_size, right_eye[1]), (0, 0, 0), 2)
        elif style == "wide":
            cv2.circle(img, left_eye, eye_size+1, (255, 255, 255), -1)
            cv2.circle(img, right_eye, eye_size+1, (255, 255, 255), -1)
            cv2.circle(img, left_eye, max(1, eye_size//2), (0, 0, 0), -1)
            cv2.circle(img, right_eye, max(1, eye_size//2), (0, 0, 0), -1)
        else:
            cv2.circle(img, left_eye, eye_size, (255, 255, 255), -1)
            cv2.circle(img, right_eye, eye_size, (255, 255, 255), -1)
            cv2.circle(img, left_eye, max(1, eye_size//2), (0, 0, 0), -1)
            cv2.circle(img, right_eye, max(1, eye_size//2), (0, 0, 0), -1)

    def draw_brows(angle=0, gap=0):
        # Draw simple angled eyebrows
        length = eye_size * 3
        offset = int(math.tan(math.radians(angle)) * length / 2)
        # Left brow
        p1 = (left_eye[0]-length//2, brow_y - offset - gap)
        p2 = (left_eye[0]+length//2, brow_y + offset - gap)
        cv2.line(img, p1, p2, (0, 0, 0), 2)
        # Right brow
        p3 = (right_eye[0]-length//2, brow_y + offset - gap)
        p4 = (right_eye[0]+length//2, brow_y - offset - gap)
        cv2.line(img, p3, p4, (0, 0, 0), 2)

    def draw_mouth(style="neutral"):
        if style == "smile":
            cv2.ellipse(img, (center[0], mouth_y), (mouth_w//2, eye_size*2), 0, 0, 180, (0,0,0), 2)
        elif style == "big_smile":
            cv2.ellipse(img, (center[0], mouth_y), (mouth_w//2, eye_size*2), 0, 0, 180, (0,0,0), 3)
        elif style == "frown":
            cv2.ellipse(img, (center[0], mouth_y+eye_size), (mouth_w//2, eye_size*2), 0, 180, 360, (0,0,0), 2)
        elif style == "open":
            cv2.ellipse(img, (center[0], mouth_y), (mouth_w//3, eye_size*2), 0, 0, 360, (0,0,0), 2)
            cv2.ellipse(img, (center[0], mouth_y), (mouth_w//3-2, eye_size*2-2), 0, 0, 360, (50,50,50), -1)
        else:
            cv2.line(img, (center[0]-mouth_w//3, mouth_y), (center[0]+mouth_w//3, mouth_y), (0,0,0), 2)

    # Emotion mapping
    if emotion in ("attentive_focused", "neutral_calm"):
        draw_eyes("normal")
        draw_brows(angle=0)
        draw_mouth("neutral")
    elif emotion == "interested_curious":
        draw_eyes("wide")
        draw_brows(angle=-20, gap=2)
        draw_mouth("smile")
    elif emotion == "happy_satisfied":
        draw_eyes("normal")
        draw_brows(angle=-10)
        draw_mouth("smile")
    elif emotion == "excited_motivated":
        draw_eyes("wide")
        draw_brows(angle=-25)
        draw_mouth("big_smile")
    elif emotion == "confident":
        draw_eyes("normal")
        draw_brows(angle=-5)
        draw_mouth("smile")
    elif emotion == "thinking_reflective":
        # looking slightly upward
        up_left = (left_eye[0], left_eye[1]-2)
        up_right = (right_eye[0], right_eye[1]-2)
        cv2.circle(img, up_left, eye_size, (255,255,255), -1)
        cv2.circle(img, up_right, eye_size, (255,255,255), -1)
        cv2.circle(img, up_left, max(1, eye_size//2), (0,0,0), -1)
        cv2.circle(img, up_right, max(1, eye_size//2), (0,0,0), -1)
        draw_brows(angle=10)
        draw_mouth("neutral")
    elif emotion == "confused":
        draw_eyes("normal")
        draw_brows(angle=25)
        draw_mouth("open")
    elif emotion == "frustrated":
        draw_eyes("normal")
        draw_brows(angle=35)
        draw_mouth("frown")
    elif emotion == "bored":
        draw_eyes("closed")
        draw_brows(angle=0)
        draw_mouth("neutral")
    elif emotion == "tired_sleepy":
        draw_eyes("closed")
        draw_brows(angle=10)
        draw_mouth("frown")
    elif emotion == "distracted":
        # pupils looking aside
        cv2.circle(img, left_eye, eye_size, (255,255,255), -1)
        cv2.circle(img, right_eye, eye_size, (255,255,255), -1)
        side = 2
        cv2.circle(img, (left_eye[0]+side, left_eye[1]), max(1, eye_size//2), (0,0,0), -1)
        cv2.circle(img, (right_eye[0]+side, right_eye[1]), max(1, eye_size//2), (0,0,0), -1)
        draw_brows(angle=0)
        draw_mouth("neutral")
    elif emotion == "disinterested_unmotivated":
        draw_eyes("normal")
        draw_brows(angle=0)
        draw_mouth("frown")
    elif emotion == "anxious_nervous":
        draw_eyes("wide")
        draw_brows(angle=30, gap=3)
        draw_mouth("open")
    else:
        draw_eyes("normal")
        draw_brows(angle=0)
        draw_mouth("neutral")

    # Random small rotations and noise
    angle = float(RNG.normal(0, 5))
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    if RNG.random() < 0.3:
        img = cv2.GaussianBlur(img, (5,5), 0)

    noise = RNG.normal(0, 8, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return img


def generate_sample(image_size: int, emotion: str) -> np.ndarray:
    bg = np.full((image_size, image_size, 3), _rand_color(180, 255), dtype=np.uint8)
    img = draw_face(bg, emotion)
    return img


def ensure_dataset(root: str, per_class: int = 100, image_size: int = 128) -> None:
    os.makedirs(root, exist_ok=True)
    for cls in EMOTION_CLASSES:
        cls_dir = os.path.join(root, cls)
        os.makedirs(cls_dir, exist_ok=True)
        # count existing
        existing = len([f for f in os.listdir(cls_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        to_make = max(0, per_class - existing)
        for i in range(to_make):
            img = generate_sample(image_size, cls)
            path = os.path.join(cls_dir, f"{cls}_{existing+i:04d}.png")
            cv2.imwrite(path, img)


def build_model(input_shape: Tuple[int, int, int], num_classes: int) -> tf.keras.Model:
    base = MobileNetV2(include_top=False, weights=None, input_shape=input_shape)
    base.trainable = True
    x = layers.Input(shape=input_shape)
    y = base(x, training=True)
    y = layers.GlobalAveragePooling2D()(y)
    y = layers.Dropout(0.3)(y)
    outputs = layers.Dense(num_classes, activation='softmax')(y)
    model = models.Model(inputs=x, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


def plot_history(history: tf.keras.callbacks.History, out_path: str):
    hist = history.history
    epochs = range(1, len(hist['loss']) + 1)
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.plot(epochs, hist['loss'], label='train')
    plt.plot(epochs, hist.get('val_loss', []), label='val')
    plt.title('Loss')
    plt.legend()
    plt.subplot(1,2,2)
    plt.plot(epochs, hist['accuracy'], label='train')
    plt.plot(epochs, hist.get('val_accuracy', []), label='val')
    plt.title('Accuracy')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def train(
    dataset_dir: str,
    model_dir: str,
    image_size: int = 128,
    batch_size: int = 32,
    epochs: int = 10,
    per_class: int = 120,
):
    ensure_dataset(dataset_dir, per_class=per_class, image_size=image_size)

    datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.05,
        zoom_range=0.1,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    train_gen = datagen.flow_from_directory(
        dataset_dir,
        target_size=(image_size, image_size),
        batch_size=batch_size,
        class_mode='categorical',
        subset='training',
        shuffle=True
    )
    val_gen = datagen.flow_from_directory(
        dataset_dir,
        target_size=(image_size, image_size),
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )

    model = build_model((image_size, image_size, 3), num_classes=len(train_gen.class_indices))

    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5, verbose=1),
        tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, verbose=1),
    ]

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        callbacks=callbacks
    )

    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, 'emotion_model.h5')
    model.save(model_path)

    # Save labels mapping (index -> class)
    class_indices = train_gen.class_indices  # dict class -> index
    inv = {int(v): k for k, v in class_indices.items()}
    with open(os.path.join(model_dir, 'labels.json'), 'w') as f:
        json.dump(inv, f, indent=2)

    # Save training curves
    plot_history(history, os.path.join(model_dir, 'training_curves.png'))

    print(f"Saved model to {model_path}")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Train Classroom Emotion Detection model with synthetic data')
    parser.add_argument('--dataset_dir', default=os.path.join(os.path.dirname(__file__), 'dataset'))
    parser.add_argument('--model_dir', default=os.path.join(os.path.dirname(__file__), 'model'))
    parser.add_argument('--image_size', type=int, default=128)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--per_class', type=int, default=120, help='images per class to generate')
    args = parser.parse_args()

    train(
        dataset_dir=args.dataset_dir,
        model_dir=args.model_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        per_class=args.per_class,
    )
