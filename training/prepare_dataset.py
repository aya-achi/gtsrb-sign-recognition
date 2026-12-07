import os
import cv2
import numpy as np

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from app.core.config import IMG_SIZE

def convert_split(split_name):

    dataset_path = f"dataset/{split_name}"

    print(f"\n📂 Loading {split_name} dataset...")

    images = []
    labels = []

    classes = os.listdir(dataset_path)

    print(f"✅ Found {len(classes)} classes")

    for idx, label in enumerate(classes):

        class_path = os.path.join(dataset_path, label)

        if not os.path.isdir(class_path):
            continue

        print(f"➡️ Processing class {label} ({idx+1}/{len(classes)})")

        for img_name in os.listdir(class_path):

            img_path = os.path.join(class_path, img_name)

            try:
                img = cv2.imread(img_path)

                if img is None:
                    continue

                img = cv2.resize(img, IMG_SIZE)

                images.append(img)
                labels.append(int(label))

            except Exception as e:
                print("❌ Error:", e)

    X = np.array(images)
    y = np.array(labels)

    np.save(f"dataset/{split_name}/{split_name}_images.npy", X)
    np.save(f"dataset/{split_name}/{split_name}_labels.npy", y)

    print("\n✅ DATASET CONVERTED")
    print("Images:", X.shape)
    print("Labels:", y.shape)


convert_split("train")
convert_split("validation")
convert_split("test")