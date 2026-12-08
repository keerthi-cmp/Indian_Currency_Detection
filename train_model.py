
from pathlib import Path

import cv2
import numpy as np
import joblib
import tensorflow as tf

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

DATA_DIR = Path("dataset/data/data")
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    print("Indian Currency Authenticity Detection")
    print("--------------------------------------")

    image_paths = []
    labels = []

    for class_name, label in [("fake", 0), ("real", 1)]:
        folder = DATA_DIR / class_name

        if not folder.exists():
            raise FileNotFoundError(
                f"Folder not found: {folder.resolve()}"
            )

        files = sorted(
            path
            for path in folder.rglob("*")
            if path.is_file()
            and path.suffix.lower() in VALID_EXTENSIONS
        )

        print(f"{class_name.upper()} images: {len(files)}")
        image_paths.extend(files)
        labels.extend([label] * len(files))

    if not image_paths or len(set(labels)) != 2:
        raise ValueError(
            "Both real and fake folders must contain images."
        )

    print("\nLoading MobileNetV2 feature extractor...")

    feature_extractor = MobileNetV2(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(224, 224, 3),
    )
    feature_extractor.trainable = False

    features_list = []
    labels_list = []
    batch_images = []
    batch_labels = []
    skipped = 0
    total = len(image_paths)

    print("\nExtracting features. Please wait...")

    for index, (path, label) in enumerate(
        zip(image_paths, labels), start=1
    ):
        image = cv2.imread(str(path))

        if image is None:
            skipped += 1
            continue

        image = cv2.resize(image, IMAGE_SIZE)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        batch_images.append(image)
        batch_labels.append(label)

        if len(batch_images) >= BATCH_SIZE or index == total:
            batch = np.asarray(batch_images, dtype=np.float32)
            batch = preprocess_input(batch)

            features = feature_extractor.predict(
                batch, verbose=0
            )

            features_list.append(features)
            labels_list.extend(batch_labels)

            batch_images.clear()
            batch_labels.clear()

        if index % 200 == 0 or index == total:
            print(f"Processed {index}/{total} images")

    if not features_list:
        raise ValueError("No readable images were found.")

    X = np.concatenate(features_list, axis=0)
    y = np.asarray(labels_list, dtype=np.int32)

    print(f"\nReadable images: {len(y)}")
    print(f"Unreadable images skipped: {skipped}")
    print(f"Feature vector length: {X.shape[1]}")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print("\nTraining the SVM classifier...")

    svm_model = make_pipeline(
        StandardScaler(),
        LinearSVC(
            class_weight="balanced",
            max_iter=10000,
            random_state=42,
        ),
    )

    svm_model.fit(X_train, y_train)
    predictions = svm_model.predict(X_test)

    print("\n========== TEST RESULTS ==========")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Fake", "Real"],
            zero_division=0,
        )
    )

    print("Confusion matrix (rows=true, columns=predicted):")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))

    joblib.dump(svm_model, "currency_svm.joblib")

    print("\nSaved model: currency_svm.joblib")
    print("Training and evaluation completed.")
    print(
        "This is an academic image-based screening prototype, "
        "not official currency authentication."
    )


if __name__ == "__main__":
    main()
