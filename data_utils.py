
import os
import random

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split

from config import (
    DATASET_DIR,
    RESULTS_DIR,
    CLASS_NAMES,
    SEED,
    IMG_SIZE,
    BATCH_SIZE
)

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)


def find_dataset_dir():
    """Retourne directement le dossier contenant les deux classes."""

    base = DATASET_DIR

    if not base.exists():
        raise FileNotFoundError(
            f"Le dossier du dataset n'existe pas : {base}"
        )

    missing = [
        name for name in CLASS_NAMES
        if not (base / name).is_dir()
    ]

    if missing:
        raise FileNotFoundError(
            f"Dossiers manquants dans {base} : {missing}"
        )

    return str(base)


def collect_image_table():
    base = find_dataset_dir()
    rows = []

    for label, class_name in enumerate(CLASS_NAMES):
        class_dir = os.path.join(base, class_name)

        for name in os.listdir(class_dir):
            if name.lower().endswith(IMAGE_EXTENSIONS):
                rows.append({
                    "path": os.path.join(class_dir, name),
                    "label": label,
                    "class_name": class_name
                })

    if not rows:
        raise ValueError("Aucune image trouvée dans le dataset.")

    return pd.DataFrame(rows)


def make_splits():
    manifest = RESULTS_DIR / "data_splits.csv"

    if manifest.exists():
        df = pd.read_csv(manifest)

        if df["path"].map(os.path.exists).all():
            return df

    df = collect_image_table()

    train, temp = train_test_split(
        df,
        test_size=0.30,
        random_state=SEED,
        stratify=df["label"]
    )

    val, test = train_test_split(
        temp,
        test_size=0.50,
        random_state=SEED,
        stratify=temp["label"]
    )

    train = train.assign(split="train")
    val = val.assign(split="validation")
    test = test.assign(split="test")

    result = pd.concat(
        [train, val, test],
        ignore_index=True
    )

    result.to_csv(manifest, index=False)

    return result


def get_split_frames():
    df = make_splits()

    train = df[df.split == "train"]
    val = df[df.split == "validation"]
    test = df[df.split == "test"]

    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True)
    )


def decode_image(path, label):
    image = tf.io.read_file(path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(
        image,
        (IMG_SIZE, IMG_SIZE)
    )

    image = tf.cast(image, tf.float32)

    return image, tf.cast(label, tf.int32)


def make_dataset(df, training=False):
    paths = df["path"].values
    labels = df["label"].values.astype("int32")

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        dataset = dataset.shuffle(
            len(df),
            seed=SEED
        )

    dataset = dataset.map(
        decode_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset
