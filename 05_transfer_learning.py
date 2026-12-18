
import json

import tensorflow as tf

from tensorflow import keras

from tensorflow.keras import layers

from config import (
    MODELS_DIR,
    RESULTS_DIR,
    IMG_SIZE,
    EPOCHS_TRANSFER
)

from data_utils import (
    get_split_frames,
    make_dataset,
    set_seed
)

set_seed()

train_df, val_df, test_df = get_split_frames()

train_ds = make_dataset(
    train_df,
    training=True
)

val_ds = make_dataset(val_df)


def build_model(architecture):

    if architecture == "ResNet50":

        base = keras.applications.ResNet50(
            weights="imagenet",
            include_top=False,
            input_shape=(IMG_SIZE, IMG_SIZE, 3)
        )

        preprocess = (
            keras.applications.resnet50.preprocess_input
        )

    else:

        base = keras.applications.MobileNetV2(
            weights="imagenet",
            include_top=False,
            input_shape=(IMG_SIZE, IMG_SIZE, 3)
        )

        preprocess = (
            keras.applications.mobilenet_v2.preprocess_input
        )

    base.trainable = False

    inputs = keras.Input(
        shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    x = layers.Lambda(preprocess)(inputs)

    x = base(x, training=False)

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(
        128,
        activation="relu"
    )(x)

    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(
        1,
        activation="sigmoid"
    )(x)

    model = keras.Model(
        inputs,
        outputs
    )

    model.compile(

        optimizer=keras.optimizers.Adam(1e-3),

        loss="binary_crossentropy",

        metrics=[
            "accuracy",
            keras.metrics.Recall(name="recall")
        ]

    )

    return model


results = {}

for architecture in ["ResNet50", "MobileNetV2"]:

    print("\nEntraînement :", architecture)

    model = build_model(architecture)

    model_path = (
        MODELS_DIR /
        f"{architecture.lower()}_frozen.keras"
    )

    callbacks = [

        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=2,
            restore_best_weights=True
        ),

        keras.callbacks.ModelCheckpoint(
            model_path,
            save_best_only=True
        )

    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_TRANSFER,
        callbacks=callbacks
    )

    loss, accuracy, recall = model.evaluate(
        val_ds,
        verbose=0
    )

    results[architecture] = {
        "val_accuracy": float(accuracy),
        "val_recall": float(recall),
        "model_path": str(model_path)
    }

    print(results[architecture])


with open(
    RESULTS_DIR / "transfer_results.json",
    "w"
) as f:

    json.dump(
        results,
        f,
        indent=4
    )

print("Comparaison terminée.")
