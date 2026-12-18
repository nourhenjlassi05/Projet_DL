
import json

import tensorflow as tf

from tensorflow import keras

from config import (
    MODELS_DIR,
    RESULTS_DIR,
    EPOCHS_FINETUNE
)

from data_utils import (
    get_split_frames,
    make_dataset
)

train_df, val_df, test_df = get_split_frames()

train_ds = make_dataset(
    train_df,
    training=True
)

val_ds = make_dataset(val_df)

with open(
    RESULTS_DIR / "transfer_results.json"
) as f:

    results = json.load(f)

best_name = max(
    results,
    key=lambda name: results[name]["val_accuracy"]
)

print("Meilleur modèle :", best_name)

model = keras.models.load_model(
    results[best_name]["model_path"]
)

backbone = None

for layer in model.layers:

    if isinstance(layer, keras.Model):

        backbone = layer

        break

if backbone is None:
    raise RuntimeError("Backbone introuvable.")

backbone.trainable = True

for layer in backbone.layers[:-30]:

    layer.trainable = False

for layer in backbone.layers:

    if isinstance(
        layer,
        keras.layers.BatchNormalization
    ):

        layer.trainable = False

model.compile(

    optimizer=keras.optimizers.Adam(
        learning_rate=1e-5
    ),

    loss="binary_crossentropy",

    metrics=[
        "accuracy",
        keras.metrics.Recall()
    ]

)

model.fit(

    train_ds,

    validation_data=val_ds,

    epochs=EPOCHS_FINETUNE,

    callbacks=[
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=2,
            restore_best_weights=True
        )
    ]

)

model.save(
    MODELS_DIR / "best_transfer_finetuned.keras"
)

print("Fine-tuning terminé.")
