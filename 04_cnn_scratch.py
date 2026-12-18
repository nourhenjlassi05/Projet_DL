
import tensorflow as tf

from tensorflow import keras

from tensorflow.keras import layers

from config import (
    MODELS_DIR,
    EPOCHS_CNN,
    IMG_SIZE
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

model = keras.Sequential([

    layers.Input(
        shape=(IMG_SIZE, IMG_SIZE, 3)
    ),

    layers.Rescaling(1./255),

    layers.Conv2D(
        32, 3,
        activation="relu"
    ),

    layers.MaxPooling2D(),

    layers.Conv2D(
        64, 3,
        activation="relu"
    ),

    layers.MaxPooling2D(),

    layers.Conv2D(
        128, 3,
        activation="relu"
    ),

    layers.MaxPooling2D(),

    layers.GlobalAveragePooling2D(),

    layers.Dense(
        128,
        activation="relu"
    ),

    layers.Dropout(0.4),

    layers.Dense(
        1,
        activation="sigmoid"
    )

])

model.compile(

    optimizer="adam",

    loss="binary_crossentropy",

    metrics=[
        "accuracy",
        keras.metrics.Precision(),
        keras.metrics.Recall()
    ]

)

callbacks = [

    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    ),

    keras.callbacks.ModelCheckpoint(
        MODELS_DIR / "cnn_scratch.keras",
        save_best_only=True
    )

]

history = model.fit(

    train_ds,

    validation_data=val_ds,

    epochs=EPOCHS_CNN,

    callbacks=callbacks

)

print("CNN entraîné avec succès !")
