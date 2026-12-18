
import tensorflow as tf
import keras_hub

from tensorflow import keras

from config import (
    MODELS_DIR,
    EPOCHS_VIT
)

from data_utils import (
    get_split_frames,
    make_dataset,
    set_seed
)

set_seed()

train_df, val_df, test_df = get_split_frames()

# Le preset ViT attend des images 224 x 224.
# Pour ce script, on prépare donc un dataset spécifique.

def make_vit_dataset(df, training=False):

    paths = df["path"].values
    labels = df["label"].values.astype("int32")

    ds = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:

        ds = ds.shuffle(
            len(df),
            seed=42
        )

    def load_image(path, label):

        image = tf.io.read_file(path)

        image = tf.io.decode_image(
            image,
            channels=3,
            expand_animations=False
        )

        image.set_shape([None, None, 3])

        image = tf.image.resize(
            image,
            (224, 224)
        )

        return image, label

    ds = ds.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    return ds.batch(8).prefetch(tf.data.AUTOTUNE)


train_ds = make_vit_dataset(
    train_df,
    training=True
)

val_ds = make_vit_dataset(val_df)

model = keras_hub.models.ImageClassifier.from_preset(
    "vit_base_patch16_224_imagenet",
    num_classes=2
)

model.backbone.trainable = False

model.compile(

    optimizer=keras.optimizers.Adam(1e-4),

    loss=keras.losses.SparseCategoricalCrossentropy(
        from_logits=True
    ),

    metrics=["accuracy"]

)

model.fit(

    train_ds,

    validation_data=val_ds,

    epochs=EPOCHS_VIT

)

model.save(
    MODELS_DIR / "vit.keras"
)

print("Vision Transformer entraîné.")
