
import json

import numpy as np
import tensorflow as tf

from PIL import Image

from config import RESULTS_DIR, CLASS_NAMES

with open(
    RESULTS_DIR / "selected_model.json"
) as f:

    selected = json.load(f)

model = tf.keras.models.load_model(
    selected["path"]
)

image_path = input(
    "Entrez le chemin de votre image : "
).strip().strip('"')

image = Image.open(
    image_path
).convert("RGB")

image = image.resize((128, 128))

array = np.asarray(
    image,
    dtype=np.float32
)

array = np.expand_dims(
    array,
    axis=0
)

prediction = model.predict(
    array
)

probability = float(
    prediction.reshape(-1)[0]
)

if probability >= 0.5:

    print("Classe prédite : Uninfected")

else:

    print("Classe prédite : Parasitized")

print("Score :", round(max(
    probability,
    1 - probability
) * 100, 2), "%")

print(
    "Attention : résultat pédagogique, "
    "ce n'est pas un diagnostic médical."
)
