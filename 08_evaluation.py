
import json

import numpy as np
import pandas as pd
import tensorflow as tf

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from config import (
    MODELS_DIR,
    RESULTS_DIR,
    CLASS_NAMES
)

from data_utils import (
    get_split_frames,
    make_dataset
)

train_df, val_df, test_df = get_split_frames()

# Sélection du meilleur modèle sur validation.
candidates = []

model_files = [
    "cnn_scratch.keras",
    "resnet50_frozen.keras",
    "mobilenetv2_frozen.keras",
    "best_transfer_finetuned.keras"
]

for filename in model_files:

    path = MODELS_DIR / filename

    if not path.exists():
        continue

    model = tf.keras.models.load_model(path)

    val_loss, val_accuracy, *_ = model.evaluate(
        make_dataset(val_df),
        verbose=0
    )

    candidates.append({
        "name": filename,
        "path": str(path),
        "accuracy": float(val_accuracy)
    })

if not candidates:
    raise FileNotFoundError(
        "Aucun modèle entraîné disponible."
    )

best = max(
    candidates,
    key=lambda x: x["accuracy"]
)

print("Modèle sélectionné :", best["name"])

model = tf.keras.models.load_model(
    best["path"]
)

# Évaluation finale sur le test.
test_ds = make_dataset(test_df)

y_true = test_df["label"].values

probabilities = model.predict(
    test_ds
).reshape(-1)

y_pred = (
    probabilities >= 0.5
).astype(int)

print(
    classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES
    )
)

# Matrice de confusion.

cm = confusion_matrix(
    y_true,
    y_pred
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES
)

plt.xlabel("Prédiction")

plt.ylabel("Vraie classe")

plt.title("Confusion Matrix")

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "confusion_matrix.png"
)

plt.show()

# Métriques.

metrics = {

    "Accuracy": accuracy_score(
        y_true,
        y_pred
    ),

    "Precision": precision_score(
        y_true,
        y_pred,
        average="macro"
    ),

    "Recall": recall_score(
        y_true,
        y_pred,
        average="macro"
    ),

    "F1-score": f1_score(
        y_true,
        y_pred,
        average="macro"
    ),

    "AUC": roc_auc_score(
        y_true,
        probabilities
    )

}

print("\nMétriques finales :")

for name, value in metrics.items():

    print(name, ":", round(value, 4))

pd.DataFrame(
    [metrics]
).to_csv(
    RESULTS_DIR / "final_metrics.csv",
    index=False
)

with open(
    RESULTS_DIR / "selected_model.json",
    "w"
) as f:

    json.dump(best, f, indent=4)

print("\nÉvaluation terminée.")
