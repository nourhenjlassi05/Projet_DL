
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Dataset
RAW_DIR = BASE_DIR / "dataset" / "raw"
EXTRACTED_DIR = BASE_DIR / "dataset" / "extracted"
DATASET_DIR = BASE_DIR / "dataset" / "final" / "cell_images"

# Résultats et modèles
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"

# Classes
CLASS_NAMES = ["Parasitized", "Uninfected"]

# Paramètres généraux
IMG_SIZE = 128
BATCH_SIZE = 16
SEED = 42

# Nombre d'époques
EPOCHS = 10
EPOCHS_CNN = 10
EPOCHS_TRANSFER = 5
EPOCHS_FINE_TUNING = 5
EPOCHS_FINETUNE = EPOCHS_FINE_TUNING
EPOCHS_VIT = 5

# Création des dossiers
for folder in [
    RAW_DIR,
    EXTRACTED_DIR,
    DATASET_DIR,
    RESULTS_DIR,
    MODELS_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)
