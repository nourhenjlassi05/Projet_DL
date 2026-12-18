
import zipfile
from pathlib import Path

from config import RAW_DIR, EXTRACTED_DIR

zip_files = list(RAW_DIR.glob("*.zip"))

if not zip_files:
    raise FileNotFoundError(
        f"Aucun fichier ZIP trouvé dans : {RAW_DIR}"
    )

zip_path = zip_files[0]

print("Archive :", zip_path.name)

# Extraction
with zipfile.ZipFile(zip_path, "r") as archive:
    archive.extractall(EXTRACTED_DIR)

print("Extraction terminée !")

# Recherche des deux dossiers de classes
found = None

for folder in [EXTRACTED_DIR] + list(EXTRACTED_DIR.rglob("*")):

    if not folder.is_dir():
        continue

    children = {
        item.name.lower()
        for item in folder.iterdir()
        if item.is_dir()
    }

    if {"parasitized", "uninfected"}.issubset(children):
        found = folder
        break

if found is None:

    print("\nStructure des dossiers extraits :")

    for item in EXTRACTED_DIR.rglob("*"):
        if item.is_dir():
            print(item)

    raise FileNotFoundError(
        "\nDossiers Parasitized et Uninfected introuvables. "
        "Vérifiez la structure affichée ci-dessus."
    )

print("\nDataset trouvé avec succès !")
print("Chemin :", found)
print("Classes :", ["Parasitized", "Uninfected"])
