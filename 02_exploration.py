
import matplotlib.pyplot as plt

from PIL import Image

from config import RESULTS_DIR, CLASS_NAMES

from data_utils import collect_image_table

df = collect_image_table()

print("Nombre total d'images :", len(df))

print("\nRépartition des classes :")

print(df["class_name"].value_counts())

# Distribution des classes

counts = df["class_name"].value_counts()

plt.figure(figsize=(8, 5))

counts.plot(kind="bar")

plt.title("Distribution des images Malaria")

plt.xlabel("Classes")

plt.ylabel("Nombre d'images")

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "class_distribution.png"
)

plt.show()

# Affichage d'exemples

fig, axes = plt.subplots(
    2, 4,
    figsize=(12, 6)
)

for row, class_name in enumerate(CLASS_NAMES):

    samples = df[
        df.class_name == class_name
    ].sample(4, random_state=42)

    for col, (_, item) in enumerate(samples.iterrows()):

        image = Image.open(item.path).convert("RGB")

        axes[row, col].imshow(image)

        axes[row, col].set_title(class_name)

        axes[row, col].axis("off")

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "sample_images.png"
)

plt.show()
