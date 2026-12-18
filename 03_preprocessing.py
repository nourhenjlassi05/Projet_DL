
from data_utils import get_split_frames

train, val, test = get_split_frames()

print("Nombre d'images Train :", len(train))

print("Nombre d'images Validation :", len(val))

print("Nombre d'images Test :", len(test))

print("\nRépartition terminée.")

print("Train : 70%")

print("Validation : 15%")

print("Test : 15%")

print("\nLes divisions sont enregistrées dans results/data_splits.csv")
