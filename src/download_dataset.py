
import medmnist
from medmnist import INFO

data_flag = "pneumoniamnist"
info = INFO[data_flag]

DataClass = getattr(medmnist, info["python_class"])

print("RADIASENSE - DATASET LOADING")
print("-" * 40)

train_dataset = DataClass(
    split="train",
    download=False,
    root="./data"
)

val_dataset = DataClass(
    split="val",
    download=False,
    root="./data"
)

test_dataset = DataClass(
    split="test",
    download=False,
    root="./data"
)

print("Dataset loaded successfully!")
print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Testing images:", len(test_dataset))
print("Classes:", info["label"])
print("Image size:", train_dataset[0][0].size)
print("-" * 40)
print("RADIASENSE DATASET READY!")
