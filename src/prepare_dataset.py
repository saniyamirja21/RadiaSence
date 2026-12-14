
import numpy as np
from medmnist import PneumoniaMNIST

print("RADIASENSE - DATA PREPARATION")
print("-" * 40)

train_data = PneumoniaMNIST(
    split="train",
    download=False,
    root="./data"
)

val_data = PneumoniaMNIST(
    split="val",
    download=False,
    root="./data"
)

test_data = PneumoniaMNIST(
    split="test",
    download=False,
    root="./data"
)

print("Training samples:", len(train_data))
print("Validation samples:", len(val_data))
print("Testing samples:", len(test_data))

image, label = train_data[0]

print("Image size:", image.size)
print("Image mode:", image.mode)
print("Sample label:", label)

print("-" * 40)
print("DATA PREPARATION COMPLETED!")
