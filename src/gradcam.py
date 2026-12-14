
import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from medmnist import PneumoniaMNIST

# Settings
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs("outputs", exist_ok=True)

# Same CNN architecture used during training
class PneumoniaCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


print("RADIASENSE - GRAD-CAM EXPLAINABILITY")
print("-" * 45)

# Load trained model
model = PneumoniaCNN().to(DEVICE)

model.load_state_dict(
    torch.load(
        "models/pneumonia_cnn.pth",
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()

# Load one test image
dataset = PneumoniaMNIST(
    split="test",
    transform=transforms.ToTensor(),
    download=False,
    root="./data"
)

image, label = dataset[0]

input_tensor = image.unsqueeze(0).to(DEVICE)
input_tensor.requires_grad_()

# Get prediction and gradients
activation = None
gradient = None

def forward_hook(module, input, output):
    global activation
    activation = output

def backward_hook(module, grad_input, grad_output):
    global gradient
    gradient = grad_output[0]

target_layer = model.features[6]

forward_handle = target_layer.register_forward_hook(forward_hook)
backward_handle = target_layer.register_full_backward_hook(backward_hook)

model.zero_grad()

output = model(input_tensor)
predicted_class = output.argmax(dim=1).item()

score = output[0, predicted_class]
score.backward()

# Calculate Grad-CAM heatmap
weights = gradient.mean(dim=(2, 3), keepdim=True)

cam = torch.sum(weights * activation, dim=1)
cam = torch.relu(cam)

cam = cam.squeeze().detach().cpu().numpy()

if cam.max() > 0:
    cam = cam / cam.max()

# Remove hooks
forward_handle.remove()
backward_handle.remove()

# Resize heatmap to image dimensions
import cv2

heatmap = cv2.resize(cam, (28, 28))

original_image = image.squeeze().numpy()

# Display original image and heatmap
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

axes[0].imshow(original_image, cmap="gray")
axes[0].set_title("Original X-ray")
axes[0].axis("off")

axes[1].imshow(heatmap, cmap="jet")
axes[1].set_title("Grad-CAM Heatmap")
axes[1].axis("off")

axes[2].imshow(original_image, cmap="gray")
axes[2].imshow(heatmap, cmap="jet", alpha=0.45)
axes[2].set_title("Heatmap Overlay")
axes[2].axis("off")

class_names = ["Normal", "Pneumonia"]

actual_label = int(label[0])

fig.suptitle(
    f"Predicted: {class_names[predicted_class]} | "
    f"Dataset Label: {class_names[actual_label]}"
)

plt.tight_layout()

plt.savefig(
    "outputs/gradcam_visualization.png",
    dpi=300
)

plt.show()

print("\nGrad-CAM visualization saved!")
print("File: outputs/gradcam_visualization.png")
print("RADIASENSE GRAD-CAM COMPLETED!")
