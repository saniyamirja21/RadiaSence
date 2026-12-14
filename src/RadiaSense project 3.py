import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
import os

# Page configuration
st.set_page_config(
    page_title="RadiaSence AI Dashboard",
    page_icon="🩻",
    layout="wide"
)

# Educational warning
st.title("🩻 RadiaSence")
st.subheader("Explainable AI for Educational X-ray Image Classification")

st.warning(
    "Educational demonstration only. This model is not validated "
    "for medical diagnosis or treatment decisions."
)

# CNN architecture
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


# Load trained model
@st.cache_resource
def load_model():
    model = PneumoniaCNN()
    model.load_state_dict(
        torch.load(
            "models/pneumonia_cnn.pth",
            map_location="cpu",
            weights_only=True
        )
    )
    model.eval()
    return model


model = load_model()

# Upload image
st.header("Upload an X-ray sample")

uploaded_file = st.file_uploader(
    "Choose a PNG or JPG image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("L")

    # Show uploaded image
    col1, col2 = st.columns(2)

    with col1:
        st.image(
            image,
            caption="Uploaded image",
            width=300
        )

    # Prepare image
    image = image.resize((28, 28))

    transform = transforms.ToTensor()
    input_tensor = transform(image).unsqueeze(0)

    # Prediction
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.softmax(output, dim=1)[0]

        predicted_class = int(torch.argmax(probabilities))
        confidence = float(probabilities[predicted_class]) * 100

    class_names = ["Normal", "Pneumonia"]

    with col2:
        st.subheader("Model output")
        st.write("Predicted class:", class_names[predicted_class])
        st.metric("Model confidence", f"{confidence:.2f}%")

        st.caption(
            "This score is the model's output, not a clinically "
            "validated probability."
        )

    st.subheader("Class scores")

    score_data = {
        "Normal": float(probabilities[0]),
        "Pneumonia": float(probabilities[1])
    }

    st.bar_chart(score_data)

    st.info(
        "The prediction is experimental and must not be used "
        "to assess a person's health."
    )

else:
    st.info("Upload an educational sample image to see the model output.")

# Project information
st.divider()

st.header("About RadiaSence")

st.write("""
RadiaSence is an educational AI project demonstrating:

- Chest X-ray image classification
- Convolutional Neural Networks
- Model evaluation
- Explainable AI using Grad-CAM
- Interactive Streamlit dashboard

Dataset: PneumoniaMNIST
Model: Custom CNN
Framework: PyTorch
""")

st.caption("RadiaSence | Educational AI Project")
