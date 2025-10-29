import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# --- Load class names (from ImageFolder or manually if needed) ---
class_names = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']  # Replace with your actual classes

# --- Device ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Define the model architecture ---
model = models.mobilenet_v2(pretrained=True)

# Freeze features
for param in model.features.parameters():
    param.requires_grad = False

# Re-define classifier (must match training)
model.classifier = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(model.last_channel, 128),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(128, len(class_names))
)

model = model.to(device)

# --- Load state dict ---
model.load_state_dict(torch.load("models/waste_classifier_6class.pth", map_location=device))
model.eval()

# --- Define preprocessing for prediction ---
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# --- Prediction function ---
def predict(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        _, predicted = torch.max(outputs, 1)
        return class_names[predicted.item()]

# --- Example usage ---
img_path = "OIP.jpeg"  # replace with your image
predicted_class = predict(img_path)
print("Predicted class:", predicted_class)
