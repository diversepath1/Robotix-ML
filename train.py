import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
import os
import matplotlib.pyplot as plt
import copy
from torchvision.models import MobileNet_V2_Weights

# --- Settings ---
train_dir = 'dataset/train'
val_dir = 'dataset/val'
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 15
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PATIENCE = 4
weights = MobileNet_V2_Weights.DEFAULT


# --- Transforms (Augmentation + Normalization) ---
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

train_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.85, 1.0)),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

val_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

# --- Data Loaders ---
train_dataset = datasets.ImageFolder(train_dir, transform=train_transforms)
val_dataset = datasets.ImageFolder(val_dir, transform=val_transforms)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# --- Model ---
model = models.mobilenet_v2(weights=weights)

# Freeze feature extractor
for param in model.features.parameters():
    param.requires_grad = False

# Modify classifier
model.classifier = nn.Sequential(
    nn.Dropout(0.4),
    nn.Linear(model.last_channel, 128),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(128, len(train_dataset.classes))
)
model = model.to(DEVICE)

# --- Loss, Optimizer, Scheduler ---
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.classifier.parameters(), lr=1e-3)
scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)

# --- Training Function ---
def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, epochs, phase_name=""):
    best_model = copy.deepcopy(model.state_dict())
    best_acc = 0
    train_accs, val_accs, train_losses, val_losses = [], [], [], []
    patience_counter = 0

    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs} ({phase_name})")

        # Training phase
        model.train()
        running_loss, running_corrects = 0.0, 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            _, preds = torch.max(outputs, 1)
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels)

        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = running_corrects.double() / len(train_loader.dataset)
        train_losses.append(epoch_loss)
        train_accs.append(epoch_acc.item())

        # Validation phase
        model.eval()
        val_loss, val_corrects = 0.0, 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                _, preds = torch.max(outputs, 1)
                val_loss += loss.item() * inputs.size(0)
                val_corrects += torch.sum(preds == labels)

        val_epoch_loss = val_loss / len(val_loader.dataset)
        val_epoch_acc = val_corrects.double() / len(val_loader.dataset)
        val_losses.append(val_epoch_loss)
        val_accs.append(val_epoch_acc.item())

        print(f"Train Acc: {epoch_acc:.4f}, Val Acc: {val_epoch_acc:.4f}, LR: {optimizer.param_groups[0]['lr']:.6f}")

        scheduler.step(val_epoch_acc)

        # Early stopping
        if val_epoch_acc > best_acc:
            best_acc = val_epoch_acc
            best_model = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print("Early stopping triggered.")
                break

    model.load_state_dict(best_model)
    return model, train_accs, val_accs, train_losses, val_losses

# --- Train (Stage 1) ---
model, acc1, val_acc1, loss1, val_loss1 = train_model(
    model, train_loader, val_loader, criterion, optimizer, scheduler, EPOCHS, "Stage 1")

# --- Unfreeze last 6 layers ---
for name, param in list(model.features.named_parameters())[-6:]:
    param.requires_grad = True

# New optimizer and scheduler for fine-tuning
optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)
scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)

# --- Train (Stage 2 - Fine-tuning) ---
model, acc2, val_acc2, loss2, val_loss2 = train_model(
    model, train_loader, val_loader, criterion, optimizer, scheduler, 10, "Fine-tuning")

# --- Save model ---
os.makedirs("models", exist_ok=True)
torch.save(model.state_dict(), "models/waste_classifier_6class.pth")

# --- Plot and Save Training Curves ---
def plot_and_save_training(acc1, acc2, val_acc1, val_acc2, loss1, loss2, val_loss1, val_loss2, save_dir="plots"):
    os.makedirs(save_dir, exist_ok=True)

    def plot(metric1, metric2, val_metric1, val_metric2, name):
        plt.figure()
        plt.plot(metric1, label='Train ' + name)
        plt.plot(val_metric1, label='Val ' + name)
        if metric2:
            plt.plot(range(len(metric1), len(metric1)+len(metric2)), metric2, label='Train ' + name + ' (ft)')
            plt.plot(range(len(val_metric1), len(val_metric1)+len(val_metric2)), val_metric2, label='Val ' + name + ' (ft)')
        plt.title(name.capitalize() + " Over Epochs")
        plt.xlabel('Epoch')
        plt.ylabel(name.capitalize())
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(save_dir, f"{name}_plot.png"))
        plt.close()
        print(f"Saved: {name}_plot.png")

    plot(acc1, acc2, val_acc1, val_acc2, "accuracy")
    plot(loss1, loss2, val_loss1, val_loss2, "loss")

plot_and_save_training(acc1, acc2, val_acc1, val_acc2, loss1, loss2, val_loss1, val_loss2)
