# src/train.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import wandb

from model import ConditionalUNet
# Assuming IMG_SIZE=128, transform are in dataset.py
from dataset import PolygonDataset, transform

# --- Hyperparameters ---
LEARNING_RATE = 1e-4
BATCH_SIZE = 16
EPOCHS = 50
DATASET_PATH = "dataset/dataset/"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- Main Training Function ---


def train():
    # 1. Initialize wandb
    wandb.init(
        project="polygon-coloring",
        mode="offline",
        config={
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "architecture": "ConditionalUNet",
            "dataset": "PolygonsV1",
        },
    )

    # 2. Load data
    train_dataset = PolygonDataset(
        root_dir=f"{DATASET_PATH}/training", transform=transform)
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_dataset = PolygonDataset(
        root_dir=f"{DATASET_PATH}/validation", transform=transform)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 3. Initialize model, loss, and optimizer
    model = ConditionalUNet(in_channels=4, out_channels=3).to(DEVICE)
    loss_fn = nn.L1Loss()  # L1Loss (MAE) is often better for image generation than MSE
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 4. Training loop
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        for input_img, color_vec, target_img in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            input_img = input_img.to(DEVICE)
            color_vec = color_vec.to(DEVICE)
            target_img = target_img.to(DEVICE)

            # Forward pass
            generated_img = model(input_img, color_vec)
            loss = loss_fn(generated_img, target_img)
            train_loss += loss.item()

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # 5. Validation and Logging
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for input_img, color_vec, target_img in val_loader:
                input_img = input_img.to(DEVICE)
                color_vec = color_vec.to(DEVICE)
                target_img = target_img.to(DEVICE)
                generated_img = model(input_img, color_vec)
                loss = loss_fn(generated_img, target_img)
                val_loss += loss.item()

        # Log metrics to wandb
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        wandb.log({"train_loss": avg_train_loss,
                  "val_loss": avg_val_loss, "epoch": epoch})

        # Log sample images to wandb (e.g., first batch of validation)
        wandb.log({
            "examples": [
                wandb.Image(input_img[i], caption="Input"),
                wandb.Image(generated_img[i], caption="Generated"),
                wandb.Image(target_img[i], caption="Ground Truth"),
            ] for i in range(min(4, BATCH_SIZE))  # Log 4 examples
        })

    # 6. Save model
    torch.save(model.state_dict(), "polygon_unet.pth")
    wandb.finish()


if __name__ == "__main__":
    train()
