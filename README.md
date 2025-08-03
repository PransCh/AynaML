# 🖌️ Conditional UNet for Polygon Coloring

This project implements a **conditional UNet model** from scratch in **PyTorch**. The model takes a grayscale image of a polygon outline and a color name as input, and outputs an image of the polygon filled with the specified color. The entire training process is tracked using **Weights & Biases**.

---

## 📂 Project Structure

```
AynaML/
├── .gitignore          # Specifies files to be ignored by Git
├── data/
│   └── dataset/        # Contains the training and validation data
├── src/
│   ├── dataset.py      # PyTorch Dataset and DataLoader logic
│   ├── model.py        # Conditional UNet model implementation
│   ├── train.py        # Main training script
│   └── utils.py        # Helper functions (e.g., color mapping)
├── inference.ipynb     # Jupyter Notebook for testing the trained model
├── README.md           # This file
└── requirements.txt    # Project dependencies
```

---

## 🚀 Getting Started

### 1. Prerequisites

- Python 3.8+
- An NVIDIA GPU with CUDA support is recommended for training

### 2. Setup and Installation

Clone the repository:

```bash
git clone <your-repository-link>
cd AynaML
```

Create and activate a virtual environment:

```bash
# For Windows
python -m venv venv
.env\Scripts\ctivate

# For macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Log in to Weights & Biases:

```bash
wandb login
```

You will be prompted for your API key.

---

### 3. Usage

#### 🏋️ Training the Model

To start training the model, run the following command from the root directory:

```bash
python src/train.py
```

- The model will train for **50 epochs**
- Training progress, loss metrics, and sample outputs will be logged to your **Weights & Biases dashboard**
- Trained model weights will be saved as `polygon_unet.pth` in the root directory

> 💡 **Note on Network Issues**:  
If you encounter `ConnectionResetError` during training due to an unstable internet connection, enable wandb's offline mode:  
In `src/train.py`, change:
```python
wandb.init(project="polygon-coloring")
```
to:
```python
wandb.init(project="polygon-coloring", mode="offline")
```
After training, sync results using:
```bash
wandb sync wandb/latest-run
```

---

#### 🔍 Running Inference

To test the trained model on new images:

1. Ensure the `polygon_unet.pth` file is in the root directory.
2. Start the Jupyter Notebook server:

```bash
jupyter notebook
```

3. Open `inference.ipynb` and run all the cells.  
The notebook will:
- Load the model
- Process a sample polygon image with a specified color
- Display input and output side-by-side

---

## 🏛️ Model Architecture

The model is a **Conditional UNet**, designed for image-to-image translation.

### 🔧 UNet Design

- 4-level **encoder-decoder** structure with **skip connections**
- **Encoder**: (Conv → BatchNorm → ReLU) × 2 + MaxPool2d
- **Decoder**: ConvTranspose2d + concatenation with corresponding encoder features

### 🎨 Color Conditioning

- A color name (e.g., `"blue"`) is mapped to a normalized RGB vector, e.g., `[0.0, 0.0, 1.0]`
- This vector is tiled to shape `[3, H, W]`
- Concatenated with the grayscale input `[1, H, W]` → forms `[4, H, W]` tensor
- This allows the model to learn the association between shape and color from the start

---

## 🛠️ Hyperparameters

| Hyperparameter | Value         | Rationale                                                                 |
|----------------|---------------|---------------------------------------------------------------------------|
| Learning Rate  | `1e-4`        | Stable convergence; higher values led to unstable training                |
| Batch Size     | `16`          | Balanced gradient accuracy and memory usage                               |
| Optimizer      | `Adam`        | Effective default choice for CV tasks                                     |
| Loss Function  | `L1Loss`      | Produces sharper image outputs than MSE                                   |
| Epochs         | `50`          | Validation loss plateaued, indicating sufficient training                 |
| Image Size     | `128x128`     | Sufficient detail without high computational cost                         |
| UNet Features  | `[64, 128, 256, 512]` | Standard UNet feature hierarchy                                 |

---

## 💡 Key Learnings & Observations

- **Data Structure is Critical**  
  Early `KeyError` issues emphasized that data loading logic in `dataset.py` must match `data.json` exactly.

- **Direct RGB Conditioning Works Well**  
  Tiling and concatenating a 3-element RGB vector is simple and effective when the condition space is small (e.g., color names).

- **Visual Debugging is Essential**  
  Logging sample images to wandb each epoch helped catch issues like:
  - Incomplete polygon fills
  - Incorrect or bleeding colors

- **Failure Modes**  
  - Early training epochs showed struggles with sharp corners and complex polygons (e.g., stars)
  - Final model handled most cases well, but minor artifacts can still occur on sharp vertices

---

Feel free to contribute or suggest improvements! 🎉
