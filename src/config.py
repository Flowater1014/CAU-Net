"""Physical parameters and training defaults for single-wavelength CAU-Net."""
import os
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS_DIR = os.path.join(PROJECT_ROOT, "datasets")
REAL_DATA_DIR = os.path.join(DATASETS_DIR, "real_data")
SAVE_DIR = os.path.join(PROJECT_ROOT, "save_dir")
DATA_DIR = os.path.join(DATASETS_DIR, "synthetic_dataset_1600.npz")
OUTPUT_DIR = os.path.join(SAVE_DIR, "caunet")
WAVELENGTH = 532e-9
PIXEL_SIZE = 1.67e-6
IMAGE_SIZE = 256
Nx = Ny = IMAGE_SIZE
lambd = np.array([WAVELENGTH])
k = 2 * np.pi / lambd
dx = PIXEL_SIZE
fx = np.linspace(-1/(2*dx), 1/(2*dx)-1/(Nx*dx), Nx)
fy = np.linspace(-1/(2*dx), 1/(2*dx)-1/(Ny*dx), Ny)
FX, FY = np.meshgrid(fx, fy)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FOLD_ITERS = 7
CBAM_RATIO = 8
BATCH_SIZE = 4
LEARNING_RATE = 1e-4
EPOCHS = 200
LR_GAMMA = 0.98
NUM_WORKERS = 0  # Portable default for Windows and Linux.
NUM_TRAIN_SAMPLES = 1200
NUM_VAL_SAMPLES = 200
NUM_TEST_SAMPLES = 200
Z_LOW = 1.5
Z_HIGH = 3.0
WEIGHT_AMP = WEIGHT_PHS = WEIGHT_DIFF = 1.0
