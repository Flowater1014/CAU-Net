import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from src.config import DEVICE
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASETS_DIR = os.path.join(BASE_DIR, '..', 'datasets')
REF_CONFIGS = {'u2os': {'mat_path': os.path.join(DATASETS_DIR, 'reference_u2os.mat'), 'amp_key': 'amp', 'phs_key': 'phs', 'shape': (2560, 2160)}}
PATCH_SIZE = 256
MARGIN = 100
SPLIT_RATIO = (8, 1, 1)
NATURAL_IMG_DIR = os.path.join(DATASETS_DIR, 'pinet_1600')
NATURAL_IMG_NUM = 1600
BATCH_SIZE = 8
EPOCHS = 200
LR = 0.001
LR_GAMMA = 0.98
N_TRAIN_GEN = 1200
N_VAL_GEN = 200
N_TEST_GEN = 200

def get_unet_data_dir(ref_name):
    return os.path.join(BASE_DIR, f'reference_patches_{ref_name}')

def get_ckpt_dir(ref_name):
    return os.path.join(BASE_DIR, 'ckpts')

def get_output_dataset_dir(ref_name):
    return os.path.join(DATASETS_DIR, f'synthetic_dataset_{ref_name}')
