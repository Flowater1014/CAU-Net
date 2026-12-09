import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

from src.config import DEVICE

device = DEVICE


def ASM_forward(obj, TF):
    objFT = torch.fft.fftshift(torch.fft.fft2(obj))
    propfield = torch.fft.ifft2(torch.fft.ifftshift(objFT * TF))
    return propfield


def diff_compute(label_tensor, TF_torch):
    label_tensor = label_tensor.to(device)
    Det_field = ASM_forward(label_tensor, TF_torch)
    Real_meas = torch.abs(Det_field)
    return Real_meas


def normalize_tensor(tensor):
    tensor_min = tensor.min()
    tensor_max = tensor.max()
    span = tensor_max - tensor_min
    if span == 0:
        return tensor * 0
    return (tensor - tensor_min) / span

def _clip_extreme(arr, percent = 0.1):
    v_lo = np.percentile(arr, percent)
    v_hi = np.percentile(arr, 100-percent)
    return np.clip(arr, v_lo, v_hi)


def compute_psnr_skimage_single(test_tensor, label_tensor,percent = 0.1):
    test_img = test_tensor.detach().cpu().numpy()
    label_img = label_tensor.detach().cpu().numpy()
    test_img = normalize_tensor(_clip_extreme(test_img,percent))
    label_img = normalize_tensor(_clip_extreme(label_img,percent))
    return psnr(test_img, label_img, data_range=1.0)

def compute_ssim_skimage_single(test_tensor, label_tensor, percent=0.1):
    test_img = test_tensor.squeeze().detach().cpu().numpy()
    label_img = label_tensor.squeeze().detach().cpu().numpy()
    test_img = normalize_tensor(_clip_extreme(test_img, percent))
    label_img = normalize_tensor(_clip_extreme(label_img, percent))
    return ssim(test_img, label_img, win_size=7, data_range=1.0)
