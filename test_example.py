"""Reconstruct one PNG measurement with CAU-Net."""
import argparse
from pathlib import Path
import re

import matplotlib
import numpy as np
from PIL import Image
import torch
from src.model import CAUNet

ROOT = Path(__file__).resolve().parent
EXAMPLE_DIR = ROOT / "test_example"
DEFAULT_WEIGHTS = ROOT / "ckpts/model_epoch_200.pth"
AMP_CLIP_PERCENT = 0.1
PHASE_CLIP_PERCENT = 0.02


def transfer_function(shape, distance_mm, pixel_size_um=1.67, wavelength_nm=532,
                      device="cpu"):
    """Centered angular-spectrum kernel, following the training convention."""
    h, w = shape
    if min(h, w) < 8 or h % 8 or w % 8:
        raise ValueError("Image height and width must be multiples of 8 (at least 8).")
    if pixel_size_um <= 0 or wavelength_nm <= 0:
        raise ValueError("Pixel size and wavelength must be positive.")
    dx = pixel_size_um * 1e-6
    fx = np.linspace(-1 / (2 * dx), 1 / (2 * dx) - 1 / (w * dx), w)
    fy = np.linspace(-1 / (2 * dx), 1 / (2 * dx) - 1 / (h * dx), h)
    fx, fy = np.meshgrid(fx, fy)
    k = 2 * np.pi / (wavelength_nm * 1e-9)
    radicand = k**2 - (2 * np.pi * fx)**2 - (2 * np.pi * fy)**2
    if np.any(radicand < 0):
        raise ValueError("Sampling includes evanescent frequencies; check pixel size and wavelength.")
    kernel = np.exp(1j * distance_mm * 1e-3 * np.sqrt(radicand))
    return torch.as_tensor(kernel, dtype=torch.complex64, device=device)


def save_preview(array, path, percent, phase=False):
    """Clip percent at each tail and rescale for display; retain all pixels."""
    low, high = np.percentile(array, [percent, 100 - percent])
    scaled = np.clip((array - low) / (high - low), 0, 1) if high > low else np.zeros_like(array)
    if phase:
        pixels = np.rint(matplotlib.colormaps["viridis"](scaled)[..., :3] * 255).astype(np.uint8)
    else:
        pixels = np.rint(scaled * 255).astype(np.uint8)
    Image.fromarray(pixels).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=EXAMPLE_DIR / "measurements/sample01_2mm_1.67um.png",
                        help="One grayscale intensity PNG; default: bundled sample01")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--distance-mm", type=float, help="Override the distance encoded in the filename")
    parser.add_argument("--pixel-size-um", type=float, help="Override the pixel size encoded in the filename")
    parser.add_argument("--wavelength-nm", type=float, default=532)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=Path, default=EXAMPLE_DIR / "reconstructions")
    args = parser.parse_args()
    if args.input.suffix.lower() != ".png":
        parser.error("--input must be one grayscale PNG image")
    match = re.fullmatch(r"(sample\d+)_(\d+(?:\.\d+)?)mm_(\d+(?:\.\d+)?)um", args.input.stem)
    sample = match.group(1) if match else args.input.stem
    distance = args.distance_mm if args.distance_mm is not None else (float(match.group(2)) if match else None)
    pixel_size = args.pixel_size_um if args.pixel_size_um is not None else (float(match.group(3)) if match else 1.67)
    if distance is None:
        parser.error("Specify --distance-mm or use a filename such as sample01_2mm_1.67um.png")
    with Image.open(args.input) as image:
        default_scale = 1 / 65535 if image.mode.startswith("I") else 1 / 255
        scale = float(image.info.get("intensity_scale", default_scale))
        intensity = np.asarray(image, dtype=np.float32) * scale
    if intensity.ndim != 2 or not np.isfinite(intensity).all() or np.any(intensity < 0):
        raise ValueError("Input must be a finite, nonnegative grayscale intensity PNG")
    if torch.device(args.device).type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    kernel = transfer_function(intensity.shape, distance, pixel_size, args.wavelength_nm, args.device)
    model = CAUNet(fold_iters=7, ratio=8).to(args.device)
    state = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    model.load_state_dict(state.get("model_state_dict", state), strict=True)
    model.eval()
    measured_amplitude = torch.from_numpy(np.sqrt(intensity)).to(args.device)[None, None]
    with torch.inference_mode():
        field, _ = model(measured_amplitude, kernel)
    field = field.squeeze().cpu().numpy()
    if not np.isfinite(field).all():
        raise RuntimeError("Nonfinite reconstruction")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    amp_path = args.output_dir / f"{sample}_amplitude_reconstruction.png"
    phase_path = args.output_dir / f"{sample}_phase_reconstruction.png"
    save_preview(np.abs(field), amp_path, AMP_CLIP_PERCENT)
    save_preview(np.angle(field), phase_path, PHASE_CLIP_PERCENT, phase=True)
    print(f"Input: {args.input}")
    print(f"Amplitude: {amp_path.resolve()}")
    print(f"Phase: {phase_path.resolve()}")


if __name__ == "__main__":
    main()
