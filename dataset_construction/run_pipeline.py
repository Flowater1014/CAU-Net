#!/usr/bin/env python
"""Construct complex field labels from a U2OS reference.

Run with python -m dataset_construction.run_pipeline --help.
"""

import os
import sys
import json
import time
import glob
import argparse
import numpy as np
from scipy.io import loadmat
from PIL import Image as PILImage

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torch.optim.lr_scheduler import ExponentialLR
from tqdm import tqdm


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)
from dataset_construction import config
from dataset_construction.model import UNet_4layer
from dataset_construction.puma_ho_py import puma_ho


def _load_ref_complex(mat_path, amp_key, phs_key=None):
    """Load a complex reference from amplitude and phase arrays."""
    data = loadmat(mat_path)
    if phs_key is not None:
        amp = np.squeeze(data[amp_key]).astype(np.float32)
        phs = np.squeeze(data[phs_key]).astype(np.float32)
        return amp * np.exp(1j * phs)
    return np.squeeze(data[amp_key])


def _histogram_match(source, ref_values, ref_sorted=None):
    """Match source intensities to the reference distribution."""
    src_flat = source.ravel()
    src_sorted = np.sort(src_flat)
    if ref_sorted is None:
        ref_flat = ref_values.ravel() if ref_values.ndim > 1 else ref_values
        ref_sorted = np.sort(ref_flat)
    mapped = np.interp(
        np.linspace(0, 1, len(src_sorted)),
        np.linspace(0, 1, len(ref_sorted)),
        ref_sorted)
    src_order = np.argsort(src_flat)
    result = np.empty_like(src_flat, dtype=np.float32)
    result[src_order] = mapped
    return result.reshape(source.shape).astype(np.float32)


def _load_gray(idx, img_dir):
    """Load a natural image as float32 grayscale in [0, 1]."""
    path = os.path.join(img_dir, f"{idx}_256.jpg")
    return np.array(PILImage.open(path).convert("L"), dtype=np.float32) / 255.0


def _per_patch_normalize(patches):
    for i in range(len(patches)):
        p = patches[i]
        pmin, pmax = p.min(), p.max()
        patches[i] = (p - pmin) / (pmax - pmin + 1e-8)
    return patches


class _AmpPhsDataset(Dataset):
    """Load aligned amplitude and phase patches with optional augmentation."""

    def __init__(self, root, split="train", augment=False):
        self.amp = np.load(os.path.join(root, split, "amp.npy"))
        self.phs = np.load(os.path.join(root, split, "phs.npy"))
        self.augment = augment

    def __len__(self):
        return self.amp.shape[0]

    def __getitem__(self, idx):
        x = torch.from_numpy(self.amp[idx]).float()
        y = torch.from_numpy(self.phs[idx]).float()
        if self.augment:
            k = torch.randint(0, 4, (1,)).item()
            if k > 0:
                x = torch.rot90(x, k, dims=[1, 2])
                y = torch.rot90(y, k, dims=[1, 2])
            if torch.rand(1).item() > 0.5:
                x = torch.flip(x, dims=[2]); y = torch.flip(y, dims=[2])
            if torch.rand(1).item() > 0.5:
                x = torch.flip(x, dims=[1]); y = torch.flip(y, dims=[1])
        return x, y


def phase1_crop(ref_name, ref_cfg):
    """Extract nonoverlapping reference patches and normalize each amplitude patch."""
    print(f"\n{'='*60}")
    print(f"Phase 1: Crop UNet training data [{ref_name}]")
    print(f"{'='*60}")

    out_dir = config.get_unet_data_dir(ref_name)
    for s in ["train", "val", "test"]:
        os.makedirs(os.path.join(out_dir, s), exist_ok=True)

    O = _load_ref_complex(ref_cfg["mat_path"], ref_cfg["amp_key"], ref_cfg["phs_key"])
    H, W = O.shape
    ps, mg = config.PATCH_SIZE, config.MARGIN

    y_pos = list(range(mg, H - mg - ps + 1, ps))
    x_pos = list(range(mg, W - mg - ps + 1, ps))
    total = len(y_pos) * len(x_pos)
    print(f"  Image {H}x{W}, margin={mg}, grid {len(y_pos)}x{len(x_pos)} = {total} patches")

    amp = np.empty((total, 1, ps, ps), dtype=np.float32)
    phs = np.empty((total, 1, ps, ps), dtype=np.float32)
    idx = 0
    for vy in y_pos:
        for vx in x_pos:
            amp[idx, 0] = np.abs(O[vy:vy + ps, vx:vx + ps])
            phs[idx, 0] = np.angle(O[vy:vy + ps, vx:vx + ps])
            idx += 1

    amp = _per_patch_normalize(amp)
    print(f"  amp: [{amp.min():.4f}, {amp.max():.4f}]  phs: [{phs.min():.2f}, {phs.max():.2f}]")

    rng = np.random.default_rng(42)
    indices = rng.permutation(total)
    r = config.SPLIT_RATIO
    s_sum = sum(r)
    splits = {
        "train": indices[:int(total * r[0] / s_sum)],
        "val":   indices[int(total * r[0] / s_sum):int(total * (r[0] + r[1]) / s_sum)],
        "test":  indices[int(total * (r[0] + r[1]) / s_sum):],
    }
    for name, si in splits.items():
        np.save(os.path.join(out_dir, name, "amp.npy"), amp[si])
        np.save(os.path.join(out_dir, name, "phs.npy"), phs[si])
        print(f"  [{name}] {len(si)} patches -> {out_dir}/{name}/")

    print(f"Phase 1 [{ref_name}] done.")
    return True


def _phase_psnr(pred, target):
    """Compute phase PSNR after independent per-sample normalization."""
    pred, target = pred.detach(), target.detach()
    s = 0.0
    for i in range(pred.shape[0]):
        p = pred[i].cpu().numpy(); t = target[i].cpu().numpy()
        pn = (p - p.min()) / (p.max() - p.min() + 1e-8)
        tn = (t - t.min()) / (t.max() - t.min() + 1e-8)
        mse = np.mean((pn - tn) ** 2)
        s += 100.0 if mse < 1e-12 else 10.0 * np.log10(1.0 / mse)
    return s / pred.shape[0]


def phase2_train_unet(ref_name, device):
    """Train the amplitude-to-phase predictor."""
    print(f"\n{'='*60}")
    print(f"Phase 2: Train UNet [{ref_name}]")
    print(f"{'='*60}")

    data_dir = config.get_unet_data_dir(ref_name)
    ckpt_dir = config.get_ckpt_dir(ref_name)
    os.makedirs(ckpt_dir, exist_ok=True)

    train_ds = _AmpPhsDataset(data_dir, "train", augment=True)
    val_ds = _AmpPhsDataset(data_dir, "val", augment=False)
    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=0)
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")

    model = UNet_4layer(1, 1, bilinear=False).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LR)
    scheduler = ExponentialLR(optimizer, gamma=config.LR_GAMMA)

    torch.save(model.state_dict(), os.path.join(ckpt_dir, "epoch_0.pt"))

    best_val_psnr = -1.0
    best_epoch = -1
    log_lines = ["epoch,train_loss,val_loss,val_psnr,lr"]

    for epoch in range(1, config.EPOCHS + 1):
        model.train()
        total_loss, n = 0.0, 0
        pbar = tqdm(train_loader, leave=False, desc=f"Epoch {epoch}/{config.EPOCHS}")
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            loss = criterion(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)
            n += x.size(0)
            pbar.set_postfix(loss=f"{loss.item():.6f}")

        avg_loss = total_loss / n
        scheduler.step()
        lr_now = scheduler.get_last_lr()[0]

        if epoch % 20 == 0:
            model.eval()
            v_loss, v_psnr_sum, vn = 0.0, 0.0, 0
            with torch.no_grad():
                for x, y in val_loader:
                    x, y = x.to(device), y.to(device)
                    pred = model(x)
                    v_loss += criterion(pred, y).item() * x.size(0)
                    v_psnr_sum += _phase_psnr(pred, y) * x.size(0)
                    vn += x.size(0)
            v_loss /= vn
            v_psnr = v_psnr_sum / vn
            log_lines.append(f"{epoch},{avg_loss:.6f},{v_loss:.6f},{v_psnr:.4f},{lr_now:.8f}")
            print(f"  Epoch {epoch:3d} | train={avg_loss:.6f} val={v_loss:.6f} psnr={v_psnr:.2f}dB")
            if v_psnr > best_val_psnr:
                best_val_psnr = v_psnr; best_epoch = epoch
                torch.save(model.state_dict(), os.path.join(ckpt_dir, f"predictor_amp2phs_{ref_name}.pt"))
            torch.save(model.state_dict(), os.path.join(ckpt_dir, f"epoch_{epoch}.pt"))
        else:
            log_lines.append(f"{epoch},{avg_loss:.6f},,,{lr_now:.8f}")

    torch.save(model.state_dict(), os.path.join(ckpt_dir, "last.pt"))
    with open(os.path.join(ckpt_dir, "info.json"), "w") as f:
        json.dump({"best_epoch": best_epoch, "best_val_psnr": float(best_val_psnr)}, f, indent=2)
    with open(os.path.join(ckpt_dir, "training_log.txt"), "w") as f:
        f.write("\n".join(log_lines))
    print(f"Phase 2 [{ref_name}] done. Best PSNR: {best_val_psnr:.2f}dB @ epoch {best_epoch}")
    return True


def _select_unet_ckpt(ckpt_dir, ref_name):
    last_path = os.path.join(ckpt_dir, "last.pt")
    info_path = os.path.join(ckpt_dir, "info.json")
    if os.path.exists(info_path):
        with open(info_path) as f:
            info = json.load(f)
        if info.get("best_epoch", 0) > 100:
            bp = os.path.join(ckpt_dir, f"predictor_amp2phs_{ref_name}.pt")
            if os.path.exists(bp):
                return bp
    if os.path.exists(last_path):
        return last_path
    best_path = os.path.join(ckpt_dir, f"predictor_amp2phs_{ref_name}.pt")
    if os.path.exists(best_path):
        return best_path
    raise FileNotFoundError(f"No predictor checkpoint in {ckpt_dir}")


def phase3_generate(ref_name, device):
    """Synthesize amplitude and phase labels from natural images."""
    print(f"\n{'='*60}")
    print(f"Phase 3: Generate dataset [{ref_name}]")
    print(f"{'='*60}")

    ref_cfg = config.REF_CONFIGS[ref_name]
    ckpt_dir = config.get_ckpt_dir(ref_name)
    out_dir = config.get_output_dataset_dir(ref_name)
    os.makedirs(out_dir, exist_ok=True)

    ckpt_path = _select_unet_ckpt(ckpt_dir, ref_name)
    print(f"  Checkpoint: {ckpt_path}")
    model = UNet_4layer(1, 1, bilinear=False).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    ref_complex = _load_ref_complex(ref_cfg["mat_path"], ref_cfg["amp_key"], ref_cfg["phs_key"])
    ref_amp = np.abs(ref_complex).astype(np.float32)
    ref_norm = (ref_amp - ref_amp.min()) / (ref_amp.max() - ref_amp.min())
    print(f"  Ref amp norm: [{ref_norm.min():.4f}, {ref_norm.max():.4f}]")
    ref_sorted = np.sort(ref_norm.ravel())

    N = config.NATURAL_IMG_NUM
    img_dir = config.NATURAL_IMG_DIR
    H, W = 256, 256
    amp_all = np.empty((N, H, W), dtype=np.float32)
    phs_all = np.empty((N, H, W), dtype=np.float32)

    t0 = time.time()
    for i in tqdm(range(1, N + 1), desc="Generating"):
        gray = _load_gray(i, img_dir)
        amp_hist = _histogram_match(gray, ref_norm, ref_sorted=ref_sorted)
        lam = np.random.rand()
        amp_blend = lam * amp_hist + (1 - lam) * gray
        x = torch.from_numpy(amp_blend[None, None]).to(device)
        with torch.no_grad():
            phase = model(x).cpu().numpy()[0, 0]
        phase_wrapped = np.angle(np.exp(1j * phase))
        phase_unwrapped, _ = puma_ho(phase_wrapped, p=1, verbose=False)
        amp_all[i - 1] = amp_blend
        phs_all[i - 1] = phase_unwrapped

    print(f"  {N} images in {time.time() - t0:.1f}s ({(time.time() - t0) / N:.2f}s/img)")

    n_tr, n_vl, n_ts = config.N_TRAIN_GEN, config.N_VAL_GEN, config.N_TEST_GEN
    for name, (s, e) in [("train", (0, n_tr)), ("val", (n_tr, n_tr + n_vl)),
                          ("test", (n_tr + n_vl, n_tr + n_vl + n_ts))]:
        d = os.path.join(out_dir, name); os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, "label_amp.npy"), amp_all[s:e].astype(np.float32))
        np.save(os.path.join(d, "label_phs.npy"), phs_all[s:e].astype(np.float32))
        print(f"  [{name}] {e - s} samples")

    print(f"Phase 3 [{ref_name}] done -> {out_dir}")
    return True


def phase4_train_caunet(ref_name, ds_dir, model_dir):
    """Train CAU-Net on the generated dataset."""
    print(f"\n{'='*60}")
    print(f"Phase 4: Train CAU-Net [{ref_name}]")
    print(f"{'='*60}")

    if not os.path.exists(os.path.join(ds_dir, "train", "label_amp.npy")):
        print(f"  [SKIP] Dataset {ds_dir} not ready.")
        return False

    sys.path.insert(0, PROJECT_ROOT)
    import train as train_module
    train_module.DATASET_MAP[ref_name] = {"data_dir": ds_dir, "output_dir": model_dir}
    train_module.train(ref_name, epochs=200, batch_size=4, lr=1e-4, resume=False)
    print(f"Phase 4 [{ref_name}] done -> {model_dir}")
    return True


def _phase_done(ref_name, phase_id):
    if phase_id == 1:
        d = config.get_unet_data_dir(ref_name)
        return all(os.path.exists(os.path.join(d, s, "amp.npy")) for s in ["train", "val", "test"])
    elif phase_id == 2:
        return any(os.path.exists(os.path.join(config.get_ckpt_dir(ref_name), name))
                   for name in ("last.pt", f"predictor_amp2phs_{ref_name}.pt"))
    elif phase_id == 3:
        d = config.get_output_dataset_dir(ref_name)
        return os.path.exists(os.path.join(d, "train", "label_amp.npy"))
    elif phase_id == 4:
        model_dir = os.path.join(PROJECT_ROOT, "save_dir",
                                 "caunet")
        return len(glob.glob(os.path.join(model_dir, "model_epoch_*.pth"))) > 0
    return False


def main():
    parser = argparse.ArgumentParser(description="U2OS dataset construction")
    parser.add_argument("--ref", type=str, default=None,
                        choices=list(config.REF_CONFIGS.keys()),
                        help="Reference to process")
    parser.add_argument("--phase", type=int, default=None, choices=[1, 2, 3, 4],
                        help="Pipeline phase to run")
    parser.add_argument("--force", action="store_true", help="Repeat completed phases")
    parser.add_argument("--dry-run", action="store_true", help="Show selected phases without running them")
    args = parser.parse_args()

    device = config.DEVICE
    print(f"Device: {device}")

    ref_names = [args.ref] if args.ref else list(config.REF_CONFIGS.keys())
    phases = [args.phase] if args.phase else [1, 2, 3, 4]

    if args.dry_run:
        print(f"DRY-RUN: refs={ref_names}, phases={phases}")
        return

    for ref in ref_names:
        ref_cfg = config.REF_CONFIGS[ref]
        for ph in phases:
            name = {1: "Crop", 2: "Train UNet", 3: "Generate", 4: "Train CAU-Net"}[ph]
            if not args.force and _phase_done(ref, ph):
                print(f"  [{ref}] Phase {ph} ({name}): already done, skipping.")
                continue
            try:
                if ph == 1:
                    phase1_crop(ref, ref_cfg)
                elif ph == 2:
                    phase2_train_unet(ref, device)
                elif ph == 3:
                    phase3_generate(ref, device)
                elif ph == 4:
                    ds_dir = config.get_output_dataset_dir(ref)
                    model_dir = os.path.join(PROJECT_ROOT, "save_dir",
                                             "caunet")
                    phase4_train_caunet(ref, ds_dir, model_dir)
                print(f"  [{ref}] Phase {ph} ({name}): done.")
            except Exception as e:
                print(f"  [{ref}] Phase {ph} ({name}) FAILED: {e}")
                import traceback
                traceback.print_exc()
                sys.exit(1)

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
