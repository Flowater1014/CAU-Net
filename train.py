"""Train CAU-Net or a reconstruction ablation."""
import os
import sys
import random
import argparse
import logging
import itertools
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from tqdm import tqdm
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)
from src.model import CAUNet_amp_phs, CAUNet_re_im, CAUNet_no_attention, CAUNet
from src.mydataset import ComplexFieldDataset, make_collate_fn
from src.myloss import ReconstructionLoss
from src.config import DEVICE, k, FX, FY, BATCH_SIZE, LEARNING_RATE, EPOCHS, LR_GAMMA, NUM_WORKERS, FOLD_ITERS, CBAM_RATIO, WEIGHT_AMP, WEIGHT_PHS, WEIGHT_DIFF, Z_LOW, Z_HIGH, DATASETS_DIR, SAVE_DIR
from src.utilities import diff_compute, compute_psnr_skimage_single, compute_ssim_skimage_single
device = DEVICE
DATASET_MAP = {
    'u2os': {'data_dir': os.path.join(DATASETS_DIR, 'synthetic_dataset_1600.npz'), 'output_dir': os.path.join(SAVE_DIR, 'caunet')},
    'same_image': {'data_dir': os.path.join(DATASETS_DIR, 'same_image'), 'output_dir': os.path.join(SAVE_DIR, 'caunet_same_image')},
    'different_image': {'data_dir': os.path.join(DATASETS_DIR, 'different_image'), 'output_dir': os.path.join(SAVE_DIR, 'caunet_different_image')},
    'reference_crop': {'data_dir': os.path.join(DATASETS_DIR, 'reference_crop'), 'output_dir': os.path.join(SAVE_DIR, 'caunet_reference_crop')},
    'no_histogram': {'data_dir': os.path.join(DATASETS_DIR, 'no_histogram'), 'output_dir': os.path.join(SAVE_DIR, 'caunet_no_histogram')}
}

def make_collate_fn_geometric(z_low=1.5, z_high=3, k=None, FX=None, FY=None):
    """Augment complex fields and sample one propagation distance per batch."""

    def collate_fn(batch):
        label = torch.stack(batch)
        if random.random() > 0.5:
            label = torch.flip(label, dims=[-1])
        if random.random() > 0.5:
            label = torch.flip(label, dims=[-2])
        k_rot = random.randint(0, 3)
        if k_rot > 0:
            label = torch.rot90(label, k_rot, dims=[-2, -1])
        z = np.random.uniform(z_low * 0.001, z_high * 0.001)
        TF = np.exp(1j * z * np.sqrt(k ** 2 - (2 * np.pi * FX) ** 2 - (2 * np.pi * FY) ** 2))
        TF_torch = torch.from_numpy(TF).to(torch.complex64)
        return (label, TF_torch)
    return collate_fn

def load_checkpoint(checkpoint_path, model, optimizer, scheduler):
    """Restore training state and return the completed epoch and loss."""
    if os.path.isfile(checkpoint_path):
        print(f'Loading checkpoint from {checkpoint_path}')
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        epoch = ckpt['epoch']
        loss = ckpt['loss']
        print(f'Checkpoint loaded, starting from epoch {epoch + 1}')
        return (epoch, loss)
    else:
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}')

def train(ref_name, epochs, batch_size, lr, resume=False, fold_iters=FOLD_ITERS, output_dir=None, net='caunet', max_batches=None, data_path=None):
    """Train a reconstruction model on complex field labels."""
    if epochs < 1 or batch_size < 1 or lr <= 0 or fold_iters < 1:
        raise ValueError('Epochs, batch size, learning rate, and stage count must be positive.')
    if max_batches is not None and max_batches < 1:
        raise ValueError('max_batches must be positive.')
    if ref_name not in DATASET_MAP:
        raise ValueError(f"Unknown ref '{ref_name}'. Choices: {list(DATASET_MAP.keys())}")
    if net not in {'caunet', 'no_attention', 'amp_phs', 're_im'}:
        raise ValueError(f'Unknown model: {net}')
    info = DATASET_MAP[ref_name]
    data_dir = info['data_dir'] if data_path is None else str(data_path)
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f'Dataset not found: {data_dir}')
    if output_dir is None:
        output_dir = info['output_dir']
        if net != 'caunet':
            output_dir += '_' + net
        if fold_iters != FOLD_ITERS:
            output_dir += '_K' + str(fold_iters)
    os.makedirs(output_dir, exist_ok=True)
    print(f'Data dir:   {data_dir}')
    print(f'Output dir: {output_dir}')
    print(f'Device:     {device}')
    print(f'Epochs:     {epochs}')
    collate_fn = make_collate_fn_geometric(z_low=Z_LOW, z_high=Z_HIGH, k=k, FX=FX, FY=FY)
    dataset = ComplexFieldDataset(data_dir, split='train')
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=NUM_WORKERS)
    if max_batches is not None:
        print(f'Batches per epoch: {max_batches}')
    collate_fn_test = make_collate_fn(z_low=Z_LOW, z_high=Z_HIGH, k=k, FX=FX, FY=FY)
    dataset_test = ComplexFieldDataset(data_dir, split='val')
    dataloader_test = DataLoader(dataset_test, batch_size=1, shuffle=True, collate_fn=collate_fn_test, num_workers=0)
    print(f'Train samples: {len(dataset)}, Val samples: {len(dataset_test)}')
    if net == 'amp_phs':
        model = CAUNet_amp_phs(fold_iters=fold_iters).to(device)
    elif net == 're_im':
        model = CAUNet_re_im(fold_iters=fold_iters).to(device)
    elif net == 'no_attention':
        model = CAUNet_no_attention(fold_iters=fold_iters).to(device)
    else:
        model = CAUNet(fold_iters=fold_iters, ratio=CBAM_RATIO).to(device)
    n_params = sum((p.numel() for p in model.parameters()))
    print(f'Model: {model.__class__.__name__}, fold_iters={fold_iters}, params={n_params:,}')
    criterion = ReconstructionLoss(weight_amp=WEIGHT_AMP, weight_phs=WEIGHT_PHS, weight_diff=WEIGHT_DIFF)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=LR_GAMMA)
    ckpt_path = os.path.join(output_dir, 'checkpoint.pth')
    if resume:
        start_epoch, _ = load_checkpoint(ckpt_path, model, optimizer, scheduler)
    else:
        start_epoch = 0
    log_path = os.path.join(output_dir, 'training_log.txt')
    logging.basicConfig(filename=log_path, level=logging.INFO, format='%(asctime)s - %(message)s', force=True)
    loss_path = os.path.join(output_dir, 'losses.txt')
    psnr_path = os.path.join(output_dir, 'psnr.txt')
    if not resume:
        with open(loss_path, 'w') as f:
            f.write('Epoch Loss\n')
        with open(psnr_path, 'w') as f:
            f.write('Epoch PSNR_amp PSNR_phs SSIM_amp SSIM_phs\n')
    logging.info('')
    logging.info(f'========== Training session: {ref_name} ==========')
    logging.info(f'Data: {data_dir}, Epochs: {epochs}, LR: {lr}')
    cudnn.benchmark = True
    for epoch in range(start_epoch, epochs):
        model.train()
        running_loss = 0.0
        pbar = tqdm(itertools.islice(dataloader, max_batches) if max_batches is not None else dataloader, desc=f'Epoch [{epoch + 1}/{epochs}]', unit='batch', leave=False, total=max_batches)
        n_batches = 0
        for label, TF_torch in pbar:
            label = label.to(device)
            TF_torch = TF_torch.to(device)
            diff = diff_compute(label, TF_torch).float()
            pred, y_rec = model(diff, TF_torch)
            loss = criterion(pred, label, diff, y_rec)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            n_batches += 1
            pbar.set_postfix(loss=f'{loss.item():.6f}', lr=f'{scheduler.get_last_lr()[0]:.2e}')
        scheduler.step()
        avg_loss = running_loss / max(n_batches, 1)
        msg = f'Epoch [{epoch + 1}/{epochs}], Loss: {avg_loss:.4f}'
        print(msg)
        logging.info(msg)
        with open(loss_path, 'a') as f:
            f.write(f'{epoch + 1} {avg_loss:.4f}\n')
        torch.cuda.empty_cache()
        if (epoch + 1) % 10 == 0:
            model.eval()
            total_psnr_amp = 0.0
            total_psnr_phs = 0.0
            total_ssim_amp = 0.0
            total_ssim_phs = 0.0
            n_val = 0
            with torch.no_grad():
                for label, TF_torch in dataloader_test:
                    label = label.to(device)
                    TF_torch = TF_torch.to(device)
                    diff = diff_compute(label, TF_torch)
                    pred, y_rec = model(diff, TF_torch)
                    pred_amp = torch.abs(pred)
                    pred_phs = torch.angle(pred)
                    gt_amp = torch.abs(label)
                    gt_phs = torch.angle(label)
                    total_psnr_amp += compute_psnr_skimage_single(pred_amp, gt_amp)
                    total_psnr_phs += compute_psnr_skimage_single(pred_phs, gt_phs)
                    total_ssim_amp += compute_ssim_skimage_single(pred_amp, gt_amp)
                    total_ssim_phs += compute_ssim_skimage_single(pred_phs, gt_phs)
                    n_val += 1
            avg_psnr_amp = total_psnr_amp / n_val
            avg_psnr_phs = total_psnr_phs / n_val
            avg_ssim_amp = total_ssim_amp / n_val
            avg_ssim_phs = total_ssim_phs / n_val
            metric_msg = f'PSNR amp: {avg_psnr_amp:.2f} dB, phs: {avg_psnr_phs:.2f} dB | SSIM amp: {avg_ssim_amp:.4f}, phs: {avg_ssim_phs:.4f}'
            print(f'  {metric_msg}')
            logging.info(metric_msg)
            with open(psnr_path, 'a') as f:
                f.write(f'{epoch + 1} {avg_psnr_amp:.4f} {avg_psnr_phs:.4f} {avg_ssim_amp:.4f} {avg_ssim_phs:.4f}\n')
        if (epoch + 1) % 50 == 0:
            ckpt_name = f'model_epoch_{epoch + 1}.pth'
            torch.save({'epoch': epoch + 1, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'scheduler_state_dict': scheduler.state_dict(), 'loss': avg_loss}, os.path.join(output_dir, ckpt_name))
            torch.save({'epoch': epoch + 1, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'scheduler_state_dict': scheduler.state_dict(), 'loss': avg_loss}, ckpt_path)
            torch.cuda.empty_cache()
    if start_epoch >= epochs:
        print('The checkpoint has already reached the requested epoch count.')
        return output_dir
    final_dict = {'epoch': epochs, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'scheduler_state_dict': scheduler.state_dict(), 'loss': avg_loss}
    torch.save(final_dict, os.path.join(output_dir, 'model_final.pth'))
    torch.save(final_dict, ckpt_path)
    print(f'Training complete. Model saved to: {output_dir} (model_final.pth)')
    return output_dir

def main():
    parser = argparse.ArgumentParser(description='Train CAU-Net or a reconstruction ablation')
    parser.add_argument('--dataset', '--ref', dest='ref', type=str, default='u2os', choices=list(DATASET_MAP.keys()), help='Dataset name')
    parser.add_argument('--data-path', default=None, help='Packed NPZ file or dataset directory')
    parser.add_argument('--epochs', type=int, default=EPOCHS, help=f'Training epochs (default: {EPOCHS})')
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE, help=f'Batch size (default: {BATCH_SIZE})')
    parser.add_argument('--lr', type=float, default=LEARNING_RATE, help=f'Learning rate (default: {LEARNING_RATE})')
    parser.add_argument('--fold-iters', type=int, default=FOLD_ITERS, help=f'Unfolding stages (default: {FOLD_ITERS})')
    parser.add_argument('--net', type=str, default='caunet', choices=['amp_phs', 're_im', 'no_attention', 'caunet'], help='Reconstruction model (default: caunet)')
    parser.add_argument('--output-dir', type=str, default=None, help='Checkpoint and log directory')
    parser.add_argument('--resume', action='store_true', help='Resume from checkpoint.pth')
    parser.add_argument('--max-batches', type=int, default=None, help='Limit batches per epoch for a short run')
    args = parser.parse_args()
    train(args.ref, args.epochs, args.batch_size, args.lr, args.resume, fold_iters=args.fold_iters, output_dir=args.output_dir, net=args.net, max_batches=args.max_batches, data_path=args.data_path)
if __name__ == '__main__':
    main()
