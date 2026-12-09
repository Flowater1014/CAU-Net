"""Complex field labels and propagation kernels for reconstruction training."""
from pathlib import Path
import zipfile

import numpy as np
import torch
from torch.utils.data import Dataset


def _read_packed_split(path, key, split):
    """Read one split without expanding the full NPZ archive in memory."""
    ranges = {'train': (0, 1200), 'val': (1200, 1400), 'test': (1400, 1600)}
    if split not in ranges:
        raise ValueError(f'Unknown split: {split}')
    start, stop = ranges[split]
    with zipfile.ZipFile(path) as archive, archive.open(key + '.npy') as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError(f'Unsupported NPY header version: {version}')
        if shape != (1600, 256, 256) or fortran or dtype != np.dtype('float32'):
            raise ValueError('Expected C-ordered float32 labels of shape (1600, 256, 256).')
        stride = int(np.prod(shape[1:])) * dtype.itemsize
        stream.seek(stream.tell() + start * stride)
        values = np.empty((stop - start,) + shape[1:], dtype=dtype)
        buffer = memoryview(values).cast('B')
        offset = 0
        while offset < len(buffer):
            block = stream.read(min(8 * 1024 * 1024, len(buffer) - offset))
            if not block:
                raise ValueError(f'Truncated label array: {key}')
            buffer[offset:offset + len(block)] = block
            offset += len(block)
    return values


class ComplexFieldDataset(Dataset):
    """Load amplitude and phase from a packed dataset or a split directory."""

    def __init__(self, data_path, split='train'):
        path = Path(data_path)
        if path.suffix.lower() == '.npz':
            self.amp = _read_packed_split(path, 'amplitude', split)
            self.phs = _read_packed_split(path, 'phase', split)
        else:
            folder = path if (path / 'label_amp.npy').is_file() else path / split
            self.amp = np.load(folder / 'label_amp.npy', mmap_mode='r', allow_pickle=False)
            self.phs = np.load(folder / 'label_phs.npy', mmap_mode='r', allow_pickle=False)
        if self.amp.shape != self.phs.shape or len(self.amp) == 0:
            raise ValueError('Amplitude and phase labels must have matching, nonempty shapes.')

    def __len__(self):
        return len(self.amp)

    def __getitem__(self, index):
        amplitude = torch.from_numpy(np.array(self.amp[index], copy=True))
        phase = torch.from_numpy(np.array(self.phs[index], copy=True))
        if amplitude.ndim == 2:
            amplitude = amplitude.unsqueeze(0)
            phase = phase.unsqueeze(0)
        return amplitude * torch.exp(1j * phase)


def make_collate_fn(z_low=1.5, z_high=3, k=None, FX=None, FY=None):
    """Stack complex labels and sample a propagation kernel on the CPU."""
    def collate_fn(batch):
        label = torch.stack(batch)
        distance = np.random.uniform(z_low * 1e-3, z_high * 1e-3)
        kernel = np.exp(1j * distance * np.sqrt(k**2 - (2*np.pi*FX)**2 - (2*np.pi*FY)**2))
        return label, torch.from_numpy(kernel).to(torch.complex64)
    return collate_fn


