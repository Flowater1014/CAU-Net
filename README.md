# CAU-Net

Code for **Reference-Guided Complex-Valued Dataset and Network Construction for Single-Shot Phase Retrieval**.

Long Chen, Yixiao Yang, Ziyang Li, Zhengjun Liu, and Ran Tao  
**Accepted for publication in Optics Express.**

We construct complex field training data from natural images using a single reference field and an amplitude-to-phase predictor. CAU-Net combines measured-amplitude projection with learned complex-valued regularization to reconstruct amplitude and phase from one in-line hologram.

The repository provides dataset construction, reconstruction training, network ablations, and a single-image inference example. Data and pretrained weights are available separately through Baidu Netdisk.

<details>
<summary>Dataset construction</summary>

![Reference-guided dataset construction](assets/dataset_construction.png)

</details>

<details>
<summary>CAU-Net architecture</summary>

![CAU-Net architecture](assets/caunet.png)

</details>

## Example

A simulated test sample at a propagation distance of 2 mm, with a pixel size of 1.67 um and wavelength of 532 nm:

| Measurement | Amplitude GT | Amplitude reconstruction | Phase GT | Phase reconstruction |
| --- | --- | --- | --- | --- |
| ![Measurement](test_example/measurements/sample01_2mm_1.67um.png) | ![Amplitude GT](test_example/gt/sample01_amplitude_gt.png) | ![Amplitude reconstruction](test_example/reconstructions/sample01_amplitude_reconstruction.png) | ![Phase GT](test_example/gt/sample01_phase_gt.png) | ![Phase reconstruction](test_example/reconstructions/sample01_phase_reconstruction.png) |

Five examples are included in `test_example/`. Each inference command processes one image.

## Installation

Use Python 3.10 or newer. Install the PyTorch build for your CPU or CUDA environment, then install the project dependencies:

```bash
pip install -r requirements.txt
```

The code has been checked in a Python 3.12.3 environment with PyTorch 2.8.0+cu128 and NumPy 2.2.6. CPU inference is supported; a CUDA GPU is recommended for training. PyMaxflow is used by the dataset construction pipeline for phase unwrapping.

Run all commands below from the project root.

## Data and pretrained weights

Download from [Baidu Netdisk](https://pan.baidu.com/s/1j7pLl99lGYRBH89WUomtuw?pwd=y2ve).  
**Extraction code:** `y2ve`

Keep the downloaded filenames and place them at these paths:

| File | Purpose | Destination |
| --- | --- | --- |
| `model_epoch_200.pth` | Pretrained CAU-Net | `ckpts/model_epoch_200.pth` |
| `predictor_amp2phs_u2os.pt` | Pretrained amplitude-to-phase predictor | `dataset_construction/ckpts/predictor_amp2phs_u2os.pt` |
| `synthetic_dataset_1600.npz` | Constructed amplitude and phase labels | `datasets/synthetic_dataset_1600.npz` |
| `reference_u2os.mat` | U2OS reference field | `datasets/reference_u2os.mat` |

Single-image inference only needs the CAU-Net checkpoint. Reconstruction training uses the constructed dataset. Dataset construction uses the predictor, reference field, and natural images described below.

### Constructed dataset

`synthetic_dataset_1600.npz` contains two float32 arrays, `amplitude` and `phase`, each with shape `(1600, 256, 256)`. Phase values are in radians. The fixed split is:

| Split | Samples | Array slice |
| --- | --- | --- |
| Training | 1,200 | `[0:1200]` |
| Validation | 200 | `[1200:1400]` |
| Test | 200 | `[1400:1600]` |

The training loader reads the requested split directly from the archive. `reference_u2os.mat` contains `amp`, `phs`, and `phs_unwrapped`, each with shape `(2560, 2160)`.

## Single-image inference

```bash
python test_example.py --input test_example/measurements/sample01_2mm_1.67um.png --distance-mm 2 --pixel-size-um 1.67
```

The two output images are saved to `test_example/reconstructions/`:

```text
sample01_amplitude_reconstruction.png
sample01_phase_reconstruction.png
```

Running `python test_example.py` without arguments processes sample01. For filenames such as `sample01_2mm_1.67um.png`, distance and pixel size can be read from the filename; explicit command-line values take priority.

For a custom input or output folder:

```bash
python test_example.py --input my_measurement.png --distance-mm 2 --pixel-size-um 1.67 --wavelength-nm 532 --output-dir my_results
```

Use `--device cpu` to force CPU inference or `--checkpoint PATH` to select another compatible checkpoint.

### Input and output conventions

- Input is one nonnegative grayscale **intensity** PNG. Height and width must be multiples of 8. The script takes its square root before feeding the network.
- Bundled measurements are 16-bit PNGs with an embedded `intensity_scale` value. This metadata restores the intensity scale after PNG decoding; retain it when using the provided examples.
- For custom images without this metadata, the script divides gray levels by 255 for 8-bit input or 65535 for 16-bit input. Prepare custom measurements with the intensity calibration appropriate to the model and imaging setup.
- Distance is in **mm**, pixel size in **um**, and wavelength in **nm**. The default wavelength is 532 nm. For a custom filename without encoded pixel size, the default is 1.67 um.
- Output amplitude is grayscale; wrapped phase is displayed with viridis. For display, the bottom and top 0.1% of amplitude values and 0.02% of phase values are clipped before rescaling. All spatial pixels are retained. GT previews use the same display convention.
- These PNG outputs are visualizations. They do not preserve the absolute numerical amplitude or phase scale for quantitative evaluation.

## Reconstruction training

Train the main model on the released dataset:

```bash
python train.py --dataset u2os --net caunet --output-dir save_dir/caunet
```

Resume an interrupted run from its `checkpoint.pth`:

```bash
python train.py --dataset u2os --net caunet --output-dir save_dir/caunet --resume
```

### Network variants

| `--net` | Model class | Regularizer |
| --- | --- | --- |
| `caunet` | `CAUNet` | Complex U-Net with channel and spatial attention |
| `no_attention` | `CAUNet_no_attention` | Complex U-Net without attention |
| `amp_phs` | `CAUNet_amp_phs` | Separate real amplitude and phase U-Nets |
| `re_im` | `CAUNet_re_im` | Separate real and imaginary U-Nets |

For example:

```bash
python train.py --dataset u2os --net no_attention --output-dir save_dir/caunet_no_attention
```

Defaults are 7 unfolding stages, an attention reduction ratio of 8, 256 x 256 training patches, 200 epochs, batch size 4, Adam learning rate 1e-4, exponential decay 0.98, and randomly sampled propagation distances of 1.5-3 mm. The physical defaults are 532 nm wavelength and 1.67 um pixel size. Training settings are in `src/config.py`.

`--data-path PATH` selects a different dataset. A dataset directory must contain `train/` and `val/` folders, each with `label_amp.npy` and `label_phs.npy` arrays of shape `(N, H, W)` or `(N, 1, H, W)`. Packed NPZ input uses the fixed format and split documented above.

Dataset selectors `same_image`, `different_image`, `reference_crop`, and `no_histogram` are also available for separately prepared dataset ablations. Their label directories are not included in the main 1,600-sample download. Use `python train.py --help` for all options.

## Dataset construction

The amplitude-to-phase predictor is `UNet_4layer`: a real U-Net with four downsampling and upsampling levels, a bottleneck CBAM block, and an input-to-output residual connection. Its pretrained weights are `dataset_construction/ckpts/predictor_amp2phs_u2os.pt`.

### Natural images

Use the **other (negative set)** category of [Linnaeus 5](https://chaladze.com/l5/), at 256 x 256 resolution. Combine its 1,200 original training images and 400 original test images, and prepare the 1,600 JPEGs in:

```text
datasets/pinet_1600/
    1_256.jpg
    2_256.jpg
    ...
    1600_256.jpg
```

These natural images are obtained from the dataset's official page and are not part of the constructed NPZ file. The pipeline converts them to grayscale when loading. Please cite the Linnaeus 5 technical report listed on its official page when using these images.

### Pipeline

Preview the selected phases:

```bash
python -m dataset_construction.run_pipeline --ref u2os --dry-run
```

With the reference field, natural images, and pretrained predictor in place, generate new labels:

```bash
python -m dataset_construction.run_pipeline --ref u2os --phase 3
```

| Phase | Operation | Output |
| --- | --- | --- |
| 1 | Prepare reference patches | `dataset_construction/reference_patches_u2os/` |
| 2 | Train the amplitude-to-phase predictor | `dataset_construction/ckpts/` |
| 3 | Synthesize amplitude and phase labels | `datasets/synthetic_dataset_u2os/` |
| 4 | Train CAU-Net on the generated labels | `save_dir/caunet/` |

Use `--phase 1`, `--phase 2`, or `--phase 4` to select another phase. Completed phases are skipped; `--force` repeats the selected phase and can overwrite its existing outputs.

Construction settings are in `dataset_construction/config.py`. Reference patch extraction uses a 100-pixel border margin and nonoverlapping 256 x 256 patches. Predictor training defaults are 200 epochs, batch size 8, learning rate 1e-3, and exponential decay 0.98. Phase 3 uses random amplitude blending, so newly generated samples can differ from the fixed labels supplied in the NPZ download.

## Project structure

```text
train.py                    Reconstruction training
test_example.py             Single-image PNG inference
src/                        Reconstruction models, complex layers, loss, and loader
dataset_construction/       Reference preparation, phase predictor, and synthesis
datasets/                   Downloaded labels and reference field
ckpts/                      Downloaded CAU-Net checkpoint
test_example/
    measurements/           Five simulated intensity PNGs
    reconstructions/        Amplitude and phase reconstruction PNGs
    gt/                     Corresponding GT previews
assets/                     Method figures
licenses/                   Third-party license texts
```

## Citation

If you use this work, please cite:

```bibtex
@article{chen2026caunet,
  title   = {Reference-Guided Complex-Valued Dataset and Network Construction for Single-Shot Phase Retrieval},
  author  = {Chen, Long and Yang, Yixiao and Li, Ziyang and Liu, Zhengjun and Tao, Ran},
  journal = {Optics Express},
  year    = {2026},
  note    = {Accepted for publication}
}
```

## Acknowledgements and license

The complex-valued layers and operations in `src/complexLayers.py` and `src/complexFunctions.py` are adapted from [complexPyTorch](https://github.com/wavefrontshaping/complexPyTorch). Its original copyright and MIT license are retained in [licenses/complexPyTorch_LICENSE](licenses/complexPyTorch_LICENSE). We thank the authors for making their code available.

Natural images are from Linnaeus 5. The U2OS reference is reconstructed from Waller Lab's public Fourier ptychographic microscopy data, as described in the paper. Phase unwrapping uses a Python implementation of PUMA-HO with PyMaxflow.

The original code in this repository is released under the [MIT License](LICENSE). Third-party components and external datasets retain their respective licenses.

## Contact

For questions about the code or data, please open an issue in this repository.
