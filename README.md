# CAU-Net

Code for **Reference-Guided Complex-Valued Dataset and Network Construction for Single-Shot Phase Retrieval**.

Long Chen, Yixiao Yang, Ziyang Li, Zhengjun Liu, and Ran Tao  
**Accepted for publication in Optics Express.**

<details>
<summary>Dataset construction</summary>

![Reference-guided dataset construction](assets/dataset_construction.png)

</details>

<details>
<summary>CAU-Net architecture</summary>

![CAU-Net architecture](assets/caunet.png)

</details>

## Results

Bee wing: amplitude and phase reconstructed by CAU-Net from a single measurement, compared with the multi-distance reference.

![Bee-wing measurement and CAU-Net reconstructions compared with the multi-distance reference](assets/beewing_comparison.png)

## Installation

Tested with Python 3.12.3, PyTorch 2.8.0+cu128, and NumPy 2.2.6.

```bash
pip install -r requirements.txt
```

## Download

Download the data and pretrained weights from [Baidu Netdisk](https://pan.baidu.com/s/1j7pLl99lGYRBH89WUomtuw?pwd=y2ve) (code: `y2ve`) and place them at:

```text
ckpts/model_epoch_200.pth
dataset_construction/ckpts/predictor_amp2phs_u2os.pt
datasets/synthetic_dataset_1600.npz
datasets/reference_u2os.mat
```

## Single-image inference

```bash
python test_example.py --input test_example/measurements/sample01_2mm_1.67um.png --distance-mm 2 --pixel-size-um 1.67
```

Amplitude and phase PNGs are saved to `test_example/reconstructions/`.

## Training

```bash
python train.py
```


## Dataset construction

Use the 256 × 256 **other (negative set)** images from [Linnaeus 5](https://chaladze.com/l5/). Combine the 1,200 training and 400 test images in `datasets/pinet_1600/`, named `1_256.jpg` through `1600_256.jpg`.

With the downloaded reference field and pretrained predictor, generate amplitude and phase labels:

```bash
python -m dataset_construction.run_pipeline --ref u2os --phase 3
```

## Citation

```bibtex
@article{chen2026caunet,
  title   = {Reference-Guided Complex-Valued Dataset and Network Construction for Single-Shot Phase Retrieval},
  author  = {Chen, Long and Yang, Yixiao and Li, Ziyang and Liu, Zhengjun and Tao, Ran},
  journal = {Optics Express},
  year    = {2026},
  note    = {Accepted for publication}
}
```
