# MAVL

**English** | [简体中文](README_zh-CN.md)

**MAVL is a multimodal and cross-view geo-localization framework for aerial imagery.** Given an aerial image, MAVL searches a georeferenced gallery for the most likely map regions. These candidates provide starting points for precise localization.

MAVL uses vision–language bridging to learn which geographic structures and spatial relationships images of the same place share across sensors and viewpoints. It supports geo-localization in both directions for SAR and optical imagery, infrared and optical imagery, and drone and satellite RGB imagery.

[Run inference](#one-command-inference) · [See retrieval examples](#retrieval-examples)

## Model Weights

All five checkpoints are in one folder. Download the checkpoint for your dataset and place it in `weights/`.

[Baidu Netdisk weight folder](https://pan.baidu.com/s/1Oyw6nLbM4mbawom2EVYWxA?pwd=ex8y) · [Google Drive weight folder](https://drive.google.com/drive/folders/1SfoTRKsYjIa80E-efzOVxZR2BJ4W7F11?usp=sharing)

| Dataset | Checkpoint |
|---|---|
| CrossGeo SAR 10 m | `mavl_sar10m.pt` |
| CrossGeo SAR 3 m | `mavl_sar3m.pt` |
| CrossGeo SAR Submeter | `mavl_sar_submeter.pt` |
| CrossGeo IR | `mavl_ir.pt` |
| University-1652 | `mavl_university1652.pt` |

File checksums are listed in [`weights.json`](weights.json).

## Installation

Python 3.11 is recommended.

```bash
git clone https://github.com/yeyuanxin110/MAVL.git
cd MAVL

conda create -n mavl python=3.11 -y
conda activate mavl

# Install a PyTorch build suitable for your CUDA/CPU environment first.
pip install -r requirements.txt
```

On the first run, PyTorch Hub downloads the official DINOv3 source code. To use an existing local DINOv3 checkout, pass `--dinov3-repo /path/to/dinov3`.

## One-Command Inference

Download the four CrossGeo archives from the shared data folder.

[Baidu Netdisk data folder](https://pan.baidu.com/s/1pLzLfwdy9N3lfOZBWKNRgg?pwd=4bpk) · [Google Drive data folder](https://drive.google.com/drive/folders/13kVEdHfTzoXT8FtMQxJOKMwvNiy9OXOY?usp=sharing)

Extract each dataset archive to the folder listed below. Once the data and matching weight are in place, run the corresponding command from the repository directory. The script prints the metrics for both retrieval directions and saves a JSON file in `outputs/`. A CUDA GPU is recommended for running a full dataset.

| Data | Data folder | Run |
|---|---|---|
| `CrossGeo-SAR-10m.zip` | `data/crossgeo-sar-10m/` | `python eval_crossgeo_sar10m.py` |
| `CrossGeo-SAR-3m.zip` | `data/crossgeo-sar-3m/` | `python eval_crossgeo_sar3m.py` |
| `CrossGeo-SAR-Submeter.zip` | `data/crossgeo-sar-submeter/` | `python eval_crossgeo_sar_submeter.py` |
| `CrossGeo-IR.zip` | `data/crossgeo-ir/` | `python eval_crossgeo_ir.py` |
| [University-1652 official dataset](https://github.com/layumi/University1652-Baseline#about-dataset) | `data/university1652/` | `python eval_university1652.py` |

For example, these are the file locations for CrossGeo SAR 10 m.

```text
MAVL/
├── data/
│   └── crossgeo-sar-10m/
│       ├── manifest.json
│       └── images/
├── weights/
│   └── mavl_sar10m.pt
└── eval_crossgeo_sar10m.py
```

For University-1652, place the official `test/` directory under `data/university1652/`. If the dataset is already stored elsewhere, pass its folder with `--data`.

## Retrieval Examples

Each CrossGeo row shows a query image and the three optical map candidates returned by MAVL. Green borders mark correct matches.

### CrossGeo SAR 10 m

![Three CrossGeo SAR 10 m queries with their top three optical map candidates](examples/crossgeo-sar-10m.jpg)

### CrossGeo SAR 3 m

![Three CrossGeo SAR 3 m queries with their top three optical map candidates](examples/crossgeo-sar-3m.jpg)

### CrossGeo SAR Submeter

![Three CrossGeo submeter SAR queries with their top three optical map candidates](examples/crossgeo-sar-submeter.jpg)

### CrossGeo IR

![Three CrossGeo infrared queries with their top three optical map candidates](examples/crossgeo-ir.jpg)

### University-1652

Each row shows a drone query and MAVL's top three satellite candidates. The green border marks the correct match, ranked first in all three examples.

![Three University-1652 drone query images and their top three satellite candidates, with the correct match ranked first in every row](examples/university-1652.jpg)

## License

The original code in this repository is released under the MIT License. DINOv3 is provided by Meta under the separate [DINOv3 License](licenses/DINOv3_LICENSE.md). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) before using the model or its weights.

## Support

Please open a GitHub issue and include the command, operating system, PyTorch version, and complete error message.
