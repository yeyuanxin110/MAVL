# MAVL

[English](README.md) | **简体中文**

**MAVL 是一个面向航空影像的跨模态跨视角地理定位框架。** 给定一幅待定位影像，MAVL 从带地理参考的图库中检索最可能对应的地图区域，为后续精细定位提供候选位置。

MAVL 以视觉–语言桥接为核心，利用对共同地物及其空间关系的描述，学习如何在传感器和视角变化时识别同一地点。它支持 SAR 与光学、红外与光学，以及无人机与卫星 RGB 影像的双向定位。

[运行推理](#一键推理) · [查看检索示例](#检索示例)

## 模型权重

五份权重放在同一个网盘目录。下载对应数据集的权重，放入 `weights/`。

[百度网盘权重目录](https://pan.baidu.com/s/1Oyw6nLbM4mbawom2EVYWxA?pwd=ex8y) · [Google Drive 权重目录](https://drive.google.com/drive/folders/1SfoTRKsYjIa80E-efzOVxZR2BJ4W7F11?usp=sharing)

| 数据集 | 权重文件 |
|---|---|
| CrossGeo SAR 10 米 | `mavl_sar10m.pt` |
| CrossGeo SAR 3 米 | `mavl_sar3m.pt` |
| CrossGeo SAR 亚米级 | `mavl_sar_submeter.pt` |
| CrossGeo 红外 | `mavl_ir.pt` |
| University-1652 | `mavl_university1652.pt` |

文件校验值见 [`weights.json`](weights.json)。

## 环境安装

建议使用 Python 3.11。

```bash
git clone https://github.com/yeyuanxin110/MAVL.git
cd MAVL

conda create -n mavl python=3.11 -y
conda activate mavl

# 请先根据本机CUDA或CPU环境安装合适版本的PyTorch。
pip install -r requirements.txt
```

首次运行时，PyTorch Hub会下载DINOv3官方源码。如果本地已有DINOv3源码，可通过`--dinov3-repo /path/to/dinov3`指定。

## 一键推理

四个 CrossGeo 数据压缩包放在同一个网盘目录。

[百度网盘数据目录](https://pan.baidu.com/s/1pLzLfwdy9N3lfOZBWKNRgg?pwd=4bpk) · [Google Drive 数据目录](https://drive.google.com/drive/folders/13kVEdHfTzoXT8FtMQxJOKMwvNiy9OXOY?usp=sharing)

将数据压缩包解压到下表对应的数据目录。放好数据和权重后，在仓库目录运行对应命令。脚本会打印双向检索指标，并将结果保存为 `outputs/` 下的 JSON 文件。整套数据推理建议使用 CUDA GPU。

| 数据 | 数据目录 | 运行命令 |
|---|---|---|
| `CrossGeo-SAR-10m.zip` | `data/crossgeo-sar-10m/` | `python eval_crossgeo_sar10m.py` |
| `CrossGeo-SAR-3m.zip` | `data/crossgeo-sar-3m/` | `python eval_crossgeo_sar3m.py` |
| `CrossGeo-SAR-Submeter.zip` | `data/crossgeo-sar-submeter/` | `python eval_crossgeo_sar_submeter.py` |
| `CrossGeo-IR.zip` | `data/crossgeo-ir/` | `python eval_crossgeo_ir.py` |
| [University-1652 官方数据](https://github.com/layumi/University1652-Baseline#about-dataset) | `data/university1652/` | `python eval_university1652.py` |

以 CrossGeo SAR 10 米为例，解压数据并放好权重后的目录结构如下。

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

将 University-1652 的官方 `test/` 目录放入 `data/university1652/`。已有数据时，也可通过 `--data` 指定数据目录。

## 检索示例

CrossGeo 的每一行展示一幅查询影像和 MAVL 排在前三位的光学地图候选。绿色边框标出正确匹配。

### CrossGeo SAR 10 米

![CrossGeo SAR 10 米组的三幅查询影像及各自的前三幅光学地图候选](examples/crossgeo-sar-10m.jpg)

### CrossGeo SAR 3 米

![CrossGeo SAR 3 米组的三幅查询影像及各自的前三幅光学地图候选](examples/crossgeo-sar-3m.jpg)

### CrossGeo SAR 亚米级

![CrossGeo SAR 亚米级组的三幅查询影像及各自的前三幅光学地图候选](examples/crossgeo-sar-submeter.jpg)

### CrossGeo 红外

![CrossGeo 红外组的三幅查询影像及各自的前三幅光学地图候选](examples/crossgeo-ir.jpg)

### University-1652

每行展示一幅无人机查询影像和 MAVL 返回的前三幅卫星影像。绿框标出正确匹配，三个案例均排第一。

![University-1652 三幅无人机查询影像及各自的前三幅卫星候选，每行正确匹配均排第一](examples/university-1652.jpg)

## 许可证

本仓库原创代码采用MIT许可证。DINOv3由Meta按照单独的[DINOv3许可证](licenses/DINOv3_LICENSE.md)提供。使用模型或权重前，请阅读[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 问题反馈

请在GitHub提交Issue，并附上运行命令、操作系统、PyTorch版本和完整报错信息。
