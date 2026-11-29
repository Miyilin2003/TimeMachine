<h1 align="center">TimeMachine</h1>
<h3 align="center">保持身份的细粒度人脸年龄编辑</h3>
<p align="center"><a href="https://arxiv.org/abs/2508.11284">论文</a> · <a href="https://miyilin2003.github.io/TimeMachine/">项目主页</a> · <a href="https://drive.google.com/drive/folders/13yIg3XO-J4KkgJZTNO3n4MMdShdB6rqA?usp=drive_link">模型下载</a></p>
<p align="center"><sub><a href="README.md">English</a> / <b>简体中文</b></sub></p>

<p align="center"><a href="assets/teaser.jpg"><img src="assets/teaser.jpg" width="100%" alt="TimeMachine age editing results"></a></p>

## 方法

TimeMachine 通过独立的交叉注意力分支结合描述文本、数值年龄文本、身份 embedding 和年龄 codebook。ACG 模块仅在训练时使用。

<p align="center"><a href="assets/pipeline.pdf"><img src="assets/pipeline.png" width="850" alt="TimeMachine pipeline"></a></p>

## 环境安装

```bash
conda env create -f environment.yml
conda activate timemachine
```

环境版本：Python 3.9、PyTorch 2.1.0 / CUDA 12.1、Diffusers 0.31.0、Transformers 4.46.0。

## 模型下载

从 [Google Drive](https://drive.google.com/drive/folders/13yIg3XO-J4KkgJZTNO3n4MMdShdB6rqA?usp=drive_link) 下载模型，将 `ckpt/` 和 `external_models/` 放到仓库根目录：

```text
TimeMachine/
├── ckpt/
│   ├── Time Machine.bin
│   └── age_codebook.pt
└── external_models/
    ├── stable-diffusion-v1-5/
    ├── sd-vae-ft-mse/
    ├── insightface/
    └── parsing_bisenet.pth
```

## 推理

使用示例图及其对应的 JSON 配置：

```bash
python infer.py \
  --input examples/22480/input.png \
  --output outputs/22480 \
  --config examples/22480/config.json
```

将三个路径中的 `22480` 替换为 `23850`、`9427`、`1468` 或 `3653`，即可运行其他示例。

使用自己的图片：

```bash
python infer.py \
  --input path/to/portrait.jpg \
  --output outputs/custom \
  --prompt "A portrait of a person"
```

新图片默认裁切人脸，身份特征和 mask 均使用本地模型提取。默认目标年龄为 10、20、30、40、50、60、70，每个年龄保存一张图片，直接写入指定输出目录。

可通过 `--ages`、`--strength`、`--seed` 等参数调整结果；命令行参数优先于 JSON 配置。完整选项见 `python infer.py --help`。

## 引用

```bibtex
@misc{mi2025timemachine,
  title={TimeMachine: Fine-Grained Facial Age Editing with Identity Preservation},
  author={Yilin Mi and Qixin Yan and Zheng-Peng Duan and Chunle Guo and Hubery Yin and Hao Liu and Chen Li and Jing Lyu and Chongyi Li},
  year={2025},
  eprint={2508.11284},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  doi={10.48550/arXiv.2508.11284},
  url={https://arxiv.org/abs/2508.11284}
}
```
