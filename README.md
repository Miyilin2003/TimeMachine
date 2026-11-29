<h1 align="center">TimeMachine</h1>
<h3 align="center">Fine-Grained Facial Age Editing with Identity Preservation</h3>
<p align="center"><a href="https://arxiv.org/abs/2508.11284">Paper</a> · <a href="https://miyilin2003.github.io/TimeMachine/">Project</a> · <a href="https://drive.google.com/drive/folders/13yIg3XO-J4KkgJZTNO3n4MMdShdB6rqA?usp=drive_link">Models</a></p>
<p align="center"><sub><b>English</b> / <a href="README.zh-CN.md">简体中文</a></sub></p>

<p align="center"><a href="assets/teaser.jpg"><img src="assets/teaser.jpg" width="100%" alt="TimeMachine age editing results"></a></p>

## Method

TimeMachine combines description text, numerical age text, identity embeddings, and an age codebook through separate cross-attention branches. ACG is used during training only.

<p align="center"><a href="assets/pipeline.pdf"><img src="assets/pipeline.png" width="850" alt="TimeMachine pipeline"></a></p>

## Installation

```bash
conda env create -f environment.yml
conda activate timemachine
```

Environment: Python 3.9, PyTorch 2.1.0 / CUDA 12.1, Diffusers 0.31.0, and Transformers 4.46.0.

## Models

Download the models from [Google Drive](https://drive.google.com/drive/folders/13yIg3XO-J4KkgJZTNO3n4MMdShdB6rqA?usp=drive_link), then place `ckpt/` and `external_models/` in the repository root:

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

## Inference

Run an example image with its JSON configuration:

```bash
python infer.py \
  --input examples/22480/input.png \
  --output outputs/22480 \
  --config examples/22480/config.json
```

Replace `22480` in all three paths with `23850`, `9427`, `1468`, or `3653` to run another example.

Run your own image:

```bash
python infer.py \
  --input path/to/portrait.jpg \
  --output outputs/custom \
  --prompt "A portrait of a person"
```

New portraits are cropped automatically, with identity features and masks extracted using local models. The default target ages are 10, 20, 30, 40, 50, 60, and 70. One image per age is saved directly to the specified output directory.

Use `--ages`, `--strength`, `--seed`, and other options to adjust the results. Command-line arguments override the JSON configuration. See `python infer.py --help` for all options.

## Citation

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
