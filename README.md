<div align="center">

<h1>Beyond Known Categories</h1>
<h3>Open-Vocabulary Salient Instance Segmentation for Underwater Scenes</h3>

<br/>

<!-- [![Paper](https://img.shields.io/badge/Paper-arXiv-red?style=flat-square)](https://arxiv.org/) -->
[![License](https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)

<br/>

> 💡 **Encountered a bug or have a question?** Feel free to [open an issue](https://github.com/Linzy0227/OV-USIS/issues).

</div>

---

## More Visualizations

![visualization](figs/more_visual.png)

---

## 🛠 Installation

See [installation instructions](INSTALL.md).


---

## 🚀 Getting Started

### Download pretrained weights

Downloads ConvNeXt-CLIP, DepthAnything V2, and BioCLIP:

```bash
sh download.sh
```

### Prepare the dataset

Download the [dataset](https://drive.google.com/file/d/14tbW3Ie8MfVjQy9DJKXnFlJ_g-6Z6xcX/view), then organize them as follows:


```text
dataset/
├── train/
├── val/
└── annotations/
```

Place the dataset in this project's `dataset/` directory as shown above.


### Train

```bash
sh train.sh
```

Edit `train.sh` to choose the GPUs, GPU count, and configuration. 

Adjust batch size and learning rate in the config when scaling across multiple
GPUs.

### Evaluate

```bash
sh test.sh
```

Edit `test.sh` to choose the GPU, configuration, and checkpoint path. 

## 🙏 Acknowledgements

We thank the authors of the following excellent works:

- [Mask2Former](https://github.com/facebookresearch/Mask2Former)
- [FC-CLIP](https://github.com/bytedance/fc-clip)
- [MARIS](https://github.com/LiBingyu01/MARIS/tree/main)

