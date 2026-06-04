# Fine-Grained Flower Classification: ConvNeXt vs Vision Transformer

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6-ee4c2c.svg)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.4-76b900.svg)](https://developer.nvidia.com/cuda-toolkit)
[![License](https://img.shields.io/badge/license-GNU%20GPLv3-brightgreen)](LICENSE)

A comprehensive deep learning project comparing **ConvNeXt-Tiny** and **Vision Transformer (ViT-Base/16)** for fine-grained flower species classification on the **Oxford 102 Flowers** dataset. This project demonstrates modern training techniques including mixed-precision training, advanced data augmentation, and thorough model evaluation

## Project Overview

### Objective

Classify 102 different flower species using state-of-the-art computer vision architectures, comparing:
- **ConvNeXt-Tiny** (modern CNN) vs **Vision Transformer (ViT-Base/16)**
- **Fine-tuning** (transfer learning) vs **Training from scratch**
- Impact of pretraining on fine-grained classification

### Key Results

| Model         | Training Method           | Test Accuracy | Parameters |
|-------        |----------------           |---------------|------------|
| ConvNeXt-Tiny | Fine-tuned (ImageNet-21k) | **98.89%**    | 28M        |
| ConvNeXt-Tiny | From scratch              | 20.78%        | 28M        |
| ViT-Base/16   | From scratch              | 37.5%         | 86M        |
| ViT-Base/16   | Fine-tuned (ImageNet-21k) | **97.93%**    | 86M        |

## Training Techniques

- **Mixed Precision Training (AMP)** — Utilizes RTX 3060 Tensor Cores for 1.5-2x speedup
- **Advanced Data Augmentation**
  - MixUp (Zhang et al., 2018)
  - CutMix (Yun et al., 2019)
- **Label Smoothing** — 0.1 smoothing factor
- **Learning Rate Scheduling** — Warmup + Cosine Annealing
- **Gradient Clipping** — Prevents exploding gradients

## Evaluation & Visualisation

- **Classification Report** — Precision, Recall, F1-score per class
- **Normalized Confusion Matrix** — Per-class accuracy visualization
- **t-SNE Feature Visualization** — 2D projection of learned embeddings
- **GPU Metrics Logging** — Memory, utilization, power, temperature

## Dataset

**Oxford 102 Flowers Dataset**
- Source: [Oxford 102 Category Flower Dataset Maria-Elena Nilsback and Andrew Zisserman](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/)
- Images: 8189 total
- Classes: 102 Flower Species
- Split: Train(1020) / Validation (1020) / Test (6149)
- Challenge: Fine-grained classification with high intra class variance

## References
- Liu, Z., et al. (2022). A ConvNet for the 2020s. CVPR 2022
- Dosovitskiy, A., et al. (2021). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. ICLR 2021
- Zhang, H., et al. (2018). mixup: Beyond Empirical Risk Minimization. ICLR 2018
- Yun, S., et al. (2019). CutMix: Regularization Strategy to Train Strong Classifiers. ICCV 2019
- Nilsback, M-E. & Zisserman, A. (2008). Automated Flower Classification over a Large Number of Classes. ICVGIP 2008.

## Acknowledgements

- Oxford Visual Geometry Group for Flowers-102 Dataset
- Hugging Face timm library for pretrained models
