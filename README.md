# Handwritten Digit Generator

This repository contains a project aimed at training a Variational Autoencoder (VAE) on the MNIST dataset. The project includes data preparation, model definition, training and evaluation procedures, and various visualizations and analyses of the results.

## Quick start

View the [saved latent-space animation](./latent_grid_walk.gif) to see how decoded digits change as the latent coordinates move. The [generator notebook](./handwritten_digit_generator.ipynb) includes the architecture, training code and saved visualizations. Both previews open directly on GitHub.

To check the decoder on CPU, open the notebook in a Python kernel with PyTorch. Run **Hyperparameters**, then these imports and the `class VAE` cell under **Model Architecture**.

```python
import torch
from torch import nn
from torch.nn import functional as F
```

Run this next cell to pass one 20-dimensional vector through the decoder.

```python
with torch.inference_mode():
    image = VAE().eval().decode(torch.zeros(1, LATENT_DIM))
print(tuple(image.shape))
```

The output `(1, 1, 28, 28)` is one grayscale digit-sized image. This checks the decoder's dimensions with newly initialized weights. The animation shows saved model output.

## Table of Contents

- [Introduction](#introduction)
- [Model Architecture](#model-architecture)
- [Quick start](#quick-start)
- [Revisiting the experiment](#revisiting-the-experiment)
- [Visualizations](#visualizations)
- [Data Analysis](#data-analysis)
- [Error Analysis](#error-analysis)

## Introduction

This project demonstrates the use of a Variational Autoencoder (VAE) to learn a latent representation of MNIST digit images. The VAE model is trained to encode input images into a latent space and then decode them back to reconstruct the original images. The project includes steps for training the model, testing it, and performing various visualizations and analyses to understand the learned latent space.

## Model Architecture

The VAE consists of an encoder and a decoder:
- **Encoder:** Three convolutional layers to encode input images into a latent space.
- **Decoder:** Three transposed convolutional layers to reconstruct images from the latent space.
- **Reparameterization Trick:** Used to sample from the latent space during training.

## Revisiting the experiment

The original MNIST files are in [data/MNIST/raw](./data/MNIST/raw). To use them offline, run the notebook from the repository root and set `download=False` in both `datasets.MNIST` calls. The **Model Training** section starts the training loop. **Model Saving and Loading** writes the model to [model/VAE.pth](./model/VAE.pth) before loading it again.

The later clustering and dimensionality-reduction cells import RAPIDS cuML and require a compatible GPU environment. The saved notebook records a missing-`cuml` error at HDBSCAN, with no saved results in the following analysis cells.

## Visualizations

The notebook includes the following plotting examples.
- Original and reconstructed images.
- Latent space representations with PCA, t-SNE, and UMAP.
- Generated images by sampling from the latent space.
- UMAP plot with annotated outliers and cluster centroids.

## Data Analysis

The project includes analyses like:
- Clustering of latent space representations using HDBSCAN and DBSCAN.
- Calculation and visualization of cluster centroids.
- Outlier detection and nearest cluster calculation.
- Visualization of outliers and their reconstruction.

## Error Analysis

Error analysis includes:
- Displaying images with the highest and lowest reconstruction errors.
- Randomly selecting and displaying images with their reconstruction errors.
- Calculating and displaying average reconstruction error per digit.

For the implementation and saved outputs, see the [generator notebook](./handwritten_digit_generator.ipynb).
