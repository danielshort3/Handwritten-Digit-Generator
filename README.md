# Handwritten Digit Generator

How well does the convolutional variational autoencoder reconstruct MNIST digits, and how much do its generated images vary? The [saved model](model/VAE.pth) reconstructed 10,000 test images with **0.006243 mean squared error per pixel**. A fixed image made by averaging the 60,000 training examples scored 0.067470. Lower is better on this scale.

The original training loop used test loss for learning-rate adjustments and early stopping. These measurements describe the historical checkpoint on data used for selection. A clean estimate of generalization requires a fresh training run using the separate validation split below.

## Reproduce the CPU evaluation

The repository includes the [MNIST image files](data/MNIST/raw) and weights. Use Python 3.13 with PyTorch and torchvision. The recorded run used CPU PyTorch 2.15.0 and torchvision 0.29.2.

```bash
python benchmark.py
python -m unittest -v
```

[The evaluator](benchmark.py) scales grayscale pixels to 0–1 and decodes the posterior mean for each image. This avoids sampling noise in reconstruction. It reports the per-digit counts and errors in [benchmark.json](benchmark.json), along with the checkpoint fingerprint. Digits labeled 1 had the lowest error (0.002617). Digits labeled 8 had the highest (0.008704).

| Pixel variation check | Mean squared distance |
|---|---:|
| 5,000 pairs decoded from independent standard normal vectors | 0.106210 |
| 5,000 pairs of shuffled MNIST test images | 0.134117 |

Seed 42 determines 10,000 draws from the 20-dimensional prior and a shuffle of the test set. Pair the first half of each set with the second half so each image appears once. The generated pairs have less pixel variation on average. This measure cannot establish legibility, class coverage or novelty. See the [saved latent walk](latent_grid_walk.gif) for a visual example.

## Future training

The [notebook](handwritten_digit_generator.ipynb) and benchmark share [one VAE implementation](vae.py). A seeded split assigns 54,000 examples to training and 6,000 to validation. Validation loss controls scheduling, early stopping and checkpoint selection. Training saves `model/VAE-validation.pth`, leaving the historical weights intact. The notebook restores the best validation checkpoint before evaluating the 10,000 official test examples.

Run the notebook from the repository root with PyTorch, torchvision, NumPy, scikit-learn, matplotlib and tqdm. Later exploratory clustering cells use RAPIDS cuML and require a compatible GPU. The original notebook recorded a missing dependency at that step. The saved illustrations come from the original run. The CPU benchmark works without those optional cells.
