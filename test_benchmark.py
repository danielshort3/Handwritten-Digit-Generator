import json
from pathlib import Path
import unittest

import torch

from benchmark import pair_mse
from vae import VAE, training_split


class BenchmarkTest(unittest.TestCase):
    def test_validation_partition(self):
        full = range(60000)
        train, valid = training_split(full)
        self.assertEqual((len(train), len(valid)), (54000, 6000))
        self.assertTrue(set(train.indices).isdisjoint(valid.indices))
        self.assertEqual(len(set(train.indices + valid.indices)), len(full))
        self.assertEqual(valid.indices, training_split(full)[1].indices)

    def test_shapes_and_distance(self):
        net = VAE(latent_dim=7).eval()
        x = torch.zeros(2, 1, 28, 28)
        with torch.inference_mode():
            mean, _ = net.encode(x)
            self.assertEqual(net.decode(mean).shape, x.shape)
        self.assertEqual(pair_mse(x), 0.0)
        x[0].fill_(1)
        self.assertEqual(pair_mse(x), 1.0)

    def test_model_selection_uses_validation(self):
        nb = Path(__file__).parent / "handwritten_digit_generator.ipynb"
        code = ["".join(c["source"]) for c in json.loads(nb.read_text(encoding="utf8"))["cells"]]
        train = next(s for s in code if s.startswith("def train_model("))
        self.assertNotIn("test_dataloader", train)
        self.assertIn("scheduler.step(avg_validation_loss)", train)
        self.assertTrue(any("VAE-validation.pth" in s for s in code))
