"""Offline descriptive evaluation of the original MNIST VAE."""
from hashlib import sha256
from pathlib import Path
import json

import torch
from torchvision.datasets import MNIST
from vae import LATENT_DIM, VAE

ROOT = Path(__file__).resolve().parent
SEED = 42


def pair_mse(images):
    """Mean pixel squared distance within disjoint pairs."""
    a, b = images.flatten(1).chunk(2)
    return round((a - b).square().double().mean().item(), 8)


@torch.inference_mode()
def evaluate():
    torch.set_num_threads(2)
    path = ROOT / "model/VAE.pth"
    vae = VAE()
    vae.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    vae.eval()
    test = MNIST(ROOT / "data", train=False, download=False)
    train = MNIST(ROOT / "data", train=True, download=False)
    x = test.data.unsqueeze(1).float().div(255)
    reference = train.data.sum(0, dtype=torch.float64) / (255 * len(train))
    estimates = torch.cat([vae.decode(vae.encode(batch)[0]) for batch in x.split(128)])
    errors = (x - estimates).square().flatten(1).double().mean(1)
    generator = torch.Generator().manual_seed(SEED)
    z = torch.randn(len(x), LATENT_DIM, generator=generator)
    synthetic = torch.cat([vae.decode(batch) for batch in z.split(128)])
    real = x[torch.randperm(len(x), generator=generator)]
    assert estimates.shape == synthetic.shape == x.shape
    return {
        "model_sha256": sha256(path.read_bytes()).hexdigest(), "torch": str(torch.__version__),
        "images": len(x), "seed": SEED,
        "scope": "Historical checkpoint selected with test loss. Descriptive replay only.",
        "posterior_mean_pixel_mse": round(errors.mean().item(), 8),
        "training_mean_image_mse": round((x - reference).square().mean().item(), 8),
        "by_digit": {str(d): {"n": int((test.targets == d).sum()),
                              "mse": round(errors[test.targets == d].mean().item(), 8)}
                     for d in range(10)},
        "pairs": len(x) // 2, "prior_pair_mse": pair_mse(synthetic),
        "observed_pair_mse": pair_mse(real),
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
