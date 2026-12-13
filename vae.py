"""The convolutional VAE shared by training and evaluation."""
import torch
from torch import nn
from torch.nn import functional as F

LATENT_DIM = 20


class VAE(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM):
        super(VAE, self).__init__()
        # Encoder layers
        self.encoder_conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=4, stride=2, padding=1)
        self.encoder_conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4, stride=2, padding=1)
        self.encoder_conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=4, stride=2, padding=1)
        self.fc_mu = nn.Linear(128 * 3 * 3, latent_dim)
        self.fc_logvar = nn.Linear(128 * 3 * 3, latent_dim)

        # Decoder layers
        self.fc_decoder = nn.Linear(latent_dim, 128 * 3 * 3)
        self.decoder_conv1 = nn.ConvTranspose2d(in_channels=128, out_channels=64, kernel_size=4, stride=2, padding=1)
        self.decoder_conv2 = nn.ConvTranspose2d(in_channels=64, out_channels=32, kernel_size=4, stride=2, padding=0)
        self.decoder_conv3 = nn.ConvTranspose2d(in_channels=32, out_channels=1, kernel_size=4, stride=2, padding=1)

    def encode(self, x):
        """
        Encodes the input image to latent space.

        Parameters:
        - x (Tensor): Input image batch.

        Returns:
        - mu (Tensor): Mean of the latent space.
        - logvar (Tensor): Log variance of the latent space.
        """
        h1 = F.relu(self.encoder_conv1(x))
        h2 = F.relu(self.encoder_conv2(h1))
        h3 = F.relu(self.encoder_conv3(h2))
        h3 = h3.view(-1, 128 * 3 * 3)
        return self.fc_mu(h3), self.fc_logvar(h3)

    def reparameterize(self, mu, logvar):
        """
        Reparameterization trick to sample from N(mu, var) from N(0,1).

        Parameters:
        - mu (Tensor): Mean of the latent space.
        - logvar (Tensor): Log variance of the latent space.

        Returns:
        - z (Tensor): Sampled latent vector.
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        """
        Decodes the latent vector back to image space.

        Parameters:
        - z (Tensor): Latent vector.

        Returns:
        - Tensor: Reconstructed image batch.
        """
        h3 = F.relu(self.fc_decoder(z))
        h3 = h3.view(-1, 128, 3, 3)
        h4 = F.relu(self.decoder_conv1(h3))
        h5 = F.relu(self.decoder_conv2(h4))
        return torch.sigmoid(self.decoder_conv3(h5))

    def forward(self, x):
        """
        Forward pass through the network.

        Parameters:
        - x (Tensor): Input image batch.

        Returns:
        - Tensor: Reconstructed image batch.
        - mu (Tensor): Mean of the latent space.
        - logvar (Tensor): Log variance of the latent space.
        """
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

def training_split(data, seed=42):
    """Hold 10% of the original training set out for model selection."""
    n_valid = len(data) // 10
    return torch.utils.data.random_split(
        data, [len(data) - n_valid, n_valid],
        generator=torch.Generator().manual_seed(seed)
    )
