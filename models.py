import torch
import torch.nn as nn
import torch.nn.functional as F
import os

class Autoencoder(nn.Module):
    """Auto-encodeur classique"""
    def __init__(self, input_dim, hidden_dims=[128, 64, 32]):
        super(Autoencoder, self).__init__()
        
        # Encodeur
        encoder_layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            prev_dim = hidden_dim
        
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Décodeur (symétrique)
        decoder_layers = []
        hidden_dims_rev = hidden_dims[::-1]
        prev_dim = hidden_dims_rev[0]
        for hidden_dim in hidden_dims_rev[1:]:
            decoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            prev_dim = hidden_dim
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        
        self.decoder = nn.Sequential(*decoder_layers)
    
    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

class DenoisingAutoencoder(Autoencoder):
    """Auto-encodeur avec débruitage"""
    def __init__(self, input_dim, hidden_dims=[128, 64, 32], noise_factor=0.1):
        super().__init__(input_dim, hidden_dims)
        self.noise_factor = noise_factor
    
    def add_noise(self, x):
        """Ajoute du bruit gaussien aux données"""
        noise = torch.randn_like(x) * self.noise_factor
        return x + noise
    
    def forward(self, x):
        # Ajout de bruit à l'entrée
        x_noisy = self.add_noise(x)
        encoded = self.encoder(x_noisy)
        decoded = self.decoder(encoded)
        return decoded

class SparseAutoencoder(Autoencoder):
    """
    Auto-encodeur Sparse (avec contrainte de parcimonie via divergence KL).
    Hérite de la classe Autoencoder de base.
    """

    def __init__(self, input_dim, hidden_dims=[128, 64, 32], sparsity_weight=0.01):
        super().__init__(input_dim, hidden_dims)
        self.sparsity_weight = sparsity_weight

    def kl_divergence(self, rho, rho_hat, eps=1e-8):
        """
        Calcule la divergence de Kullback-Leibler entre rho (valeur cible)
        et rho_hat (activation moyenne des neurones cachés).
        On utilise torch.clamp pour éviter les log(0) ou divisions infinies.
        """
        rho_hat = torch.clamp(rho_hat, eps, 1 - eps)
        return rho * torch.log(rho / rho_hat) + (1 - rho) * torch.log((1 - rho) / (1 - rho_hat))

    def forward(self, x):
        """
        Passe avant du réseau : encode puis décode.
        Retourne un tuple (decoded, encoded) afin d'utiliser les deux dans la loss.
        """
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded,encoded

    def loss_function(self, output, x, rho=0.05):
        """
        Calcule la loss = MSE + β * KL(rho || rho_hat)
        où rho_hat est la moyenne des activations (encoded) sur le batch.
        """
        x_recon, encoded = output

        # Erreur de reconstruction (MSE)
        recon_loss = F.mse_loss(x_recon, x)

        # Moyenne des activations cachées (probabilité moyenne d’activation)
        rho_hat = torch.mean(encoded, dim=0)

        # Contrainte de sparsité
        sparsity_loss = torch.sum(self.kl_divergence(rho, rho_hat))

        # Combinaison des deux
        total_loss = recon_loss + self.sparsity_weight * sparsity_loss
        return total_loss

class VariationalAutoencoder(nn.Module):
    """Variational Autoencoder (VAE)"""
    def __init__(self, input_dim, hidden_dims=[128, 64], latent_dim=20):
        super(VariationalAutoencoder, self).__init__()
        
        # Encodeur
        encoder_layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
            ])
            prev_dim = hidden_dim
        
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Couches pour mu et logvar
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[-1], latent_dim)
        
        # Décodeur
        decoder_layers = []
        prev_dim = latent_dim
        for hidden_dim in hidden_dims[::-1]:
            decoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
            ])
            prev_dim = hidden_dim
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        
        self.decoder = nn.Sequential(*decoder_layers)
    
    def reparameterize(self, mu, logvar):
        """Reparametrization trick"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x):
        # Encodage
        h = self.encoder(x)
        mu, logvar = self.fc_mu(h), self.fc_logvar(h)
        
        # Reparametrization
        z = self.reparameterize(mu, logvar)
        
        # Décodage
        recon_x = self.decoder(z)
        return recon_x, mu, logvar
    
    def loss_function(self, recon_x, x, mu, logvar):
        """Loss VAE = reconstruction loss + KL divergence"""
        recon_loss = F.mse_loss(recon_x, x)
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return recon_loss + 0.001 * kl_loss  # Beta-VAE avec faible poids sur KL
