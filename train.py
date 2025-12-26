import os
import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import f1_score
from models import SparseAutoencoder, VariationalAutoencoder


class AutoencoderTrainer:
    """Classe générique d'entraînement et d'évaluation pour autoencodeurs"""

    def __init__(self, model, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        print(f"🧠 Modèle : {self.model.__class__.__name__} — Appareil : {self.device}")

    # ============================================================
    # 🚀 FONCTION D’ENTRAÎNEMENT
    # ============================================================
    def train(self, train_loader, val_loader, epochs=50, lr=1e-3, patience=10):
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        best_val_loss = float('inf')
        patience_counter = 0

        for epoch in range(epochs):
            self.model.train()
            train_loss = 0.0

            for (x,) in train_loader:
                x = x.to(self.device)
                optimizer.zero_grad()

                # 🔧 Sélection automatique du calcul de loss selon le modèle
                if isinstance(self.model, SparseAutoencoder):
                    x_recon, encoded = self.model(x)
                    loss = self.model.loss_function((x_recon, encoded), x)
                elif isinstance(self.model, VariationalAutoencoder):
                    x_recon, mu, logvar = self.model(x)
                    loss = self.model.loss_function(x_recon, x, mu, logvar)
                else:
                    x_recon = self.model(x)
                    loss = F.mse_loss(x_recon, x)


                loss.backward()
                optimizer.step()
                train_loss += loss.item()

            # 🔍 Validation
            val_loss = self.evaluate(val_loader)
            print(f"Epoch [{epoch+1}/{epochs}] - Train: {train_loss/len(train_loader):.6f} - Val: {val_loss:.6f}")

            # 🔁 Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(self.model.state_dict(), f"best_model_{self.model.__class__.__name__}.pth")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print("⏸️  Arrêt anticipé (early stopping)")
                    break

        # Charger le meilleur modèle
        best_path = f"best_model_{self.model.__class__.__name__}.pth"
        if os.path.exists(best_path):
            self.model.load_state_dict(torch.load(best_path, map_location=self.device))

    # ============================================================
    # 📏 ÉVALUATION
    # ============================================================
    def evaluate(self, dataloader):
        self.model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for (x,) in dataloader:
                x = x.to(self.device)
                out = self.model(x)
                if isinstance(out, tuple):
                    x_recon = out[0]
                else:
                    x_recon = out
                loss = F.mse_loss(x_recon, x)
                total_loss += loss.item()
        return total_loss / len(dataloader)


    # ============================================================
    # 🔎 SCORES D’ANOMALIE
    # ============================================================
    def compute_anomaly_scores(self, dataloader):
        self.model.eval()
        scores = []

        with torch.no_grad():
            for (x,) in dataloader:
                x = x.to(self.device)

                # ✅ Extraction correcte selon le type de modèle
                out = self.model(x)
                if isinstance(out, tuple):
                    x_recon = out[0]  # on prend uniquement le decoded
                else:
                    x_recon = out

                element_wise_error = (x_recon - x) ** 2
                error_flat_per_sample = element_wise_error.view(x.size(0), -1)
                reconstruction_error = torch.mean(error_flat_per_sample, dim=1)
                scores.extend(reconstruction_error.cpu().numpy())

        return np.array(scores)



    # ============================================================
    # 🧭 RECHERCHE DU SEUIL OPTIMAL
    # ============================================================
    def find_optimal_threshold(self, val_loader, y_val):
        """
        Cherche le seuil optimal sur l’ensemble de validation pour maximiser le F1-score.
        """
        scores = self.compute_anomaly_scores(val_loader)
        best_thr, best_f1 = 0, 0
        thresholds = np.linspace(min(scores), max(scores), 100)

        for thr in thresholds:
            preds = (scores > thr).astype(int)
            f1 = f1_score(y_val, preds)
            if f1 > best_f1:
                best_f1 = f1
                best_thr = thr

        print(f"🔍 Seuil optimal trouvé: {best_thr:.6f} (F1={best_f1:.4f})")
        return best_thr, best_f1
