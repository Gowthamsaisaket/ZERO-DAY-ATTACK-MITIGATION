"""
module_d_ssl_learner.py
=======================
Module D: Self-Supervised Representation Learning

Two SSL objectives (no labeled data required):
  1. Masked Feature Prediction  — mask 30% of features, predict them (MSE loss)
  2. Contrastive Learning       — NT-Xent loss between augmented traffic views

Architecture: MLP Encoder → 32-dim traffic embeddings
Fallback: PCA-style linear projection when PyTorch is unavailable.

Paper Reference: Section III.D
"""

import logging
import numpy as np
from pathlib import Path

logger = logging.getLogger(__name__)

MASK_RATIO      = 0.30
EMBEDDING_DIM   = 32
EPOCHS_DEFAULT  = 50
BATCH_SIZE      = 64
LR              = 1e-3

# ---------------------------------------------------------------------------
# PyTorch-dependent classes — defined only when torch is importable
# ---------------------------------------------------------------------------
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True

    class _Encoder(nn.Module):
        def __init__(self, in_dim: int, emb_dim: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
                nn.Linear(128, 64),    nn.BatchNorm1d(64),  nn.ReLU(),
                nn.Linear(64,  emb_dim)
            )
        def forward(self, x): return self.net(x)

    class _MaskPredictor(nn.Module):
        def __init__(self, emb_dim: int, out_dim: int):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(emb_dim, 64), nn.ReLU(), nn.Linear(64, out_dim))
        def forward(self, e): return self.net(e)

    class _ContrastiveProj(nn.Module):
        def __init__(self, emb_dim: int, proj_dim: int = 16):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(emb_dim, 32), nn.ReLU(), nn.Linear(32, proj_dim))
        def forward(self, e): return nn.functional.normalize(self.net(e), dim=-1)

except ImportError:
    TORCH_AVAILABLE = False


# ---------------------------------------------------------------------------
class SelfSupervisedLearner:
    """
    Trains SSL encoder on normal traffic — no attack labels needed.
    Produces 32-dim embeddings used as input to LOF detector (Module F).
    """

    def __init__(self, input_dim: int, embedding_dim: int = EMBEDDING_DIM):
        self.input_dim     = input_dim
        self.embedding_dim = embedding_dim
        self.is_trained    = False
        self.training_losses: list = []

        if TORCH_AVAILABLE:
            self.device  = torch.device("cpu")
            self.encoder = _Encoder(input_dim, embedding_dim)
            self.mask_p  = _MaskPredictor(embedding_dim, input_dim)
            self.cont_p  = _ContrastiveProj(embedding_dim)
            self.optim   = optim.Adam(
                list(self.encoder.parameters()) +
                list(self.mask_p.parameters()) +
                list(self.cont_p.parameters()),
                lr=LR
            )
        else:
            logger.warning("[Module D] PyTorch not available — will use linear fallback.")

    # -----------------------------------------------------------------------
    def train(self, features: np.ndarray, epochs: int = EPOCHS_DEFAULT,
              batch_size: int = BATCH_SIZE) -> None:
        """Train SSL on normal-traffic portion of data (self-supervised)."""
        if not TORCH_AVAILABLE:
            logger.info("[Module D] Skipping SSL training (no PyTorch).")
            return

        logger.info(f"[Module D] SSL training: {len(features)} samples, {epochs} epochs...")
        X      = torch.FloatTensor(features)
        loader = DataLoader(TensorDataset(X), batch_size=batch_size, shuffle=True, drop_last=True)

        self.encoder.train(); self.mask_p.train(); self.cont_p.train()

        for epoch in range(epochs):
            ep_loss, n = 0.0, 0
            for (batch,) in loader:
                self.optim.zero_grad()

                # --- Objective 1: Masked Feature Prediction ---
                mask      = torch.rand(batch.shape) < MASK_RATIO
                x_masked  = batch.clone(); x_masked[mask] = 0.0
                emb       = self.encoder(x_masked)
                recon     = self.mask_p(emb)
                loss_mask = nn.MSELoss()(recon[mask], batch[mask]) if mask.sum() > 0 else torch.tensor(0.)

                # --- Objective 2: Contrastive Learning (NT-Xent) ---
                v1 = batch + torch.randn_like(batch) * 0.05
                v2 = batch + torch.randn_like(batch) * 0.05
                z1 = self.cont_p(self.encoder(v1))
                z2 = self.cont_p(self.encoder(v2))
                loss_cont = self._nt_xent(z1, z2)

                loss = 0.6 * loss_mask + 0.4 * loss_cont
                loss.backward(); self.optim.step()
                ep_loss += loss.item(); n += 1

            avg = ep_loss / max(n, 1)
            self.training_losses.append(avg)
            if (epoch + 1) % 10 == 0:
                logger.info(f"  Epoch {epoch+1}/{epochs}  loss={avg:.4f}")

        self.is_trained = True
        logger.info("[Module D] SSL training complete.")

    def _nt_xent(self, z1, z2, temperature: float = 0.5):
        bs  = z1.shape[0]
        z   = torch.cat([z1, z2], dim=0)
        sim = torch.mm(z, z.t()) / temperature
        lbl = torch.cat([torch.arange(bs) + bs, torch.arange(bs)])
        mask = torch.eye(2 * bs, dtype=torch.bool)
        sim  = sim.masked_fill(mask, -1e9)
        return nn.CrossEntropyLoss()(sim, lbl)

    # -----------------------------------------------------------------------
    def get_embeddings(self, features: np.ndarray) -> np.ndarray:
        """Return 32-dim embeddings for all entries."""
        if not TORCH_AVAILABLE or not self.is_trained:
            return self._fallback(features)

        self.encoder.eval()
        parts = []
        with torch.no_grad():
            for i in range(0, len(features), 256):
                b = torch.FloatTensor(features[i:i+256])
                parts.append(self.encoder(b).numpy())
        return np.vstack(parts)

    def _fallback(self, features: np.ndarray) -> np.ndarray:
        """Linear projection fallback when PyTorch unavailable."""
        np.random.seed(42)
        proj = np.random.randn(features.shape[1], self.embedding_dim) * 0.1
        return features @ proj

    def save(self, path: Path):
        if TORCH_AVAILABLE and self.is_trained:
            import torch
            torch.save({"encoder": self.encoder.state_dict()}, path)
            logger.info(f"[Module D] Model saved: {path}")

    def load(self, path: Path):
        if TORCH_AVAILABLE and path.exists():
            import torch
            ck = torch.load(path, map_location="cpu")
            self.encoder.load_state_dict(ck["encoder"])
            self.is_trained = True
            logger.info(f"[Module D] Model loaded: {path}")
