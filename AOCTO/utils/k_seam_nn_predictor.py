from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import torch

from utils.network import MLPBinary as InclinedMLPBinary


@dataclass
class InclinedTrainConfig:
    hidden_dim: int
    device: str = "cuda"
    seed: int = 42
    dropout: float = 0.1


class InclinedSeamFeasibilityTorchPredictor:
    """Predict feasibility from sampled dx, dy and dtheta before side-specific transforms."""
    def __init__(
        self,
        ckpt_path: Union[str, Path],
        device: Optional[str] = None,
    ):
        ckpt_path = str(ckpt_path)
        map_location = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        state = torch.load(ckpt_path, map_location=map_location, weights_only=False)

        if "train_cfg" not in state:
            raise KeyError("Missing checkpoint field: train_cfg")
        if "model_state_dict" not in state:
            raise KeyError("Missing checkpoint field: model_state_dict")
        if "scaler_mean" not in state or "scaler_std" not in state:
            raise KeyError("Missing checkpoint field: scaler_mean or scaler_std")

        cfg_dict = dict(state["train_cfg"])
        if device is not None:
            cfg_dict["device"] = device

        self.cfg = InclinedTrainConfig(
            device=cfg_dict.get("device", "cuda"),
            seed=int(cfg_dict.get("seed", 42)),
            hidden_dim=int(cfg_dict["hidden_dim"]),
            dropout=float(cfg_dict.get("dropout", 0.1)),
        )

        self.device = torch.device(self.cfg.device if torch.cuda.is_available() else "cpu")

        self.model = InclinedMLPBinary(
            input_dim=3,
            hidden_dim=self.cfg.hidden_dim,
            dropout=self.cfg.dropout,
        ).to(self.device)

        self.model.load_state_dict(state["model_state_dict"])
        self.model.eval()

        mean = torch.as_tensor(state["scaler_mean"], dtype=torch.float32, device=self.device).view(1, 3)
        std = torch.as_tensor(state["scaler_std"], dtype=torch.float32, device=self.device).view(1, 3)
        std = torch.where(torch.abs(std) < 1e-12, torch.ones_like(std), std)

        self.mean = mean
        self.std = std

    @torch.no_grad()
    def _predict_proba(
        self,
        dx: torch.Tensor,
        dy: torch.Tensor,
        dtheta: torch.Tensor,
    ) -> torch.Tensor:
        X = torch.stack([dx, dy, dtheta], dim=1).to(device=self.device, dtype=torch.float32)
        X_std = (X - self.mean) / self.std

        logits = self.model(X_std)
        return torch.softmax(logits, dim=1)

    def predict_prob_feasible(
        self,
        dx: torch.Tensor,
        dy: torch.Tensor,
        dtheta: torch.Tensor,
    ) -> torch.Tensor:
        return self._predict_proba(dx, dy, dtheta)[:, 1]

    @torch.no_grad()
    def predict_mask(
        self,
        dx: torch.Tensor,
        dy: torch.Tensor,
        dtheta: torch.Tensor,
        *,
        return_prob: bool = False,
    ):
        """Class 1 is feasible. Ties select class 0."""
        probs = self._predict_proba(dx, dy, dtheta)
        mask = probs.argmax(dim=1) == 1
        if return_prob:
            return mask, probs[:, 1]
        return mask
