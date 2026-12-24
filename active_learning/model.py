from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from act_dataset_manager import Standardizer


class MLPBinary(nn.Module):
    def __init__(self, input_dim: int = 3, hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, 64),
            nn.SiLU(),
            nn.Dropout(dropout),

            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class TrainConfig:
    device: str = "cuda"
    seed: int = 42

    epochs: int = 200
    batch_size: int = 2048
    lr: float = 1e-3
    weight_decay: float = 1e-4

    hidden_dim: int = 256
    dropout: float = 0.1

    use_class_weight: bool = True
    predict_batch_size: int = 16384


class MLPClassifier:
    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        self.scaler = Standardizer()
        self.model = MLPBinary(input_dim=3, hidden_dim=cfg.hidden_dim, dropout=cfg.dropout).to(self.device)

    def _build_loader(
        self,
        X: np.ndarray,
        y: np.ndarray,
        batch_size: int,
        shuffle: bool,
    ) -> DataLoader:
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.long)
        ds = TensorDataset(X_t, y_t)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)

    def _build_loss(self, y_train: np.ndarray) -> nn.Module:
        if not self.cfg.use_class_weight:
            return nn.CrossEntropyLoss()

        n_pos = int(y_train.sum())
        n_neg = int(len(y_train) - n_pos)

        if n_pos == 0 or n_neg == 0:
            return nn.CrossEntropyLoss()

        # Inverse class frequencies in the current training pool.
        w_neg = len(y_train) / (2.0 * n_neg)
        w_pos = len(y_train) / (2.0 * n_pos)
        weight = torch.tensor([w_neg, w_pos], dtype=torch.float32, device=self.device)
        return nn.CrossEntropyLoss(weight=weight)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        verbose: bool = True,
    ) -> Dict[str, list]:
        X_train_std = self.scaler.fit_transform(X_train)
        train_loader = self._build_loader(
            X_train_std,
            y_train,
            batch_size=self.cfg.batch_size,
            shuffle=True,
        )

        val_loader = None
        if X_val is not None and y_val is not None:
            X_val_std = self.scaler.transform(X_val)
            val_loader = self._build_loader(
                X_val_std,
                y_val,
                batch_size=self.cfg.batch_size,
                shuffle=False,
            )

        criterion = self._build_loss(y_train)
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
        )

        history = {
            "train_loss": [],
            "val_loss": [],
            "val_acc": [],
        }

        best_state = None
        best_val_acc = -1.0

        for epoch in range(1, self.cfg.epochs + 1):
            self.model.train()
            running_loss = 0.0
            n_seen = 0

            for xb, yb in train_loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)

                optimizer.zero_grad()
                logits = self.model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

                batch_size = xb.size(0)
                running_loss += loss.item() * batch_size
                n_seen += batch_size

            train_loss = running_loss / max(n_seen, 1)
            history["train_loss"].append(train_loss)

            val_loss = np.nan
            val_acc = np.nan
            if X_val is not None and y_val is not None:
                val_loss = self._eval_loss_on_loader(val_loader, criterion)
                metrics = self.evaluate(X_val, y_val)
                val_acc = metrics["accuracy"]

                history["val_loss"].append(val_loss)
                history["val_acc"].append(val_acc)

                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}

            else:
                history["val_loss"].append(np.nan)
                history["val_acc"].append(np.nan)

            if verbose and (epoch == 1 or epoch % 10 == 0 or epoch == self.cfg.epochs):
                msg = f"[Epoch {epoch:03d}] train_loss={train_loss:.6f}"
                if val_loader is not None:
                    msg += f"  val_loss={val_loss:.6f}  val_acc={val_acc:.4f}"
                print(msg)

        if best_state is not None:
            self.model.load_state_dict(best_state)

        return history

    @torch.no_grad()
    def _eval_loss_on_loader(self, loader, criterion) -> float:
        self.model.eval()

        total_num = 0.0
        total_den = 0.0
        weight = getattr(criterion, "weight", None)

        for xb, yb in loader:
            xb = xb.to(self.device)
            yb = yb.to(self.device)

            logits = self.model(xb)

            per_sample_loss = torch.nn.functional.cross_entropy(
                logits,
                yb,
                weight=weight,
                reduction="none",
            )

            total_num += per_sample_loss.sum().item()

            if weight is None:
                total_den += yb.numel()
            else:
                total_den += weight[yb].sum().item()

        if total_den == 0:
            return float("nan")
        return total_num / total_den

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray, batch_size: Optional[int] = None) -> np.ndarray:
        self.model.eval()
        X_std = self.scaler.transform(X)
        X_std = np.asarray(X_std, dtype=np.float32)

        if batch_size is None:
            batch_size = int(self.cfg.predict_batch_size)
        batch_size = max(int(batch_size), 1)

        out_chunks = []
        for start in range(0, len(X_std), batch_size):
            end = min(start + batch_size, len(X_std))
            xb = torch.tensor(X_std[start:end], dtype=torch.float32, device=self.device)
            logits = self.model(xb)
            probs = torch.softmax(logits, dim=1)
            out_chunks.append(probs.cpu().numpy())

        if len(out_chunks) == 0:
            return np.empty((0, 2), dtype=np.float32)
        return np.concatenate(out_chunks, axis=0)

    @torch.no_grad()
    def predict(self, X: np.ndarray, batch_size: Optional[int] = None) -> np.ndarray:
        probs = self.predict_proba(X, batch_size=batch_size)
        return probs.argmax(axis=1).astype(np.int64)

    @torch.no_grad()
    def evaluate(self, X: np.ndarray, y: np.ndarray, batch_size: Optional[int] = None) -> Dict[str, float]:
        y = np.asarray(y, dtype=np.int64)
        pred = self.predict(X, batch_size=batch_size)

        return {"accuracy": float((pred == y).mean())}

    def save(self, ckpt_path: str) -> None:
        state = {
            "model_state_dict": self.model.state_dict(),
            "scaler_mean": self.scaler.mean_,
            "scaler_std": self.scaler.std_,
            "train_cfg": vars(self.cfg),
        }
        torch.save(state, ckpt_path)

    def load(self, ckpt_path: str) -> None:
        state = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model_state_dict"])
        self.scaler.mean_ = np.asarray(state["scaler_mean"], dtype=np.float32)
        self.scaler.std_ = np.asarray(state["scaler_std"], dtype=np.float32)
