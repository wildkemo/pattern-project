"""Custom Bidirectional LSTM with Learned Attention Pooling (PyTorch, from scratch)."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

from src.models.base import EmotionModel, compute_class_weights

_WORD_RE = re.compile(r"<[A-Za-z]+>|[A-Za-z0-9]+(?:'[A-Za-z0-9]+)*|[!?]{2,}|[^\w\s]", re.UNICODE)


class WordVocab:
    """Word-level vocabulary built strictly on the training split."""

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"
    PAD_ID = 0
    UNK_ID = 1

    def __init__(self, min_freq: int = 2, max_vocab_size: int = 25000) -> None:
        self.min_freq = int(min_freq)
        self.max_vocab_size = int(max_vocab_size)
        self.token2id: dict[str, int] = {self.PAD_TOKEN: self.PAD_ID, self.UNK_TOKEN: self.UNK_ID}

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return _WORD_RE.findall(text.lower())

    def fit(self, texts: Iterable[str]) -> "WordVocab":
        counts: Counter[str] = Counter()
        for t in texts:
            counts.update(self.tokenize(t))
        kept = [tok for tok, c in counts.most_common() if c >= self.min_freq]
        kept = kept[: max(0, self.max_vocab_size - 2)]
        self.token2id = {self.PAD_TOKEN: self.PAD_ID, self.UNK_TOKEN: self.UNK_ID}
        for idx, tok in enumerate(kept, start=2):
            self.token2id[tok] = idx
        return self

    def encode(self, text: str, max_length: int) -> tuple[list[int], int]:
        tokens = self.tokenize(text)[:max_length]
        ids = [self.token2id.get(tok, self.UNK_ID) for tok in tokens]
        length = max(len(ids), 1)
        if len(ids) == 0:
            ids = [self.UNK_ID]
        if len(ids) < max_length:
            ids.extend([self.PAD_ID] * (max_length - len(ids)))
        return ids, length

    def encode_batch(self, texts: list[str], max_length: int) -> tuple[np.ndarray, np.ndarray]:
        all_ids = np.zeros((len(texts), max_length), dtype=np.int64)
        all_lens = np.zeros(len(texts), dtype=np.int64)
        for i, t in enumerate(texts):
            ids, ln = self.encode(t, max_length)
            all_ids[i] = ids
            all_lens[i] = ln
        return all_ids, all_lens

    def __len__(self) -> int:
        return len(self.token2id)

    def save(self, path: str | Path) -> None:
        with Path(path).open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "min_freq": self.min_freq,
                    "max_vocab_size": self.max_vocab_size,
                    "token2id": self.token2id,
                },
                f,
            )

    @classmethod
    def load(cls, path: str | Path) -> "WordVocab":
        with Path(path).open("r", encoding="utf-8") as f:
            data = json.load(f)
        v = cls(min_freq=data["min_freq"], max_vocab_size=data["max_vocab_size"])
        v.token2id = {k: int(val) for k, val in data["token2id"].items()}
        return v


class BiLSTMAttentionNet(nn.Module):
    """2-layer Bidirectional LSTM with masked additive attention (+ optional max) pooling."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int = 28,
        embedding_dim: int = 200,
        hidden_dim: int = 160,
        num_layers: int = 2,
        dropout: float = 0.35,
        pooling: str = "attn_max",
    ) -> None:
        super().__init__()
        self.pooling = pooling
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=WordVocab.PAD_ID)
        self.emb_dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.attn_vec = nn.Linear(hidden_dim, 1, bias=False)
        head_in = hidden_dim * 4 if pooling == "attn_max" else hidden_dim * 2
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_in, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        emb = self.emb_dropout(self.embedding(input_ids))
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.lstm(packed)
        seq_out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=input_ids.size(1)
        )  # (B, T, 2H)

        # Masked additive attention over non-pad tokens
        mask = input_ids != WordVocab.PAD_ID  # (B, T)
        attn_scores = self.attn_vec(torch.tanh(self.attn_proj(seq_out))).squeeze(-1)  # (B, T)
        attn_scores = attn_scores.masked_fill(~mask, -1e9)
        attn_weights = torch.softmax(attn_scores, dim=1).unsqueeze(-1)  # (B, T, 1)
        attn_context = torch.sum(seq_out * attn_weights, dim=1)  # (B, 2H)

        if self.pooling == "attn_max":
            masked_seq = seq_out.masked_fill(~mask.unsqueeze(-1), -1e9)
            max_context = masked_seq.max(dim=1).values  # (B, 2H)
            feat = torch.cat([attn_context, max_context], dim=1)
        else:
            feat = attn_context
        return self.classifier(feat)


class CustomBiLSTMClassifier(EmotionModel):
    """End-to-end wrapper for training, saving, loading, and running the custom Bi-LSTM."""

    model_id = "bilstm"
    display_name = "Bidirectional LSTM + Attention (Custom)"
    track = "custom"

    def __init__(
        self,
        num_classes: int = 28,
        min_freq: int = 2,
        max_vocab_size: int = 25000,
        max_length: int = 96,
        embedding_dim: int = 200,
        hidden_dim: int = 160,
        num_layers: int = 2,
        dropout: float = 0.35,
        batch_size: int = 64,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        epochs: int = 22,
        patience: int = 5,
        label_smoothing: float = 0.05,
        class_weight: str | None = "balanced_pow_0.25",
        pooling: str = "attn_max",
        device: str | None = None,
    ) -> None:
        self.num_classes = int(num_classes)
        self.min_freq = int(min_freq)
        self.max_vocab_size = int(max_vocab_size)
        self.max_length = int(max_length)
        self.embedding_dim = int(embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.epochs = int(epochs)
        self.patience = int(patience)
        self.label_smoothing = float(label_smoothing)
        self.class_weight = class_weight
        self.pooling = pooling
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.vocab: WordVocab | None = None
        self.net: BiLSTMAttentionNet | None = None
        self.history_: list[dict[str, float]] = []

    def fit(
        self,
        train_texts: list[str],
        y_train: np.ndarray,
        val_texts: list[str],
        y_val: np.ndarray,
    ) -> "CustomBiLSTMClassifier":
        """Fit vocabulary on train split and train Bi-LSTM with early stopping on val Macro-F1."""
        self.vocab = WordVocab(min_freq=self.min_freq, max_vocab_size=self.max_vocab_size).fit(train_texts)
        tr_ids, tr_lens = self.vocab.encode_batch(train_texts, self.max_length)
        va_ids, va_lens = self.vocab.encode_batch(val_texts, self.max_length)

        train_ds = TensorDataset(
            torch.tensor(tr_ids, dtype=torch.long),
            torch.tensor(tr_lens, dtype=torch.long),
            torch.tensor(y_train, dtype=torch.long),
        )
        val_ds = TensorDataset(
            torch.tensor(va_ids, dtype=torch.long),
            torch.tensor(va_lens, dtype=torch.long),
        )
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=self.batch_size * 2, shuffle=False)

        self.net = BiLSTMAttentionNet(
            vocab_size=len(self.vocab),
            num_classes=self.num_classes,
            embedding_dim=self.embedding_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            dropout=self.dropout,
            pooling=self.pooling,
        ).to(self.device)

        cw = compute_class_weights(y_train, self.num_classes, self.class_weight)
        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(cw, dtype=torch.float32, device=self.device),
            label_smoothing=self.label_smoothing,
        )
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)

        best_f1 = -1.0
        best_state = None
        no_improve = 0
        self.history_ = []

        for epoch in range(1, self.epochs + 1):
            self.net.train()
            total_loss = 0.0
            for b_ids, b_lens, b_y in train_loader:
                b_ids = b_ids.to(self.device)
                b_lens = b_lens.to(self.device)
                b_y = b_y.to(self.device)

                optimizer.zero_grad()
                logits = self.net(b_ids, b_lens)
                loss = criterion(logits, b_y)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=1.0)
                optimizer.step()
                total_loss += float(loss.item())

            # Validation
            self.net.eval()
            val_preds_list = []
            with torch.no_grad():
                for b_ids, b_lens in val_loader:
                    logits = self.net(b_ids.to(self.device), b_lens.to(self.device))
                    val_preds_list.append(torch.argmax(logits, dim=1).cpu().numpy())
            val_preds = np.concatenate(val_preds_list)
            val_f1 = float(f1_score(y_val, val_preds, average="macro", zero_division=0))
            scheduler.step(val_f1)

            avg_loss = total_loss / max(len(train_loader), 1)
            self.history_.append({"epoch": float(epoch), "train_loss": avg_loss, "val_macro_f1": val_f1})
            print(f"  Epoch {epoch:02d}/{self.epochs} | train_loss={avg_loss:.4f} | val_macro_f1={val_f1:.4f}")

            if val_f1 > best_f1 + 1e-4:
                best_f1 = val_f1
                best_state = {k: v.cpu().clone() for k, v in self.net.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    print(f"  Early stopping at epoch {epoch} (best val_macro_f1={best_f1:.4f})")
                    break

        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    def predict_proba(self, texts: list[str], batch_size: int = 128) -> np.ndarray:
        if self.net is None or self.vocab is None:
            raise RuntimeError("CustomBiLSTMClassifier must be fitted or loaded first.")
        if not texts:
            return np.zeros((0, self.num_classes), dtype=np.float32)
        ids, lens = self.vocab.encode_batch(texts, self.max_length)
        ds = TensorDataset(torch.tensor(ids, dtype=torch.long), torch.tensor(lens, dtype=torch.long))
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

        self.net.eval()
        probs_list = []
        with torch.no_grad():
            for b_ids, b_lens in loader:
                logits = self.net(b_ids.to(self.device), b_lens.to(self.device))
                probs_list.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.vstack(probs_list).astype(np.float32)

    def num_parameters(self) -> int:
        if self.net is None:
            return 0
        return int(sum(p.numel() for p in self.net.parameters()))

    def save(self, artifact_dir: str | Path) -> None:
        if self.net is None or self.vocab is None:
            raise RuntimeError("Nothing to save.")
        d = Path(artifact_dir)
        d.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), d / "model.pt")
        self.vocab.save(d / "vocab.json")
        cfg = self.get_config()
        cfg.update(
            {
                "num_classes": self.num_classes,
                "vocab_size": len(self.vocab),
                "min_freq": self.min_freq,
                "max_vocab_size": self.max_vocab_size,
                "max_length": self.max_length,
                "embedding_dim": self.embedding_dim,
                "hidden_dim": self.hidden_dim,
                "num_layers": self.num_layers,
                "dropout": self.dropout,
                "pooling": self.pooling,
            }
        )
        with (d / "config.json").open("w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)

    @classmethod
    def load(cls, artifact_dir: str | Path, device: str | None = "cpu") -> "CustomBiLSTMClassifier":
        d = Path(artifact_dir)
        with (d / "config.json").open("r", encoding="utf-8") as f:
            cfg = json.load(f)
        pooling = cfg.get("pooling", "attn")
        model = cls(
            num_classes=cfg["num_classes"],
            min_freq=cfg["min_freq"],
            max_vocab_size=cfg["max_vocab_size"],
            max_length=cfg["max_length"],
            embedding_dim=cfg["embedding_dim"],
            hidden_dim=cfg["hidden_dim"],
            num_layers=cfg["num_layers"],
            dropout=cfg["dropout"],
            pooling=pooling,
            device=device,
        )
        model.vocab = WordVocab.load(d / "vocab.json")
        model.net = BiLSTMAttentionNet(
            vocab_size=len(model.vocab),
            num_classes=model.num_classes,
            embedding_dim=model.embedding_dim,
            hidden_dim=model.hidden_dim,
            num_layers=model.num_layers,
            dropout=model.dropout,
            pooling=pooling,
        ).to(model.device)
        state = torch.load(d / "model.pt", map_location=model.device, weights_only=True)
        model.net.load_state_dict(state)
        model.net.eval()
        return model
