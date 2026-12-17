"""Unified HuggingFace Transformer wrapper for BERT, RoBERTa, DistilBERT, and ALBERT."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.models.base import EmotionModel, compute_class_weights


class _TextClassificationDataset(Dataset):
    def __init__(self, encodings: dict[str, torch.Tensor], labels: np.ndarray | None = None) -> None:
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return int(self.encodings["input_ids"].size(0))

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


class HFTransformerClassifier(EmotionModel):
    """Fine-tuning and offline CPU inference wrapper for pretrained Transformer encoders."""

    track = "pretrained"

    def __init__(
        self,
        model_id: str,
        display_name: str,
        pretrained_name: str,
        num_classes: int = 28,
        max_length: int = 128,
        lr: float = 2e-5,
        weight_decay: float = 0.01,
        warmup_ratio: float = 0.1,
        batch_size: int = 32,
        eval_batch_size: int = 64,
        epochs: int = 5,
        label_smoothing: float = 0.05,
        class_weight: str | None = "balanced_pow_0.25",
        device: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.display_name = display_name
        self.pretrained_name = pretrained_name
        self.num_classes = int(num_classes)
        self.max_length = int(max_length)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.warmup_ratio = float(warmup_ratio)
        self.batch_size = int(batch_size)
        self.eval_batch_size = int(eval_batch_size)
        self.epochs = int(epochs)
        self.label_smoothing = float(label_smoothing)
        self.class_weight = class_weight
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.tokenizer = None
        self.model = None
        self.history_: list[dict[str, float]] = []

    def fit(
        self,
        train_texts: list[str],
        y_train: np.ndarray,
        val_texts: list[str],
        y_val: np.ndarray,
        label_names: list[str] | None = None,
    ) -> "HFTransformerClassifier":
        """Fine-tune the Transformer with AdamW, linear warmup, mixed precision, and val Macro-F1 selection."""
        self.tokenizer = AutoTokenizer.from_pretrained(self.pretrained_name)
        id2label = {i: lbl for i, lbl in enumerate(label_names)} if label_names else None
        label2id = {lbl: i for i, lbl in enumerate(label_names)} if label_names else None

        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.pretrained_name,
            num_labels=self.num_classes,
            id2label=id2label,
            label2id=label2id,
        ).to(self.device)

        tr_enc = self.tokenizer(
            train_texts,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        va_enc = self.tokenizer(
            val_texts,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        train_loader = DataLoader(
            _TextClassificationDataset(tr_enc, y_train),
            batch_size=self.batch_size,
            shuffle=True,
        )
        val_loader = DataLoader(
            _TextClassificationDataset(va_enc),
            batch_size=self.eval_batch_size,
            shuffle=False,
        )

        cw = compute_class_weights(y_train, self.num_classes, self.class_weight)
        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(cw, dtype=torch.float32, device=self.device),
            label_smoothing=self.label_smoothing,
        )

        no_decay = ["bias", "LayerNorm.weight"]
        grouped_params = [
            {
                "params": [p for n, p in self.model.named_parameters() if not any(nd in n for nd in no_decay)],
                "weight_decay": self.weight_decay,
            },
            {
                "params": [p for n, p in self.model.named_parameters() if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]
        optimizer = torch.optim.AdamW(grouped_params, lr=self.lr)
        total_steps = len(train_loader) * self.epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(total_steps * self.warmup_ratio),
            num_training_steps=total_steps,
        )

        use_amp = self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        best_f1 = -1.0
        best_state = None
        self.history_ = []

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            total_loss = 0.0

            for batch in tqdm(train_loader, desc=f"{self.display_name} Epoch {epoch}/{self.epochs}", leave=False):
                labels = batch.pop("labels").to(self.device)
                inputs = {k: v.to(self.device) for k, v in batch.items()}

                optimizer.zero_grad()
                with torch.amp.autocast("cuda", enabled=use_amp):
                    outputs = self.model(**inputs)
                    loss = criterion(outputs.logits, labels)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                total_loss += float(loss.item())

            # Evaluate on validation split
            self.model.eval()
            val_preds = []
            with torch.no_grad():
                for batch in val_loader:
                    inputs = {k: v.to(self.device) for k, v in batch.items()}
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        logits = self.model(**inputs).logits
                    val_preds.append(torch.argmax(logits, dim=1).cpu().numpy())

            val_preds_arr = np.concatenate(val_preds)
            val_f1 = float(f1_score(y_val, val_preds_arr, average="macro", zero_division=0))
            avg_loss = total_loss / max(len(train_loader), 1)
            self.history_.append({"epoch": float(epoch), "train_loss": avg_loss, "val_macro_f1": val_f1})
            print(f"  Epoch {epoch}/{self.epochs} | train_loss={avg_loss:.4f} | val_macro_f1={val_f1:.4f}")

            if val_f1 > best_f1:
                best_f1 = val_f1
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()
        return self

    def predict_proba(self, texts: list[str], batch_size: int | None = None) -> np.ndarray:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("HFTransformerClassifier must be fitted or loaded first.")

        bs = batch_size or self.eval_batch_size
        self.model.eval()
        probs_list = []

        with torch.no_grad():
            for start in range(0, len(texts), bs):
                chunk = texts[start : start + bs]
                enc = self.tokenizer(
                    chunk,
                    truncation=True,
                    padding=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                inputs = {k: v.to(self.device) for k, v in enc.items()}
                logits = self.model(**inputs).logits
                probs_list.append(torch.softmax(logits, dim=1).cpu().numpy())

        return np.vstack(probs_list).astype(np.float32)

    def num_parameters(self) -> int:
        if self.model is None:
            return 0
        return int(sum(p.numel() for p in self.model.parameters()))

    def save(self, artifact_dir: str | Path) -> None:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Nothing to save.")
        d = Path(artifact_dir)
        ckpt_dir = d / "checkpoint"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(ckpt_dir)
        self.tokenizer.save_pretrained(ckpt_dir)

        cfg = self.get_config()
        cfg.update(
            {
                "pretrained_name": self.pretrained_name,
                "num_classes": self.num_classes,
                "max_length": self.max_length,
            }
        )
        with (d / "config.json").open("w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)

    @classmethod
    def load(
        cls,
        artifact_dir: str | Path,
        device: str | None = "cpu",
        quantize_int8: bool = False,
    ) -> "HFTransformerClassifier":
        d = Path(artifact_dir)
        with (d / "config.json").open("r", encoding="utf-8") as f:
            cfg = json.load(f)

        wrapper = cls(
            model_id=cfg["model_id"],
            display_name=cfg["display_name"],
            pretrained_name=cfg["pretrained_name"],
            num_classes=cfg["num_classes"],
            max_length=cfg["max_length"],
            device=device,
        )
        ckpt_dir = d / "checkpoint"
        wrapper.tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, local_files_only=True)
        wrapper.model = AutoModelForSequenceClassification.from_pretrained(
            ckpt_dir, local_files_only=True
        ).to(wrapper.device)
        wrapper.model.eval()

        if quantize_int8 and wrapper.device.type == "cpu":
            wrapper.model = torch.ao.quantization.quantize_dynamic(
                wrapper.model, {nn.Linear}, dtype=torch.qint8
            )
        return wrapper
