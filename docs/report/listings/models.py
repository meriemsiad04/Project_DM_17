"""Chargement (mis en cache) des trois modeles entraines sur Kaggle : LSTM, DistilBERT, arbre de decision."""
import json
from functools import lru_cache

import joblib
import torch
import torch.nn as nn

from .config import MODELS


class AdmissionLSTM(nn.Module):
    """Meme architecture que notebooks/01_lstm_admissions.py."""

    def __init__(self, n_features=3, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


@lru_cache(maxsize=1)
def load_lstm():
    ck = torch.load(MODELS / "lstm" / "lstm_admissions.pt", map_location="cpu")
    model = AdmissionLSTM(ck["n_features"], ck["hidden"], ck["layers"])
    model.load_state_dict(ck["state_dict"]); model.eval()
    cfg = json.load(open(MODELS / "lstm" / "lstm_config.json", encoding="utf-8"))
    return model, cfg


@lru_cache(maxsize=1)
def load_transformer():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    path = str(MODELS / "transformer" / "distilbert_symptoms")
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path, torch_dtype=torch.float32).eval()
    cfg = json.load(open(MODELS / "transformer" / "transformer_config.json", encoding="utf-8"))
    return tok, model, cfg


@torch.no_grad()
def score_tweets(texts, bs=64, maxlen=64):
    """Probabilite " symptome personnel " pour chaque tweet."""
    tok, model, _ = load_transformer()
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(list(texts[i:i + bs]), padding=True, truncation=True, max_length=maxlen, return_tensors="pt")
        out.extend(torch.softmax(model(**enc).logits, -1)[:, 1].tolist())
    return out


@lru_cache(maxsize=1)
def load_tree():
    obj = joblib.load(MODELS / "tree" / "decision_tree.joblib")
    cfg = json.load(open(MODELS / "tree" / "decision_config.json", encoding="utf-8"))
    return obj["model"], obj["features"], cfg
