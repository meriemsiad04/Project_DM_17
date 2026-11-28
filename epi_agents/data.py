"""Accès aux données de démonstration (séries OWID, signal Twitter quotidien, échantillon de tweets anonymisés)."""
from functools import lru_cache

import pandas as pd

from .config import DATA, MODELS


@lru_cache(maxsize=1)
def load_series() -> pd.DataFrame:
    return pd.read_csv(DATA / "series.csv", parse_dates=["date"])


@lru_cache(maxsize=1)
def load_signal() -> pd.DataFrame:
    return pd.read_csv(MODELS / "transformer" / "daily_symptom_signal.csv", parse_dates=["date"])


@lru_cache(maxsize=1)
def load_sample_tweets() -> pd.DataFrame:
    return pd.read_csv(MODELS / "transformer" / "sample_tweets.csv", parse_dates=["date"])


def countries():
    return sorted(load_series().location.unique())


def country_range(country):
    s = load_series(); s = s[s.location == country]
    return s.date.min().date(), s.date.max().date()


def signal_windows():
    """Fenêtres de dates où un signal Twitter existe (le jeu de tweets a des trous)."""
    sig = load_signal()
    return [(g.date.min().date(), g.date.max().date()) for _, g in sig.groupby("window_id")]
