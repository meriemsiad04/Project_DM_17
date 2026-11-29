"""Chemins et constantes communes."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite")

RISK_LABELS = ["faible", "modere", "eleve", "critique"]
MEASURE_LABELS = {
    0: "Surveillance et hygiene de base",
    1: "Masque en lieux clos, teletravail conseille",
    2: "Limitation des rassemblements, jauges reduites",
    3: "Restrictions fortes (couvre-feu, fermetures)",
}
