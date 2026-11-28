"""Chemins et constantes communes."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite")

RISK_LABELS = ["faible", "modéré", "élevé", "critique"]
MEASURE_LABELS = {
    0: "Surveillance et hygiène de base",
    1: "Masque en lieux clos, télétravail conseillé",
    2: "Limitation des rassemblements, jauges réduites",
    3: "Restrictions fortes (couvre-feu, fermetures)",
}
