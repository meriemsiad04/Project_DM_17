"""Génère les figures du rapport à partir des sorties réelles des notebooks Kaggle (models/ et data/processed/)."""
import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FIG = os.path.join(ROOT, "docs", "report", "figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})
C = {"blue": "#3b5bdb", "orange": "#e8590c", "green": "#2e9e5b", "red": "#c0392b", "grey": "#868e96", "gold": "#e0b400"}

lc = json.load(open(f"{ROOT}/models/lstm/lstm_config.json")); tc = json.load(open(f"{ROOT}/models/transformer/transformer_config.json"))
dc = json.load(open(f"{ROOT}/models/tree/decision_config.json"))
ser = pd.read_csv(f"{ROOT}/data/processed/series.csv", parse_dates=["date"])
pred = pd.read_csv(f"{ROOT}/models/lstm/lstm_predictions.csv", parse_dates=["date"])
sig = pd.read_csv(f"{ROOT}/models/transformer/daily_symptom_signal.csv", parse_dates=["date"])
tw = pd.read_csv(f"{ROOT}/models/transformer/sample_tweets.csv", parse_dates=["date"])

# 1. exemples de courbes d'admissions
fig, ax = plt.subplots(figsize=(7.5, 3.6))
for c, col in zip(["France", "Germany", "Italy", "United States"], [C["blue"], C["orange"], C["green"], C["red"]]):
    s = ser[ser.location == c]; ax.plot(s.date, s.adm_pm, label=c, color=col, lw=1.4)
ax.set_ylabel("Weekly hospital admissions\nper million"); ax.legend(frameon=False, ncol=4, loc="upper right"); ax.set_title("Admission curves for four countries")
fig.savefig(f"{FIG}/admissions_examples.png"); plt.close(fig)

# 2. couverture des données
fig, ax = plt.subplots(figsize=(7.5, 4.6))
g = ser.groupby("location").date.agg(["min", "max"]).sort_values("min", ascending=False)
for i, (c, r) in enumerate(g.iterrows()):
    ax.barh(i, (r["max"] - r["min"]).days, left=r["min"], color=C["blue"], height=0.6)
ax.set_yticks(range(len(g))); ax.set_yticklabels(g.index)
wins = [(a, b) for a, b in zip(["2020-04-19", "2020-08-20", "2021-04-26"], ["2020-06-20", "2020-10-20", "2021-06-27"])]
for a, b in wins: ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=C["orange"], alpha=0.25)
ax.set_title("Admissions coverage per country (blue) and tweet windows (orange)")
fig.savefig(f"{FIG}/data_coverage.png"); plt.close(fig)

# 3. entrainement LSTM
h = pd.DataFrame(lc["history"])
fig, ax = plt.subplots(1, 2, figsize=(7.5, 3))
ax[0].plot(h.epoch, h.train_loss, color=C["blue"]); ax[0].set_title("Training loss (Huber)"); ax[0].set_xlabel("epoch")
ax[1].plot(h.epoch, h.val_mae, color=C["orange"]); ax[1].axvline(int(h.val_mae.idxmin()) + 1, ls=":", color=C["grey"])
ax[1].set_title("Validation MAE (log scale)"); ax[1].set_xlabel("epoch")
fig.savefig(f"{FIG}/lstm_training.png"); plt.close(fig)

# 4. LSTM vs persistence
m = lc["metrics"]; fig, ax = plt.subplots(figsize=(5.5, 3))
x = np.arange(2); w = 0.35
ax.bar(x - w / 2, [m["val"]["persistence"]["mae_log"], m["test"]["persistence"]["mae_log"]], w, label="Persistence baseline", color=C["grey"])
ax.bar(x + w / 2, [m["val"]["lstm"]["mae_log"], m["test"]["lstm"]["mae_log"]], w, label="LSTM", color=C["blue"])
ax.set_xticks(x); ax.set_xticklabels(["Validation (H1 2022)", "Test (from July 2022)"]); ax.set_ylabel("MAE of log-variation"); ax.legend(frameon=False)
fig.savefig(f"{FIG}/lstm_vs_baseline.png"); plt.close(fig)

# 5. prévision vs réalité (France, Germany)
fig, axs = plt.subplots(2, 1, figsize=(7.5, 5), sharex=False)
for ax, c in zip(axs, ["France", "Germany"]):
    p = pred[pred.location == c].sort_values("date")
    ax.plot(p.date, p.adm_pm, color=C["blue"], lw=1.3, label="Observed")
    ax.plot(p.date + pd.Timedelta(days=14), p.forecast_pm_14d, color=C["orange"], lw=1.1, ls="--", label="LSTM forecast (+14 d)")
    ax.axvline(pd.Timestamp("2022-01-01"), color=C["grey"], ls=":"); ax.axvline(pd.Timestamp("2022-07-01"), color=C["grey"], ls=":")
    ax.set_title(c); ax.set_ylabel("adm. / million")
axs[0].legend(frameon=False, loc="upper right"); fig.tight_layout(); fig.savefig(f"{FIG}/lstm_forecast.png"); plt.close(fig)

# 6. distribution des risques
fig, ax = plt.subplots(figsize=(5, 3)); r = pred.risk_level.value_counts().sort_index()
ax.bar(["low", "moderate", "high", "critical"], r.values, color=[C["green"], C["gold"], C["orange"], C["red"]]); ax.set_ylabel("country-days")
ax.set_title("Distribution of LSTM risk levels")
fig.savefig(f"{FIG}/risk_distribution.png"); plt.close(fig)

# 7. volume de tweets par mois
fig, ax = plt.subplots(figsize=(7, 3)); vol = [("Jan-Feb 2020\n(tariqsays)", 89507), ("Apr-Jun 2020", 143539), ("Aug-Oct 2020", 120242), ("Apr-Jun 2021", 147286)]
ax.bar([v[0] for v in vol], [v[1] for v in vol], color=[C["gold"], C["blue"], C["blue"], C["blue"]]); ax.set_ylabel("English tweets after cleaning")
fig.savefig(f"{FIG}/tweet_volume.png"); plt.close(fig)

# 8. signal quotidien
fig, ax = plt.subplots(figsize=(7.5, 3.2))
for wid, gdf in sig[sig.window_id.isin([2, 3, 4, 5])].groupby("window_id"):
    ax.plot(gdf.date, gdf.symptom_share_7d * 100, lw=1.6, color=C["blue"])
ax.set_ylabel("% of tweets flagged\n(7-day mean)"); ax.set_title("Daily symptom signal inside the four usable windows")
fig.savefig(f"{FIG}/symptom_signal.png"); plt.close(fig)

# 9. entrainement Transformer
t = pd.DataFrame(tc["history"]); fig, ax = plt.subplots(1, 2, figsize=(7.5, 3))
ax[0].plot(t.epoch, t.train_loss, marker="o", color=C["blue"]); ax[0].set_title("Training loss"); ax[0].set_xlabel("epoch"); ax[0].set_xticks([1, 2, 3])
ax[1].plot(t.epoch, t.val_f1, marker="o", color=C["orange"], label="F1"); ax[1].plot(t.epoch, t.val_precision, marker="s", color=C["green"], label="precision")
ax[1].plot(t.epoch, t.val_recall, marker="^", color=C["red"], label="recall"); ax[1].set_title("Validation (weak labels)"); ax[1].set_xticks([1, 2, 3]); ax[1].set_xlabel("epoch"); ax[1].legend(frameon=False)
fig.savefig(f"{FIG}/transformer_training.png"); plt.close(fig)

# 10. matrice de confusion de l'arbre
cm = np.array(dc["metrics"]["confusion_matrix"]); fig, ax = plt.subplots(figsize=(4.4, 3.8))
im = ax.imshow(cm, cmap="Blues")
for i in range(4):
    for j in range(4): ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xticks(range(4)); ax.set_yticks(range(4)); ax.set_xlabel("Predicted level"); ax.set_ylabel("Observed level"); ax.set_title("Decision tree, held-out countries")
fig.savefig(f"{FIG}/tree_confusion.png"); plt.close(fig)

# 11. importances
imp = pd.Series(dc["importances"]).sort_values(); fig, ax = plt.subplots(figsize=(5.5, 3))
ax.barh(imp.index, imp.values, color=C["blue"]); ax.set_xlabel("Gini importance"); ax.set_title("Decision tree feature importance")
fig.savefig(f"{FIG}/tree_importance.png"); plt.close(fig)

# 12. répartition de la cible de l'arbre
cls = np.array([26, 293, 937, 507]); fig, ax = plt.subplots(figsize=(5, 3))
ax.bar(["0\n<30", "1\n30-50", "2\n50-70", "3\n>=70"], cls, color=[C["green"], C["gold"], C["orange"], C["red"]]); ax.set_xlabel("Measure level (stringency index range)"); ax.set_ylabel("country-days")
fig.savefig(f"{FIG}/tree_target_distribution.png"); plt.close(fig)

# 13. sensibilité aux seuils de probabilité du Transformer
fig, ax = plt.subplots(figsize=(5.5, 3)); ths = np.linspace(0.3, 0.95, 14)
ax.plot(ths, [(tw.prob > t).mean() * 100 for t in ths], color=C["blue"]); ax.set_xlabel("decision threshold"); ax.set_ylabel("% of sampled tweets flagged"); ax.set_yscale("log")
fig.savefig(f"{FIG}/threshold_sensitivity.png"); plt.close(fig)
print(sorted(os.listdir(FIG)))
