# %% [markdown]
# # Agent LSTM - prevision des admissions hospitalieres COVID-19
#
# **Projet 17 : Modelisation & Reponse aux Epidemies Virales**
#
# Ce notebook entraine le modele de l'*Agent LSTM* :
# - **Entree** : 28 derniers jours d'une serie par pays (admissions hospitalieres hebdomadaires par million,
#   cas lisses par million, couverture vaccinale complete).
# - **Sortie** : variation (log-ratio) des admissions a **+14 jours**, d'ou une prevision en admissions / million
#   et un niveau de risque (faible / modere / eleve / critique).
# - **Donnees** : Our World in Data (OWID) + COVID-19 World Vaccination Progress (Kaggle).
#
# Decoupage **temporel** (pas aleatoire) pour eviter les fuites : train <= 2021, val = S1 2022, test >= juillet 2022.
# Le modele est compare a une **baseline de persistance** (" demain = aujourd'hui ").

# %%
import glob, json, os, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE)

IN_KAGGLE = os.path.exists("/kaggle/input")
INPUT_ROOT = "/kaggle/input" if IN_KAGGLE else os.environ.get("DATA_DIR", "../data")
OUT = "/kaggle/working" if IN_KAGGLE else os.environ.get("OUT_DIR", "../out/lstm")
os.makedirs(OUT, exist_ok=True)

OWID = glob.glob(f"{INPUT_ROOT}/**/owid-covid-data.csv", recursive=True)[0]
VACC = glob.glob(f"{INPUT_ROOT}/**/country_vaccinations.csv", recursive=True)[0]
print(OWID, VACC, sep="\n")

WINDOW, HORIZON = 28, 14
FEATURES = ["log_adm", "log_cases", "vax"]
MIN_ROWS = 300  # pays avec au moins 300 jours d'admissions

# %% [markdown]
# ## 1. Preparation des series par pays
# - `weekly_hosp_admissions_per_million` = courbe des admissions (variable cible).
# - Les trous courts (<= 7 j) sont interpoles ; la vaccination est propagee vers l'avant (0 avant la 1re valeur).
# - Les valeurs OWID de vaccination sont completees par le jeu de donnees *World Vaccination Progress*.

# %%
cols = ["iso_code", "location", "date", "weekly_hosp_admissions_per_million",
        "new_cases_smoothed_per_million", "people_fully_vaccinated_per_hundred"]
owid = pd.read_csv(OWID, usecols=cols, parse_dates=["date"], low_memory=False)
owid = owid[~owid.iso_code.str.startswith("OWID", na=False)]

vac = pd.read_csv(VACC, usecols=["country", "date", "people_fully_vaccinated_per_hundred"], parse_dates=["date"])
vac = vac.rename(columns={"country": "location", "people_fully_vaccinated_per_hundred": "vax_wvp"})
owid = owid.merge(vac, on=["location", "date"], how="left")
owid["vax_pct"] = owid["people_fully_vaccinated_per_hundred"].fillna(owid["vax_wvp"])

counts = owid.dropna(subset=["weekly_hosp_admissions_per_million"]).groupby("location").size()
COUNTRIES = sorted(counts[counts >= MIN_ROWS].index)
print(len(COUNTRIES), "pays :", COUNTRIES)


def build_country(df):
    df = df.sort_values("date").set_index("date")
    adm = df["weekly_hosp_admissions_per_million"].dropna()
    idx = pd.date_range(adm.index.min(), adm.index.max(), freq="D")
    out = pd.DataFrame(index=idx)
    out["adm_pm"] = df["weekly_hosp_admissions_per_million"].reindex(idx).interpolate(limit=7)
    out["cases_pm"] = df["new_cases_smoothed_per_million"].reindex(idx).interpolate(limit=7).fillna(0).clip(lower=0)
    out["vax_pct"] = df["vax_pct"].reindex(idx).ffill().fillna(0).clip(0, 100)
    out = out.dropna(subset=["adm_pm"])
    out["adm_pm"] = out["adm_pm"].clip(lower=0)
    out["log_adm"] = np.log1p(out["adm_pm"])
    out["log_cases"] = np.log1p(out["cases_pm"])
    out["vax"] = out["vax_pct"] / 100.0
    return out


series = {c: build_country(owid[owid.location == c]) for c in COUNTRIES}
all_adm = pd.concat([s["adm_pm"] for s in series.values()])
print(all_adm.describe())

# %% [markdown]
# ## 2. Fenetres glissantes (28 j -> +14 j)
# La cible est `log1p(adm[t+14]) - log1p(adm[t])` : le modele apprend la *variation*, ce qui evite qu'il
# se contente de recopier le niveau actuel.

# %%
def make_windows(s, with_target=True):
    X, y, dates = [], [], []
    f = s[FEATURES].values.astype("float32")
    la = s["log_adm"].values.astype("float32")
    idx = s.index
    full = pd.date_range(idx.min(), idx.max(), freq="D")
    assert len(full) == len(idx), "serie non continue"
    last = len(s) - (HORIZON if with_target else 0)
    for t in range(WINDOW - 1, last):
        X.append(f[t - WINDOW + 1: t + 1])
        y.append(la[t + HORIZON] - la[t] if with_target else 0.0)
        dates.append(idx[t])
    return np.array(X), np.array(y, dtype="float32"), np.array(dates)


def contiguous_blocks(s):
    """Decoupe une serie en blocs continus (apres suppression des trous > 7 j)."""
    gaps = s.index.to_series().diff().dt.days.fillna(1) > 1
    return [b for _, b in s.groupby(gaps.cumsum())]


Xs, ys, ds, cs = [], [], [], []
for c, s in series.items():
    for b in contiguous_blocks(s):
        if len(b) < WINDOW + HORIZON + 1:
            continue
        X, y, d = make_windows(b)
        Xs.append(X); ys.append(y); ds.append(d); cs += [c] * len(d)
X = np.concatenate(Xs); y = np.concatenate(ys); D = pd.to_datetime(np.concatenate(ds)); C = np.array(cs)
target_date = D + pd.Timedelta(days=HORIZON)
train_m = target_date <= "2021-12-31"
val_m = (target_date >= "2022-01-01") & (target_date <= "2022-06-30")
test_m = target_date >= "2022-07-01"
print("fenetres train/val/test :", train_m.sum(), val_m.sum(), test_m.sum())

# %% [markdown]
# ## 3. Modele LSTM

# %%
class AdmissionLSTM(nn.Module):
    def __init__(self, n_features=3, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


def to_t(a):
    return torch.tensor(a, dtype=torch.float32)


Xtr, ytr = to_t(X[train_m]), to_t(y[train_m])
Xva, yva = to_t(X[val_m]), to_t(y[val_m])
Xte, yte = to_t(X[test_m]), to_t(y[test_m])

model = AdmissionLSTM(len(FEATURES)).to(DEVICE)
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
loss_fn = nn.HuberLoss(delta=0.3)
EPOCHS = int(os.environ.get("EPOCHS", 40)); BS = 256
best, best_state, patience, bad = 1e9, None, 8, 0
history = []


def predict(m, Xt):
    m.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(Xt), 2048):
            outs.append(m(Xt[i:i + 2048].to(DEVICE)).cpu())
    return torch.cat(outs).numpy()


for ep in range(EPOCHS):
    model.train()
    perm = torch.randperm(len(Xtr))
    tot = 0
    for i in range(0, len(perm), BS):
        b = perm[i:i + BS]
        xb, yb = Xtr[b].to(DEVICE), ytr[b].to(DEVICE)
        opt.zero_grad(); loss = loss_fn(model(xb), yb); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        tot += loss.item() * len(b)
    val_mae = np.abs(predict(model, Xva) - yva.numpy()).mean()
    history.append({"epoch": ep + 1, "train_loss": tot / len(Xtr), "val_mae": float(val_mae)})
    print(f"epoch {ep+1:02d} train_loss={tot/len(Xtr):.4f} val_mae={val_mae:.4f}")
    if val_mae < best - 1e-4:
        best, bad = val_mae, 0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    else:
        bad += 1
        if bad >= patience:
            print("early stopping"); break
model.load_state_dict(best_state)

# %% [markdown]
# ## 4. Evaluation sur la periode test (>= juillet 2022) vs baseline de persistance

# %%
def metrics(pred, true):
    mae = float(np.abs(pred - true).mean()); rmse = float(np.sqrt(((pred - true) ** 2).mean()))
    ss = ((true - true.mean()) ** 2).sum()
    r2 = float(1 - ((true - pred) ** 2).sum() / ss) if ss > 0 else float("nan")
    return {"mae_log": mae, "rmse_log": rmse, "r2": r2}


def direction_acc(pred, true, thr=0.10):
    cls = lambda v: np.where(v > thr, 1, np.where(v < -thr, -1, 0))
    return float((cls(pred) == cls(true)).mean())


res = {}
for name, Xt, yt in [("val", Xva, yva), ("test", Xte, yte)]:
    p = predict(model, Xt); t = yt.numpy()
    res[name] = {"lstm": metrics(p, t), "persistence": metrics(np.zeros_like(t), t),
                 "direction_acc_lstm": direction_acc(p, t), "direction_acc_persistence": direction_acc(np.zeros_like(t), t),
                 "n": int(len(t))}
print(json.dumps(res, indent=2))

# %% [markdown]
# ## 5. Niveaux de risque
# Le risque combine le **niveau** prevu (quantiles P50/P80/P95 des admissions d'entrainement) et la **tendance**
# (+/-15 % sur 14 jours). Score final borne 0-3 : *faible, modere, eleve, critique*.

# %%
q50, q80, q95 = [float(np.quantile(all_adm, q)) for q in (0.5, 0.8, 0.95)]
RISK_CFG = {"q50": q50, "q80": q80, "q95": q95, "trend_up": 0.15, "trend_down": -0.15,
            "labels": ["faible", "modere", "eleve", "critique"]}


def risk_level(forecast_pm, growth):
    lvl = (forecast_pm >= RISK_CFG["q50"]).astype(int) + (forecast_pm >= RISK_CFG["q80"]).astype(int) + (forecast_pm >= RISK_CFG["q95"]).astype(int)
    adj = np.where(growth > RISK_CFG["trend_up"], 1, np.where(growth < RISK_CFG["trend_down"], -1, 0))
    return np.clip(lvl + adj, 0, 3)


# %% [markdown]
# ## 6. Previsions pour toutes les dates (consommees par l'Agent Decision)

# %%
delta_all = predict(model, to_t(X))
cur_pm = np.expm1(X[:, -1, 0])
fc_pm = np.expm1(X[:, -1, 0] + delta_all).clip(min=0)
growth = fc_pm / np.maximum(cur_pm, 1e-6) - 1
growth = np.where(cur_pm < 0.5, delta_all, growth)  # evite les ratios absurdes a tres bas niveau
pred_df = pd.DataFrame({"location": C, "date": D, "adm_pm": cur_pm, "cases_pm": np.expm1(X[:, -1, 1]),
                        "vax_pct": X[:, -1, 2] * 100, "delta_log": delta_all, "forecast_pm_14d": fc_pm,
                        "growth_14d": growth, "risk_level": risk_level(fc_pm, growth)})
pred_df["split"] = np.where(train_m, "train", np.where(val_m, "val", np.where(test_m, "test", "none")))
pred_df.to_csv(f"{OUT}/lstm_predictions.csv", index=False)
print(pred_df.groupby("risk_level").size())

# %%
torch.save({"state_dict": model.state_dict(), "n_features": len(FEATURES), "hidden": 64, "layers": 2,
            "window": WINDOW, "horizon": HORIZON, "features": FEATURES}, f"{OUT}/lstm_admissions.pt")
json.dump({"risk": RISK_CFG, "metrics": res, "history": history, "countries": COUNTRIES,
           "window": WINDOW, "horizon": HORIZON}, open(f"{OUT}/lstm_config.json", "w"), indent=2, ensure_ascii=False)
print(os.listdir(OUT))
