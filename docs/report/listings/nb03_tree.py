# %% [markdown]
# # Agent Decision - arbre de decision pour la recommandation de mesures barrieres
#
# **Projet 17 : Modelisation & Reponse aux Epidemies Virales**
#
# L'*Agent Decision* recoit les rapports des deux agents specialistes :
# - `LSTMReport`  : admissions actuelles, prevision a +14 j, tendance, niveau de risque (notebook 01) ;
# - `SignalReport` : part de tweets " symptomes personnels " (notebook 02) ;
# - + la couverture vaccinale complete (World Vaccination Progress / OWID),
#
# et recommande un **niveau de mesures barrieres** (0 a 3). L'arbre est volontairement **peu profond et lisible** :
# on peut afficher le chemin de decision et l'expliquer au decideur.
#
# **Cible (historique)** : le niveau de rigueur observe des mesures gouvernementales - l'*indice de rigueur OWID*
# (Oxford *Stringency Index*, 0-100) decoupe en 4 niveaux. L'arbre apprend donc " quelle reponse les pays ont mise en
# place face a une situation epidemique de ce type " ; ce n'est **pas** une recommandation medicale.
#
# | Niveau | Indice de rigueur | Mesures |
# |---|---|---|
# | 0 | < 30 | Surveillance, hygiene de base |
# | 1 | 30-50 | Masque en lieux clos, teletravail conseille |
# | 2 | 50-70 | Limitation des rassemblements, jauges |
# | 3 | >= 70 | Restrictions fortes (couvre-feu, fermetures) |

# %%
import glob, json, os
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

IN_KAGGLE = os.path.exists("/kaggle/input")
INPUT_ROOT = "/kaggle/input" if IN_KAGGLE else os.environ.get("DATA_DIR", "../data")
OUT = "/kaggle/working" if IN_KAGGLE else os.environ.get("OUT_DIR", "../out/tree")
os.makedirs(OUT, exist_ok=True)
SEED = 42

OWID = glob.glob(f"{INPUT_ROOT}/**/owid-covid-data.csv", recursive=True)[0]
LSTM_PRED = glob.glob(f"{INPUT_ROOT}/**/lstm_predictions.csv", recursive=True)[0]
SIGNAL = glob.glob(f"{INPUT_ROOT}/**/daily_symptom_signal.csv", recursive=True)[0]
print(OWID, LSTM_PRED, SIGNAL, sep="\n")

# %% [markdown]
# ## 1. Jointure : previsions LSTM x signal Twitter x vaccination x rigueur

# %%
pred = pd.read_csv(LSTM_PRED, parse_dates=["date"])
sig = pd.read_csv(SIGNAL, parse_dates=["date"])[["date", "symptom_share_7d", "n_tweets"]]
ow = pd.read_csv(OWID, usecols=["location", "date", "stringency_index"], parse_dates=["date"])

df = pred.merge(ow, on=["location", "date"], how="left").merge(sig, on="date", how="inner")
df = df.dropna(subset=["stringency_index", "symptom_share_7d"])
df["measure_level"] = pd.cut(df.stringency_index, [-1, 30, 50, 70, 101], labels=[0, 1, 2, 3]).astype(int)

FEATURES = ["forecast_pm_14d", "adm_pm", "growth_14d", "risk_level", "symptom_share_7d", "vax_pct"]
print(len(df), "lignes,", df.location.nunique(), "pays,", df.date.min().date(), "->", df.date.max().date())
print(df.measure_level.value_counts().sort_index().to_dict())

# %% [markdown]
# ## 2. Entrainement et validation
# Decoupage **par pays** (`GroupShuffleSplit`) pour tester la generalisation a des pays jamais vus,
# + validation croisee par pays. Baselines : classe majoritaire, et " regle simple " sur le niveau de risque LSTM seul.

# %%
gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=SEED)
tr, te = next(gss.split(df, groups=df.location))
Xtr, ytr, Xte, yte = df.iloc[tr][FEATURES], df.iloc[tr].measure_level, df.iloc[te][FEATURES], df.iloc[te].measure_level
print("pays test :", sorted(df.iloc[te].location.unique()))

best = None
for depth in [2, 3, 4, 5, 6]:
    clf = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=30, class_weight="balanced", random_state=SEED)
    cv = cross_val_score(clf, df[FEATURES], df.measure_level, groups=df.location, cv=GroupKFold(5), scoring="f1_macro")
    print(f"depth={depth} cv f1_macro={cv.mean():.3f} +/- {cv.std():.3f}")
    if best is None or cv.mean() > best[1] + 0.01:  # preferer l'arbre le plus simple a performance egale
        best = (depth, cv.mean())
DEPTH = best[0]
clf = DecisionTreeClassifier(max_depth=DEPTH, min_samples_leaf=30, class_weight="balanced", random_state=SEED).fit(Xtr, ytr)
yhat = clf.predict(Xte)

maj = int(ytr.mode()[0])
res = {"depth": DEPTH, "cv_f1_macro": float(best[1]),
       "test_accuracy": float(accuracy_score(yte, yhat)), "test_f1_macro": float(f1_score(yte, yhat, average="macro")),
       "baseline_majority_accuracy": float(accuracy_score(yte, np.full(len(yte), maj))),
       "baseline_risk_only_accuracy": float(accuracy_score(yte, Xte.risk_level.values)),
       "confusion_matrix": confusion_matrix(yte, yhat, labels=[0, 1, 2, 3]).tolist(),
       "n_train": int(len(tr)), "n_test": int(len(te))}
print(json.dumps(res, indent=2)); print(classification_report(yte, yhat, zero_division=0))

# %% [markdown]
# ## 3. Interpretabilite : regles et importance des variables

# %%
rules = export_text(clf, feature_names=FEATURES)
print(rules)
imp = dict(zip(FEATURES, [float(x) for x in clf.feature_importances_]))
print(imp)

# %% [markdown]
# ## 4. Reentrainement sur toutes les donnees et sauvegarde

# %%
final = DecisionTreeClassifier(max_depth=DEPTH, min_samples_leaf=30, class_weight="balanced", random_state=SEED).fit(df[FEATURES], df.measure_level)
joblib.dump({"model": final, "features": FEATURES}, f"{OUT}/decision_tree.joblib")
open(f"{OUT}/decision_tree_rules.txt", "w").write(export_text(final, feature_names=FEATURES))
LEVELS = {0: "Surveillance et hygiene de base", 1: "Masque en lieux clos, teletravail conseille",
          2: "Limitation des rassemblements, jauges reduites", 3: "Restrictions fortes (couvre-feu, fermetures)"}
json.dump({"features": FEATURES, "levels": LEVELS, "metrics": res, "importances": dict(zip(FEATURES, [float(x) for x in final.feature_importances_])),
           "rules": rules}, open(f"{OUT}/decision_config.json", "w"), indent=2, ensure_ascii=False)
print(os.listdir(OUT))
