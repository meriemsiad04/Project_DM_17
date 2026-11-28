"""Les agents du graphe LangGraph.

  Agent LSTM ─────► LSTMReport ─┐
                                ├─► Agent Décision ─► DecisionReport ─► Coordinateur (Gemini)
  Agent Transformer ► SignalReport ┘                                       ├─► briefing décideurs
                                                                           ├─► message grand public (neutre)
                                                                           └─► traçabilité des agents
"""
import json
import time
from typing import Annotated, TypedDict
import operator

import numpy as np
import pandas as pd
import torch

from . import data as D
from .config import MEASURE_LABELS, RISK_LABELS
from .llm import ask
from .models import load_lstm, load_transformer, load_tree, score_tweets


class State(TypedDict, total=False):
    country: str
    as_of: str                 # AAAA-MM-JJ
    tweet_mode: str            # "historique" | "manuel"
    manual_tweets: list
    lstm_report: dict
    signal_report: dict
    decision_report: dict
    briefing: str
    public_message: str
    trace: Annotated[list, operator.add]


def _trace(agent, t0, inp, out, llm=None, note=None):
    return {"agent": agent, "start": time.strftime("%H:%M:%S"), "duration_ms": round((time.perf_counter() - t0) * 1000),
            "input": inp, "output": out, "llm": llm, "note": note}


# --------------------------------------------------------------------------------------------- Agent LSTM
def lstm_agent(state: State) -> dict:
    t0 = time.perf_counter()
    country, as_of = state["country"], pd.Timestamp(state["as_of"])
    model, cfg = load_lstm()
    W, H = cfg["window"], cfg["horizon"]
    s = D.load_series(); s = s[(s.location == country) & (s.date <= as_of)].sort_values("date")
    if len(s) < W or (as_of - s.date.iloc[-1]).days > 7:
        rep = {"status": "indisponible", "country": country, "as_of": state["as_of"],
               "reason": f"moins de {W} jours de données d'admissions avant cette date"}
        return {"lstm_report": rep, "trace": [_trace("Agent LSTM", t0, {"country": country, "as_of": state["as_of"]}, rep)]}
    last = s.iloc[-W:]
    x = np.stack([np.log1p(last.adm_pm), np.log1p(last.cases_pm), last.vax_pct / 100.0], 1).astype("float32")
    with torch.no_grad():
        delta = float(model(torch.tensor(x)[None])[0])
    cur = float(last.adm_pm.iloc[-1])
    fc = max(float(np.expm1(np.log1p(cur) + delta)), 0.0)
    growth = delta if cur < 0.5 else fc / max(cur, 1e-6) - 1
    rc = cfg["risk"]
    lvl = int(fc >= rc["q50"]) + int(fc >= rc["q80"]) + int(fc >= rc["q95"])
    lvl += 1 if growth > rc["trend_up"] else (-1 if growth < rc["trend_down"] else 0)
    lvl = int(np.clip(lvl, 0, 3))
    test = cfg["metrics"]["test"]["lstm"]
    hist = s.iloc[-120:][["date", "adm_pm"]].assign(date=lambda d: d.date.dt.strftime("%Y-%m-%d"))
    rep = {"status": "ok", "country": country, "as_of": state["as_of"], "series_last_date": last.date.iloc[-1].strftime("%Y-%m-%d"),
           "current_adm_pm": round(cur, 1), "forecast_pm_14d": round(fc, 1), "growth_14d": round(float(growth), 3),
           "risk_level": lvl, "risk_label": RISK_LABELS[lvl], "cases_pm": round(float(last.cases_pm.iloc[-1]), 1),
           "vax_pct": round(float(last.vax_pct.iloc[-1]), 1), "typical_error_pct": round(float(np.expm1(test["mae_log"])) * 100),
           "history": hist.to_dict("records")}
    summ = {k: rep[k] for k in ("current_adm_pm", "forecast_pm_14d", "growth_14d", "risk_label")}
    return {"lstm_report": rep, "trace": [_trace("Agent LSTM", t0, {"country": country, "as_of": state["as_of"], "window_days": W}, summ)]}


# --------------------------------------------------------------------------------------- Agent Transformer
def transformer_agent(state: State) -> dict:
    t0 = time.perf_counter()
    as_of = pd.Timestamp(state["as_of"])
    sig = D.load_signal()
    q33, q66 = sig.symptom_share_7d.quantile([0.33, 0.66])
    level = lambda v: "faible" if v < q33 else ("moyen" if v < q66 else "élevé")
    mode = state.get("tweet_mode", "historique")

    if mode == "manuel" and state.get("manual_tweets"):
        texts = [t for t in state["manual_tweets"] if t.strip()]
        probs = score_tweets(texts)
        share = float(np.mean(np.array(probs) > 0.5))
        order = np.argsort(probs)[::-1]
        rep = {"status": "ok", "mode": "manuel", "n_tweets": len(texts), "symptom_share": round(share, 4),
               "symptom_share_7d": round(min(share, float(sig.symptom_share_7d.max())), 5),
               "signal_level": level(min(share, float(sig.symptom_share_7d.max()))),
               "top_tweets": [{"text": texts[i][:240], "prob": round(float(probs[i]), 3)} for i in order[:5] if probs[i] >= 0.5], "imputed": False,
               "note": "Échantillon collé à la main : la part de tweets symptômes n'est pas comparable au signal historique (plafonnée)."}
    else:
        day = sig[(sig.date <= as_of) & (sig.date >= as_of - pd.Timedelta(days=3))].sort_values("date")
        if day.empty:
            med = float(sig.symptom_share_7d.median())
            rep = {"status": "indisponible", "mode": "historique", "n_tweets": 0, "symptom_share_7d": round(med, 5),
                   "signal_level": "moyen", "top_tweets": [], "imputed": True,
                   "note": "Aucun tweet collecté à cette date (le jeu de données a des trous) : médiane historique utilisée."}
        else:
            row = day.iloc[-1]
            tw = D.load_sample_tweets()
            win = tw[(tw.date <= row.date) & (tw.date > row.date - pd.Timedelta(days=7))]
            win = win.sample(min(len(win), 280), random_state=0)
            probs = score_tweets(win.text.tolist()) if len(win) else []
            order = np.argsort(probs)[::-1] if len(probs) else []
            rep = {"status": "ok", "mode": "historique", "signal_date": row.date.strftime("%Y-%m-%d"),
                   "n_tweets": int(row.n_tweets), "symptom_share": round(float(row.symptom_share), 5),
                   "symptom_share_7d": round(float(row.symptom_share_7d), 5), "signal_level": level(float(row.symptom_share_7d)),
                   "live_check": {"n": len(win), "share": round(float(np.mean(np.array(probs) > 0.5)), 4) if len(probs) else None},
                   "top_tweets": [{"text": win.text.iloc[i][:240], "prob": round(float(probs[i]), 3)} for i in order[:5] if probs[i] >= 0.5],
                   "imputed": False, "note": "Signal quotidien calculé par DistilBERT sur l'ensemble des tweets du jour (notebook 02)."}
    rep["thresholds"] = {"faible<": round(float(q33), 5), "élevé>=": round(float(q66), 5)}
    summ = {k: rep.get(k) for k in ("mode", "n_tweets", "symptom_share_7d", "signal_level", "imputed")}
    return {"signal_report": rep, "trace": [_trace("Agent Transformer", t0, {"as_of": state["as_of"], "mode": mode}, summ)]}


# ----------------------------------------------------------------------------------------- Agent Décision
def decision_agent(state: State) -> dict:
    t0 = time.perf_counter()
    lr, sr = state["lstm_report"], state["signal_report"]
    if lr.get("status") != "ok":
        rep = {"status": "indisponible", "reason": "rapport LSTM indisponible"}
        return {"decision_report": rep, "trace": [_trace("Agent Décision", t0, {"lstm": lr.get("status")}, rep)]}
    tree, feats, cfg = load_tree()
    vals = {"forecast_pm_14d": lr["forecast_pm_14d"], "adm_pm": lr["current_adm_pm"], "growth_14d": lr["growth_14d"],
            "risk_level": lr["risk_level"], "symptom_share_7d": sr["symptom_share_7d"], "vax_pct": lr["vax_pct"]}
    x = np.array([[vals[f] for f in feats]], dtype=float)
    level = int(tree.predict(x)[0])
    proba = {int(c): round(float(p), 3) for c, p in zip(tree.classes_, tree.predict_proba(x)[0])}
    # chemin de décision lisible
    t = tree.tree_; node_ids = tree.decision_path(x).indices; path = []
    for n in node_ids:
        if t.children_left[n] == t.children_right[n]:
            continue
        f, thr = feats[t.feature[n]], t.threshold[n]
        left = x[0, t.feature[n]] <= thr
        path.append(f"{f} = {x[0, t.feature[n]]:.3g} {'≤' if left else '>'} {thr:.3g}")
    imp = {f: round(float(i), 3) for f, i in zip(feats, tree.feature_importances_) if i > 0}
    rep = {"status": "ok", "level": level, "label": MEASURE_LABELS[level], "proba": proba, "features": vals, "path": path,
           "importances": imp, "signal_imputed": bool(sr.get("imputed")),
           "caveat": ("L'arbre reproduit la réponse historique des gouvernements ; la couverture vaccinale (qui sert aussi de repère de période) "
                      f"pèse {imp.get('vax_pct', 0):.0%} de la décision et le signal Twitter {imp.get('symptom_share_7d', 0):.0%}."),
           "metrics": {k: cfg["metrics"][k] for k in ("test_accuracy", "test_f1_macro", "baseline_majority_accuracy")}}
    return {"decision_report": rep, "trace": [_trace("Agent Décision", t0, {"features": vals}, {"level": level, "label": rep["label"], "path": path})]}


# ----------------------------------------------------------------------------------------- Coordinateur
SYS_BRIEF = ("Tu es le coordinateur d'un système multi-agents de veille épidémique (COVID-19). Tu rédiges en français un briefing "
             "pour des décideurs de santé publique, à partir UNIQUEMENT des rapports JSON fournis. N'invente aucun chiffre. "
             "Structure : **Situation**, **Prévision à 14 jours**, **Signaux faibles (réseaux sociaux)**, **Mesures recommandées**, "
             "**Limites et incertitudes**. 180 mots maximum. Précise que la recommandation reproduit les réponses historiques des "
             "pays et n'est pas un avis médical. Si le signal est imputé ou indisponible, dis-le.")
SYS_PUBLIC = ("Tu rédiges en français un message court (3 phrases maximum) pour le grand public, ton neutre, factuel et non alarmiste, "
              "à partir des rapports JSON. Pas de jargon, aucun chiffre inventé, rappelle les gestes barrières adaptés au niveau de mesures.")


def _fallback_brief(s):
    l, g, d = s["lstm_report"], s["signal_report"], s["decision_report"]
    if l.get("status") != "ok":
        return f"Données d'admissions insuffisantes pour {s['country']} à la date {s['as_of']} : aucune analyse possible."
    sens = "hausse" if l["growth_14d"] > 0.15 else ("baisse" if l["growth_14d"] < -0.15 else "stabilité")
    return (f"**Situation** — {s['country']}, {s['as_of']} : {l['current_adm_pm']} admissions hospitalières hebdomadaires par million.\n\n"
            f"**Prévision à 14 jours** — {l['forecast_pm_14d']} par million ({sens}, {l['growth_14d']:+.0%}) ; risque **{l['risk_label']}** "
            f"(erreur typique du modèle ≈ ±{l['typical_error_pct']} %).\n\n"
            f"**Signaux faibles** — part de tweets décrivant des symptômes personnels : niveau **{g['signal_level']}**"
            f"{' (valeur imputée, pas de tweets à cette date)' if g.get('imputed') else ''}.\n\n"
            f"**Mesures recommandées** — niveau {d['level']} : {d['label']}.\n\n"
            "**Limites** — recommandation issue de la réponse historique des pays, pas un avis médical. *(Mode hors-ligne : sans Gemini.)*")


def _fallback_public(s):
    d = s["decision_report"]
    lvl = d.get("level", 0) if d.get("status") == "ok" else 0
    txt = {0: "Continuez d'appliquer les gestes simples de protection (lavage des mains, aération).",
           1: "Le port du masque en lieux clos et le télétravail, lorsqu'il est possible, sont conseillés.",
           2: "Il est conseillé de limiter les grands rassemblements et de respecter les jauges en vigueur.",
           3: "Des restrictions fortes peuvent être nécessaires : suivez attentivement les consignes officielles."}[lvl]
    return f"{txt} Restez informé via les sources officielles de santé publique."


def make_coordinator(llm):
    def coordinator(state: State) -> dict:
        t0 = time.perf_counter()
        payload = json.dumps({k: state.get(k) for k in ("country", "as_of")} | {
            "lstm": {k: v for k, v in state["lstm_report"].items() if k != "history"},
            "signal": {k: v for k, v in state["signal_report"].items() if k not in ("top_tweets",)},
            "decision": state["decision_report"]}, ensure_ascii=False)
        brief, i1 = ask(llm, SYS_BRIEF, payload, _fallback_brief(state))
        public, i2 = ask(llm, SYS_PUBLIC, payload, _fallback_public(state))
        tr = _trace("Coordinateur (Gemini)", t0, {"reports": ["LSTMReport", "SignalReport", "DecisionReport"]},
                    {"briefing_chars": len(brief), "public_chars": len(public)}, llm=i1["llm"] and i2["llm"], note=i1["error"] or i2["error"])
        return {"briefing": brief, "public_message": public, "trace": [tr]}
    return coordinator
