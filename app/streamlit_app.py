"""Interface Streamlit — Projet 17 : Modélisation & Réponse aux Épidémies Virales (système multi-agents LangGraph)."""
import datetime as dt
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from epi_agents import ask_question, run_analysis
from epi_agents import data as D
from epi_agents.config import GEMINI_MODEL, MEASURE_LABELS, MODELS
from epi_agents.llm import get_llm
from epi_agents.models import load_lstm, load_transformer, load_tree

st.set_page_config(page_title="Veille épidémique multi-agents", page_icon="🦠", layout="wide")

LEVEL_COLORS = {0: "#2e9e5b", 1: "#e0b400", 2: "#e67e22", 3: "#c0392b"}
RISK_COLORS = {"faible": "#2e9e5b", "modéré": "#e0b400", "élevé": "#e67e22", "critique": "#c0392b"}


# ----------------------------------------------------------------------------------------------- utilitaires
def _secret_key():
    try:
        return st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        return ""


@st.cache_resource(show_spinner=False)
def get_llm_cached(key: str):
    return get_llm(key) if key else None


def badge(text, color):
    return f"<span style='background:{color};color:white;padding:2px 10px;border-radius:12px;font-weight:600'>{text}</span>"


def check_models():
    try:
        load_lstm(); load_tree(); D.load_series(); D.load_signal()
        return None
    except Exception as e:
        return f"{type(e).__name__}: {e}"


# ----------------------------------------------------------------------------------------------- barre latérale
st.sidebar.title("⚙️ Paramètres")
key = st.sidebar.text_input("Clé API Gemini", type="password", value=os.environ.get("GEMINI_API_KEY", "") or _secret_key(),
                            help="Sans clé, l'application fonctionne en mode hors-ligne (textes générés par gabarits).")
llm = get_llm_cached(key)
st.sidebar.caption(f"Coordinateur : **{GEMINI_MODEL}**" if llm else "Coordinateur : **mode hors-ligne** (pas de clé)")

err = check_models()
if err:
    st.error(f"Modèles ou données introuvables : {err}\n\nLancez d'abord les 3 notebooks Kaggle et copiez leurs sorties dans `models/` (voir README).")
    st.stop()

country = st.sidebar.selectbox("Pays", D.countries(), index=D.countries().index("France") if "France" in D.countries() else 0)
lo, hi = D.country_range(country)
default = min(max(dt.date(2020, 5, 15), lo), hi)
as_of = st.sidebar.date_input("Date d'analyse", value=default, min_value=lo, max_value=hi)
wins = D.signal_windows()
st.sidebar.caption("Tweets collectés sur : " + " · ".join(f"{a:%d/%m/%y}→{b:%d/%m/%y}" for a, b in wins))
mode = st.sidebar.radio("Source des tweets", ["Historique (jeux Kaggle)", "Tweets collés à la main"])
manual = []
if mode.startswith("Tweets"):
    txt = st.sidebar.text_area("Un tweet par ligne", height=160, placeholder="I woke up with a fever and a bad cough...\nWHO announces new measures...")
    manual = [l for l in txt.split("\n") if l.strip()]
run = st.sidebar.button("▶ Lancer l'analyse multi-agents", type="primary", use_container_width=True)

if run:
    with st.spinner("Les agents travaillent (LSTM ‖ Transformer → Décision → Coordinateur)…"):
        st.session_state["analysis"] = run_analysis(country, as_of, llm, "manuel" if manual else "historique", manual)
        st.session_state["chat"] = []
        st.session_state["qa_trace"] = []

# ----------------------------------------------------------------------------------------------- en-tête
st.title("🦠 Veille épidémique — système multi-agents")
st.caption("Projet 17 · Modélisation & Réponse aux Épidémies Virales — LSTM · Transformer · Arbre de décision · LangGraph · Gemini")

tabs = st.tabs(["📋 Briefing", "📈 Agent LSTM", "💬 Agent Transformer", "🌳 Agent Décision", "🔍 Traçabilité", "❓ Questions-réponses", "🏗️ Architecture"])
A = st.session_state.get("analysis")

with tabs[6]:
    st.subheader("Architecture du système")
    st.graphviz_chart('''
digraph G { rankdir=LR; bgcolor="transparent"; node [shape=box, style="rounded,filled", fillcolor="#ececff", color="#8888cc", fontname="Helvetica"]; edge [fontname="Helvetica", fontsize=10];
 series [label="Séries du pays\\nadmissions · cas · vaccination"]; tweets [label="Tweets COVID-19\\n(texte + date)"];
 subgraph cluster_l { label="Agent LSTM"; style=filled; fillcolor="#fffbd0"; color="#cccc88"; lstm [label="LSTM (28 j → +14 j)\\nrisque des admissions"]; }
 subgraph cluster_t { label="Agent Transformer"; style=filled; fillcolor="#fffbd0"; color="#cccc88"; tr [label="DistilBERT\\nsymptômes personnels"]; }
 subgraph cluster_d { label="Agent Décision"; style=filled; fillcolor="#fffbd0"; color="#cccc88"; dt [label="Arbre de décision\\nmesures barrières 0-3"]; }
 coord [label="Coordinateur (Gemini)\\nbriefing + routage Q&R"];
 o1 [label="Traçabilité\\nactivité des agents"]; o2 [label="Briefing décideurs"]; o3 [label="Message grand public\\n(neutre)"];
 series -> lstm; tweets -> tr; lstm -> dt [label="LSTMReport\\n(risque)"]; tr -> dt [label="SignalReport\\n(signal)"]; dt -> coord [label="DecisionReport\\n(décision finale)"];
 lstm -> coord [style=dotted, label="détails admissions\\n(explication)"]; tr -> coord [style=dotted, label="détails tweets\\n(explication)"];
 coord -> o1; coord -> o2; coord -> o3; }''')
    st.markdown("**Orchestration** : graphe LangGraph — les agents LSTM et Transformer s'exécutent **en parallèle**, l'agent Décision attend "
                "les deux rapports, puis le coordinateur (Gemini) rédige le briefing, le message public et la trace. Un second graphe "
                "(routeur → contexte de l'agent concerné → réponse) traite les questions de l'utilisateur.")
    lc, tc, dc = load_lstm()[1], load_transformer()[2], load_tree()[2]
    st.subheader("Modèles entraînés sur Kaggle (GPU)")
    c1, c2, c3 = st.columns(3)
    t = lc["metrics"]["test"]
    c1.metric("LSTM — MAE (log) test", f"{t['lstm']['mae_log']:.3f}", f"{t['lstm']['mae_log'] - t['persistence']['mae_log']:+.3f} vs persistance", delta_color="inverse")
    c1.caption(f"R² test = {t['lstm']['r2']:.2f} · {len(lc['countries'])} pays · fenêtre {lc['window']} j → +{lc['horizon']} j")
    mt = tc["metrics"]
    c2.metric("DistilBERT — F1 (labels faibles)", f"{mt['weak_test']['f1']:.2f}")
    c2.caption(f"Test manuel ({mt['manual_test']['n']} tweets, paraphrases + pièges à la 1ʳᵉ personne) : exactitude {mt['manual_test']['accuracy']:.0%}, "
               f"précision {mt['manual_test']['precision']:.0%}, rappel {mt['manual_test']['recall']:.0%}")
    dm = dc["metrics"]
    c3.metric("Arbre — accuracy (pays non vus)", f"{dm['test_accuracy']:.2f}", f"{dm['test_accuracy'] - dm['baseline_majority_accuracy']:+.2f} vs classe majoritaire")
    c3.caption(f"F1 macro = {dm['test_f1_macro']:.2f} · profondeur {dm['depth']}")
    st.warning("**Limites** : labels de tweets faibles (lexique + première personne) ; tweets disponibles seulement sur quelques fenêtres "
               "de 2020-2021 ; la cible de l'arbre est la rigueur historique des gouvernements (pas un avis médical).")

if A is None:
    with tabs[0]:
        st.info("Choisissez un pays et une date dans la barre latérale, puis cliquez sur **Lancer l'analyse multi-agents**.")
    st.stop()

L, S, DEC = A["lstm_report"], A["signal_report"], A["decision_report"]

# ----------------------------------------------------------------------------------------------- Briefing
with tabs[0]:
    if L.get("status") != "ok":
        st.warning(f"Pas assez de données d'admissions pour {A['country']} à cette date. {L.get('reason', '')}")
    c = st.columns(5)
    if L.get("status") == "ok":
        c[0].metric("Admissions / million (hebdo)", L["current_adm_pm"])
        c[1].metric("Prévision à +14 j", L["forecast_pm_14d"], f"{L['growth_14d']:+.0%}", delta_color="inverse")
        c[2].markdown("**Risque (LSTM)**<br>" + badge(L["risk_label"], RISK_COLORS[L["risk_label"]]), unsafe_allow_html=True)
        c[3].markdown("**Signal Twitter**<br>" + badge(S["signal_level"] + (" (imputé)" if S.get("imputed") else ""), "#5b6ee1"), unsafe_allow_html=True)
        c[4].markdown("**Mesures recommandées**<br>" + badge(f"Niveau {DEC['level']}", LEVEL_COLORS[DEC["level"]]), unsafe_allow_html=True)
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Briefing pour les décideurs")
        st.markdown(A["briefing"])
    with right:
        st.subheader("Message grand public")
        st.info(A["public_message"])
        if L.get("status") == "ok":
            st.caption(f"Niveau {DEC['level']} — {DEC['label']}")
    if not any(t["llm"] for t in A["trace"] if t["agent"].startswith("Coordinateur")):
        note = next((t["note"] for t in A["trace"] if t["agent"].startswith("Coordinateur") and t["note"]), None)
        st.caption(f"ℹ️ Textes générés en mode hors-ligne ({note}).")

# ----------------------------------------------------------------------------------------------- LSTM
with tabs[1]:
    st.subheader("Agent LSTM — courbe des admissions hospitalières")
    if L.get("status") != "ok":
        st.warning(L.get("reason"))
    else:
        h = pd.DataFrame(L["history"]); h["date"] = pd.to_datetime(h["date"])
        d0 = h.date.iloc[-1]; d1 = d0 + pd.Timedelta(days=14)
        err = L["typical_error_pct"] / 100
        fig = go.Figure()
        fig.add_scatter(x=h.date, y=h.adm_pm, name="Admissions observées", line=dict(color="#3b5bdb", width=2))
        fig.add_scatter(x=[d0, d1], y=[L["current_adm_pm"], L["forecast_pm_14d"]], name="Prévision LSTM (+14 j)",
                        line=dict(color="#e8590c", dash="dash"), mode="lines+markers")
        fig.add_scatter(x=[d1, d1], y=[L["forecast_pm_14d"] / (1 + err), L["forecast_pm_14d"] * (1 + err)], name=f"Erreur typique ±{L['typical_error_pct']} %",
                        mode="lines", line=dict(color="#e8590c", width=6), opacity=0.3)
        fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Admissions hebdomadaires / million", legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig, use_container_width=True)
        cfg = load_lstm()[1]; m = cfg["metrics"]["test"]
        st.caption(f"Modèle évalué sur juillet 2022 et après (jamais vu à l'entraînement) : MAE(log) {m['lstm']['mae_log']:.3f} contre "
                   f"{m['persistence']['mae_log']:.3f} pour une simple persistance, R² {m['lstm']['r2']:.2f}. "
                   f"Seuils de risque : P50={cfg['risk']['q50']:.0f}, P80={cfg['risk']['q80']:.0f}, P95={cfg['risk']['q95']:.0f} admissions/million.")

# ----------------------------------------------------------------------------------------------- Transformer
with tabs[2]:
    st.subheader("Agent Transformer — signaux faibles de symptômes (Twitter)")
    st.write(S.get("note", ""))
    sig = D.load_signal()
    fig = go.Figure()
    for wid, g in sig.groupby("window_id"):
        fig.add_scatter(x=g.date, y=g.symptom_share_7d * 100, mode="lines", name=f"{g.date.min():%b %Y}", line=dict(width=2))
    x0 = pd.Timestamp(A["as_of"])
    fig.add_shape(type="line", x0=x0, x1=x0, y0=0, y1=1, yref="paper", line=dict(color="black", dash="dot"))
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="% de tweets « symptôme personnel » (7 j)", showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    a, b, c_ = st.columns(3)
    a.metric("Tweets analysés (jour)", S.get("n_tweets", 0))
    b.metric("Signal 7 j", f"{S['symptom_share_7d'] * 100:.2f} %")
    c_.metric("Niveau", S["signal_level"] + (" (imputé)" if S.get("imputed") else ""))
    if S.get("live_check") and S["live_check"]["n"]:
        st.caption(f"Contrôle en direct : DistilBERT a re-scoré {S['live_check']['n']} tweets de la semaine → {S['live_check']['share']:.1%} classés « symptôme ».")
    if not S.get("top_tweets"):
        st.caption("Aucun tweet de l'échantillon n'est classé « symptôme personnel » par le modèle.")
    if S.get("top_tweets"):
        st.markdown("**Tweets classés « symptôme personnel »** (texte anonymisé)")
        st.dataframe(pd.DataFrame(S["top_tweets"]).rename(columns={"text": "Tweet", "prob": "Probabilité"}), use_container_width=True, hide_index=True)
    st.caption("⚠️ Entraîné sur des labels faibles (lexique de symptômes + première personne) : le signal mesure une tendance, pas des diagnostics.")

# ----------------------------------------------------------------------------------------------- Décision
with tabs[3]:
    st.subheader("Agent Décision — arbre de décision")
    if DEC.get("status") != "ok":
        st.warning(DEC.get("reason"))
    else:
        st.markdown(f"### Niveau {DEC['level']} — {DEC['label']}")
        pr = pd.DataFrame({"Niveau": [f"Niveau {k}" for k in DEC["proba"]], "Probabilité": list(DEC["proba"].values())})
        st.bar_chart(pr.set_index("Niveau"))
        st.markdown("**Chemin de décision**")
        for p in DEC["path"]:
            st.markdown(f"- `{p}`")
        st.warning(DEC["caveat"])
        c1, c2 = st.columns(2)
        c1.markdown("**Variables d'entrée**"); c1.json(DEC["features"])
        c2.markdown("**Importance des variables**"); c2.bar_chart(pd.Series(DEC["importances"]))
        with st.expander("Règles complètes de l'arbre"):
            st.code(load_tree()[2]["rules"])
        m = DEC["metrics"]
        st.caption(f"Évalué sur des pays jamais vus : accuracy {m['test_accuracy']:.2f} (classe majoritaire : {m['baseline_majority_accuracy']:.2f}), F1 macro {m['test_f1_macro']:.2f}. "
                   "Cible = niveau de rigueur réellement appliqué par les gouvernements (indice OWID/Oxford) : à interpréter comme une aide à la réflexion.")

# ----------------------------------------------------------------------------------------------- Traçabilité
with tabs[4]:
    st.subheader("Traçabilité de l'activité des agents")
    tr = pd.DataFrame(A["trace"])
    st.dataframe(tr[["start", "agent", "duration_ms", "llm", "note"]].rename(columns={"start": "Heure", "agent": "Agent", "duration_ms": "Durée (ms)", "llm": "Gemini", "note": "Remarque"}),
                 use_container_width=True, hide_index=True)
    for t in A["trace"] + st.session_state.get("qa_trace", []):
        with st.expander(f"{t['start']} · {t['agent']} · {t['duration_ms']} ms"):
            st.markdown("**Entrée**"); st.json(t["input"]); st.markdown("**Sortie**"); st.json(t["output"])

# ----------------------------------------------------------------------------------------------- Q&R
with tabs[5]:
    st.subheader("Questions-réponses (routage vers l'agent concerné)")
    st.caption("Exemples : « Pourquoi ce niveau de mesures ? » · « Quelle est la fiabilité de la prévision ? » · « Que disent les tweets ? »")
    for role, msg in st.session_state.get("chat", []):
        with st.chat_message(role):
            st.markdown(msg)
    q = st.chat_input("Posez une question sur l'analyse…")
    if q:
        with st.chat_message("user"):
            st.markdown(q)
        with st.spinner("Routage et réponse…"):
            res = ask_question(q, A, llm, st.session_state.get("chat", []))
        with st.chat_message("assistant"):
            st.markdown(res["answer"]); st.caption(f"Routé vers : **{res['topic']}**")
        st.session_state["chat"] = st.session_state.get("chat", []) + [("user", q), ("assistant", res["answer"])]
        st.session_state["qa_trace"] = st.session_state.get("qa_trace", []) + res["trace"]
