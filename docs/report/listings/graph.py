"""Assemblage LangGraph : graphe d'analyse (3 agents + coordinateur) et graphe de questions-reponses (routage)."""
import json
import time
from typing import Annotated, TypedDict
import operator

from langgraph.graph import END, START, StateGraph

from .agents import State, decision_agent, lstm_agent, make_coordinator, transformer_agent, _trace
from .llm import ask


def build_analysis_graph(llm=None):
    g = StateGraph(State)
    g.add_node("lstm_agent", lstm_agent)
    g.add_node("transformer_agent", transformer_agent)
    g.add_node("decision_agent", decision_agent)
    g.add_node("coordinator", make_coordinator(llm))
    g.add_edge(START, "lstm_agent")           # les deux agents specialistes s'executent en parallele
    g.add_edge(START, "transformer_agent")
    g.add_edge(["lstm_agent", "transformer_agent"], "decision_agent")  # attend les deux rapports
    g.add_edge("decision_agent", "coordinator")
    g.add_edge("coordinator", END)
    return g.compile()


def run_analysis(country, as_of, llm=None, tweet_mode="historique", manual_tweets=None):
    graph = build_analysis_graph(llm)
    return graph.invoke({"country": country, "as_of": str(as_of), "tweet_mode": tweet_mode,
                         "manual_tweets": manual_tweets or [], "trace": []})


# ------------------------------------------------------------------------------------ Questions-reponses
class QAState(TypedDict, total=False):
    question: str
    history: list
    analysis: dict           # etat final du graphe d'analyse
    topic: str
    context: str
    answer: str
    trace: Annotated[list, operator.add]


KEYWORDS = {
    "lstm": ["prevision", "prevision", "admission", "hopital", "hopital", "courbe", "lstm", "tendance", "croissance", "hausse", "baisse", "erreur"],
    "signal": ["tweet", "twitter", "reseaux", "reseaux", "symptome", "symptome", "signal", "transformer", "bert", "social"],
    "decision": ["mesure", "recommand", "masque", "arbre", "decision", "decision", "regle", "regle", "pourquoi ce niveau", "restriction", "couvre"],
}


def make_qa_graph(llm=None):
    def router(s: QAState):
        t0 = time.perf_counter()
        q = s["question"].lower()
        topic, info = None, {"llm": False, "error": None}
        if llm is not None:
            out, info = ask(llm, "Classe la question dans UNE categorie et reponds par le seul mot : lstm (previsions/admissions), "
                            "signal (tweets/symptomes/reseaux sociaux), decision (mesures/arbre/recommandation), general.", q, "")
            out = out.strip().lower().split()[0].strip(".,:;") if out.strip() else ""
            topic = out if out in ("lstm", "signal", "decision", "general") else None
        if topic is None:
            scores = {k: sum(w in q for w in ws) for k, ws in KEYWORDS.items()}
            best = max(scores, key=scores.get)
            topic = best if scores[best] > 0 else "general"
        return {"topic": topic, "trace": [_trace("Routeur Q&R", t0, {"question": s["question"]}, {"topic": topic}, llm=info["llm"], note=info["error"])]}

    def ctx(topic):
        def node(s: QAState):
            t0 = time.perf_counter(); a = s["analysis"]
            lr = {k: v for k, v in a["lstm_report"].items() if k != "history"}
            if topic == "lstm":
                c = {"agent": "LSTM (28 jours -> +14 jours)", "rapport": lr, "derniers_jours": a["lstm_report"].get("history", [])[-14:]}
            elif topic == "signal":
                c = {"agent": "Transformer DistilBERT (labels faibles)", "rapport": a["signal_report"],
                     "avertissement": "Labels faibles par lexique de symptomes + premiere personne ; donnees Twitter avec des trous."}
            elif topic == "decision":
                c = {"agent": "Arbre de decision", "rapport": a["decision_report"]}
            else:
                c = {"rapports": {"lstm": lr, "signal": a["signal_report"], "decision": a["decision_report"]}}
            ctx_s = json.dumps(c, ensure_ascii=False)
            return {"context": ctx_s, "trace": [_trace(f"Contexte {topic}", t0, {"topic": topic}, {"chars": len(ctx_s)})]}
        return node

    def answer(s: QAState):
        t0 = time.perf_counter()
        hist = "\n".join(f"{r}: {m}" for r, m in (s.get("history") or [])[-4:])
        sys = ("Tu es le coordinateur d'un systeme multi-agents de veille epidemique COVID-19. Reponds en francais, de facon concise (<= 120 mots), "
               "uniquement a partir du contexte JSON fourni ; si l'information manque, dis-le. Ne donne pas d'avis medical.")
        fb = f"(Mode hors-ligne, sans Gemini) Elements de reponse issus de l'agent concerne : {s['context'][:600]}..."
        out, info = ask(llm, sys, f"Historique :\n{hist}\n\nContexte :\n{s['context']}\n\nQuestion : {s['question']}", fb)
        return {"answer": out, "trace": [_trace("Coordinateur Q&R", t0, {"topic": s["topic"]}, {"chars": len(out)}, llm=info["llm"], note=info["error"])]}

    g = StateGraph(QAState)
    g.add_node("router", router)
    for t in ("lstm", "signal", "decision", "general"):
        g.add_node(f"ctx_{t}", ctx(t))
    g.add_node("answer", answer)
    g.add_edge(START, "router")
    g.add_conditional_edges("router", lambda s: f"ctx_{s['topic']}", {f"ctx_{t}": f"ctx_{t}" for t in ("lstm", "signal", "decision", "general")})
    for t in ("lstm", "signal", "decision", "general"):
        g.add_edge(f"ctx_{t}", "answer")
    g.add_edge("answer", END)
    return g.compile()


def ask_question(question, analysis, llm=None, history=None):
    return make_qa_graph(llm).invoke({"question": question, "analysis": analysis, "history": history or [], "trace": []})
