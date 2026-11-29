"""Enveloppe Gemini (via LangChain) avec repli hors-ligne si la cle est absente ou si l'appel echoue."""
import os

from .config import GEMINI_MODEL


def get_llm(api_key: str | None = None):
    key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        return None
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(model=GEMINI_MODEL, google_api_key=key, temperature=0.3, max_retries=1, timeout=30)


def msg_text(m) -> str:
    t = getattr(m, "text", None)
    if callable(t):
        t = t()
    if isinstance(t, str) and t:
        return t
    c = m.content
    if isinstance(c, str):
        return c
    return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)


def ask(llm, system: str, user: str, fallback: str):
    """Retourne (texte, info) ; info = {'llm': bool, 'error': str|None}."""
    if llm is None:
        return fallback, {"llm": False, "error": "pas de cle Gemini (mode hors-ligne)"}
    try:
        out = msg_text(llm.invoke([("system", system), ("human", user)])).strip()
        if not out:
            raise ValueError("reponse vide")
        return out, {"llm": True, "error": None}
    except Exception as e:  # reseau, quota, cle invalide...
        return fallback, {"llm": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}
