# Projet 17 — Modélisation & Réponse aux Épidémies Virales

Système **multi-agents** (LangGraph) qui croise les admissions hospitalières COVID-19 et les signaux faibles des réseaux
sociaux pour anticiper les vagues épidémiques et recommander des mesures barrières. Les 3 modèles sont entraînés sur **Kaggle (GPU)**,
l'interface est en **Streamlit**, le coordinateur utilise **Gemini**.

```
Séries pays ─► Agent LSTM ───────► LSTMReport ──┐
(admissions, cas, vaccins)                      ├─► Agent Décision ─► DecisionReport ─► Coordinateur (Gemini) ─┬─► Briefing décideurs
Tweets COVID ─► Agent Transformer ► SignalReport ┘   (arbre de décision)                 briefing + routage Q&R ├─► Message grand public (neutre)
                                                                                                              └─► Traçabilité des agents
```

Les agents LSTM et Transformer tournent **en parallèle** ; l'agent Décision attend les deux rapports (fan-in LangGraph).
Un second graphe (routeur → contexte de l'agent concerné → réponse) traite les questions de l'utilisateur.

## Modèles et résultats (mesurés, sans enjolivement)

| Agent | Modèle | Données | Résultat |
|---|---|---|---|
| LSTM | LSTM 2 couches, fenêtre 28 j → variation à +14 j | OWID (admissions hebdo / million) + World Vaccination Progress, 15 pays | Test (≥ juil. 2022) : MAE(log) **0,256** vs 0,284 pour la persistance, R² 0,12. Validation : 0,236 vs 0,355. **Gain réel mais modeste.** |
| Transformer | DistilBERT fine-tuné (GPU) | 500 k tweets anglais : `arunavakrchakraborty` (2020-21) + `tariqsays` (jan-fév 2020) | Labels faibles (test, n=242) : P 0,91 / R 0,78 / F1 0,84. Test manuel (n=50, avec pièges « 1ʳᵉ personne sans symptôme ») : exactitude 0,88, précision 0,77, rappel 1,0. Inspection : ≈ 8 tweets sur 20 signalés sont de vrais symptômes personnels. |
| Décision | Arbre de décision (profondeur 6) | 1 763 lignes pays×jour, 14 pays | Pays jamais vus : accuracy **0,53** (classe majoritaire : 0,60), F1 macro **0,37** (majoritaire : ≈ 0,19). **Faible.** |

## Limites à dire à l'oral
- **Labels de tweets faibles** : aucun jeu public « symptômes personnels » ; labels = lexique de symptômes + 1ʳᵉ personne (≈ 200 positifs). Le signal est un *indicateur de tendance*, pas un diagnostic.
- **Tweets avec des trous** : fenêtres jan-fév 2020, avr-juin 2020, août-oct 2020, avr-juin 2021 ; hors fenêtre, le signal est imputé par la médiane (indiqué dans l'interface). Les deux sources de tweets n'ont pas la même collecte (part de « symptômes » plus élevée en jan-fév 2020).
- **L'arbre reproduit la réponse historique des gouvernements** (indice de rigueur OWID découpé en 4 niveaux), pas un avis médical. Il s'appuie surtout sur la couverture vaccinale (qui sert aussi de repère de période) et la croissance prévue ; le signal Twitter a une importance ≈ 0.
- La prévision LSTM est évaluée sur peu de pays après juillet 2022 (la déclaration des admissions a fortement diminué).

## Structure
```
notebooks/            3 notebooks sources (.py avec cellules « # %% ») : 01 LSTM · 02 Transformer · 03 Arbre
kaggle/               .ipynb + kernel-metadata.json générés (tools/build_kaggle.py) et poussés sur Kaggle
epi_agents/           agents.py (LSTM, Transformer, Décision, Coordinateur) · graph.py (LangGraph) · models.py · llm.py · data.py
app/streamlit_app.py  interface (briefing, courbes, traçabilité, Q&R, architecture)
models/               sorties Kaggle : lstm/ · transformer/ (DistilBERT + signal + tweets anonymisés) · tree/
data/processed/       séries pays prêtes à l'emploi (tools/prepare_app_data.py)
```

## Lancer la démo
```bash
pip install -r requirements.txt
export GEMINI_API_KEY="..."          # facultatif : sans clé, textes générés par gabarits (mode hors-ligne)
streamlit run app/streamlit_app.py
```
La clé peut aussi être saisie dans la barre latérale ou placée dans `.streamlit/secrets.toml` (`GEMINI_API_KEY = "..."`, ignoré par git).
Modèle Gemini : `gemini-3.1-flash-lite` (variable `GEMINI_MODEL` pour en changer).

**Scénarios de démo** : France 15/05/2020 (décrue après le 1ᵉʳ pic) · Germany 05/10/2020 · Italy 10/05/2021 · date hors fenêtre de tweets (signal imputé) · onglet « Tweets collés à la main ».

## Reproduire l'entraînement sur Kaggle
```bash
export KAGGLE_API_TOKEN=...          # jeton API Kaggle
python tools/build_kaggle.py         # .py -> .ipynb + kernel-metadata.json
kaggle kernels push -p kaggle/epi-agent-lstm-admissions
kaggle kernels push -p kaggle/epi-agent-transformer-symptoms   # internet activé (téléchargement de DistilBERT)
kaggle kernels push -p kaggle/epi-agent-decision-tree          # consomme les sorties des 2 premiers
kaggle kernels output merouaabdi/<notebook> -p models/<dossier>
```
