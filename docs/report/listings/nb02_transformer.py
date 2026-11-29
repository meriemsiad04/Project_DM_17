# %% [markdown]
# # Agent Transformer - extraction des signaux faibles de symptomes (Twitter)
#
# **Projet 17 : Modelisation & Reponse aux Epidemies Virales**
#
# Ce notebook fine-tune **DistilBERT** pour detecter les tweets ou une personne decrit **ses propres symptomes**
# COVID (fievre, toux, perte d'odorat...), puis agrege le resultat en un **signal quotidien** (part de tweets " symptome ").
#
# **Supervision faible (weak labels)** - aucun jeu public n'est annote " symptomes personnels " :
# - *positif* = lexique de symptomes **et** premiere personne du singulier (" I have a fever ", " my cough "...),
#   hors retweets et hors formulations de conseil/actualite (" if you ", " symptoms of ", " study "...) ;
# - *negatif difficile* = symptome mentionne mais non vecu (actualites, conseils, retweets) ;
# - *negatif simple* = tweets sans symptome.
#
# Les scores mesures sur ces labels faibles prouvent que le modele **reproduit** la regle ; pour mesurer la
# generalisation, on ajoute un **mini jeu de test ecrit a la main** avec des paraphrases (sans mots du lexique).
#
# **Donnees** : `arunavakrchakraborty/covid19-twitter-dataset` (Apr-Jun 2020, Aug-Oct 2020, Apr-Jun 2021)
# + `tariqsays/covid-19-tweets-dataset` (jan-fev 2020).

# %%
import glob, json, os, random, re, time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE)

IN_KAGGLE = os.path.exists("/kaggle/input")
INPUT_ROOT = "/kaggle/input" if IN_KAGGLE else os.environ.get("DATA_DIR", "../data")
OUT = "/kaggle/working" if IN_KAGGLE else os.environ.get("OUT_DIR", "../out/transformer")
os.makedirs(OUT, exist_ok=True)
QUICK = int(os.environ.get("QUICK", 0))  # mode test local

# %% [markdown]
# ## 1. Chargement et nettoyage

# %%
URL = re.compile(r"https?://\S+|www\.\S+")
MENTION = re.compile(r"@\w+")


def clean(t):
    t = URL.sub("", str(t)); t = MENTION.sub("@user", t)
    return re.sub(r"\s+", " ", t).strip()


frames = []
for f in glob.glob(f"{INPUT_ROOT}/**/*.csv", recursive=True):
    if "owid" in f.lower() or "vaccination" in f.lower() or "kaggle/working" in f:
        continue
    head = pd.read_csv(f, nrows=2)
    if {"created_at", "original_text", "lang"} <= set(head.columns):
        d = pd.read_csv(f, usecols=["created_at", "original_text", "lang"], low_memory=False)
        d.columns = ["date", "text", "lang"]; d["source"] = "arunava"
    elif {"Datetime", "Text", "Language"} <= set(head.columns):
        d = pd.read_csv(f, usecols=["Datetime", "Text", "Language"], low_memory=False)
        d.columns = ["date", "text", "lang"]; d["source"] = "tariqsays"
    else:
        continue
    d["date"] = pd.to_datetime(d["date"], errors="coerce", utc=True).dt.tz_localize(None).dt.normalize()  # parse par source
    frames.append(d); print(f, len(d), d.date.min(), d.date.max())
tw = pd.concat(frames, ignore_index=True)
tw = tw[tw.lang == "en"].copy()
tw = tw.dropna(subset=["date", "text"]).drop_duplicates(subset=["text"])
tw["text"] = tw["text"].map(clean)
tw = tw[tw.text.str.len() > 15].reset_index(drop=True)
if QUICK:
    tw = tw.sample(60000, random_state=SEED).reset_index(drop=True)
print(len(tw), "tweets anglais", tw.date.min(), tw.date.max())
print(tw.groupby(tw.date.dt.to_period("M")).size().to_string())

# %% [markdown]
# ## 2. Labels faibles

# %%
SYM = (r"(?:fever|feverish|coughs?|coughing|sore throat|loss of (?:smell|taste)|lost (?:my |the )?(?:sense of )?(?:smell|taste)|"
       r"can'?t (?:smell|taste|breathe)|shortness of breath|short of breath|difficulty breathing|trouble breathing|headaches?|"
       r"fatigue|fatigued|chills|body aches?|muscle (?:pain|aches?)|runny nose|stuffy nose|congestion|sneezing|nausea|"
       r"diarrh?ea|dizzy|symptoms?)")
FP = r"(?:i|i'm|im|i've|ive|i'd|i'll|my|me|myself)"
SYMPTOM = re.compile(rf"\b{SYM}\b", re.I)
# pronom 1re personne du singulier A PROXIMITE (<= 5 mots) d'un symptome : experience vecue
PROX = re.compile(rf"\b{FP}\b(?:\W+\w+){{0,5}}?\W+{SYM}\b|\b{SYM}\b(?:\W+\w+){{0,3}}?\W+\b{FP}\b", re.I)
ADVICE = re.compile(r"\b(if you|if u|you (?:may|might|can|should|will)|symptoms? (?:of|include|are|like)|people (?:with|who)|"
                    r"patients?|according to|study|studies|tracker|checklist|helpline)\b", re.I)
RETWEET = re.compile(r"^RT @", re.I)

has_sym = tw.text.map(lambda s: bool(SYMPTOM.search(s)))
is_pos = tw.text.map(lambda s: bool(PROX.search(s)) and not RETWEET.search(s) and not ADVICE.search(s))
tw["weak_label"] = is_pos.astype(int)
tw["hard_neg"] = has_sym & ~is_pos  # symptome mentionne mais non vecu (actualite, conseil, RT, question...)
print("positifs:", tw.weak_label.sum(), "| negatifs difficiles:", tw.hard_neg.sum(), "| total:", len(tw))
print(tw[tw.weak_label == 1].text.sample(5, random_state=1).tolist())

pos = tw[tw.weak_label == 1]
n_pos = len(pos)
FP_ANY = re.compile(rf"\b{FP}\b", re.I)
has_fp = tw.text.map(lambda s: bool(FP_ANY.search(s)))
tw["fp_neg"] = has_fp & ~has_sym  # parle de soi / de la COVID, mais sans aucun symptome (opinions, inquietude, quotidien)
hard = tw[tw.hard_neg].sample(min(int(tw.hard_neg.sum()), 4 * n_pos), random_state=SEED)       # symptome non vecu
fpn = tw[tw.fp_neg].sample(min(int(tw.fp_neg.sum()), 5 * n_pos), random_state=SEED)            # vecu sans symptome
easy = tw[(~has_sym) & (~tw.fp_neg)].sample(min(2 * n_pos, int((~has_sym).sum())), random_state=SEED)  # actualites diverses
train_df = pd.concat([pos, hard, fpn, easy]).sample(frac=1, random_state=SEED).reset_index(drop=True)
train_df["label"] = train_df.weak_label
print("positifs / neg. symptome non vecu / neg. vecu sans symptome / neg. simples :", n_pos, len(hard), len(fpn), len(easy))
print(train_df.label.value_counts().to_dict(), len(train_df))

# %% [markdown]
# ## 3. Jeu de test ecrit a la main (paraphrases)
# 20 positifs (symptomes personnels, dont certains **sans** mot du lexique) et 30 negatifs :
# actualites, conseils, blagues, chiffres **et** tweets a la premiere personne sans symptome (le piege principal).

# %%
MANUAL = [
 ("Woke up with a fever and a terrible cough, getting tested today", 1),
 ("I can't taste my coffee anymore and my nose is completely blocked", 1),
 ("My chest feels so tight since yesterday and I keep coughing", 1),
 ("Been shivering all night, my whole body hurts and I feel awful", 1),
 ("I think I have covid, lost my sense of smell this morning", 1),
 ("My husband has a high temperature and cant stop sneezing, scared its corona", 1),
 ("Day 3 of dry cough and exhaustion, I can barely get out of bed", 1),
 ("I've got a pounding headache and my throat is on fire, hope its just a cold", 1),
 ("Struggling to breathe properly since last night, my mom took me to the ER", 1),
 ("my kid has a fever and a runny nose, school sent everyone home", 1),
 ("Feeling dizzy and so tired, my muscles ache and I have chills", 1),
 ("I tested positive yesterday, so far only a mild sore throat", 1),
 ("can't stop coughing, I feel like I'm suffocating tonight", 1),
 ("I lost my taste and smell two days ago and still dont know why", 1),
 ("My sister has been vomiting and has diarrhea after getting back from Milan", 1),
 ("I feel feverish and my head is killing me, staying home tomorrow", 1),
 ("We all have a bad cough in the house and my wife has a fever", 1),
 ("My throat hurts and I am so weak today, wondering if I should get tested", 1),
 ("I keep getting short of breath climbing the stairs since I had covid", 1),
 ("Just got my results, I'm positive. Fever, aches, no appetite at all", 1),
 ("Common symptoms of coronavirus include fever and dry cough, says the WHO", 0),
 ("Government announces new lockdown measures starting Monday", 0),
 ("Wash your hands for 20 seconds and avoid touching your face #COVID19", 0),
 ("Stock markets fall again as coronavirus fears spread across Asia", 0),
 ("Lol this quarantine is making me lose my mind, send memes", 0),
 ("The number of confirmed cases in Italy has risen to 3,089", 0),
 ("Vaccine trial results expected next month according to the company", 0),
 ("Scientists explain how the virus attaches to cells in the lungs", 0),
 ("Schools will remain closed until further notice, the minister said", 0),
 ("Fever screening at airports is not enough, experts warn", 0),
 ("Check out my new playlist for working from home, so chill", 0),
 ("Masks are now mandatory in all public transport in the city", 0),
 ("Breaking: WHO declares the outbreak a global pandemic", 0),
 ("Doctors urge people with a cough or fever to call before visiting a clinic", 0),
 ("Trump says the virus will go away by April, fact check inside", 0),
 ("Grocery stores are limiting toilet paper purchases to two per customer", 0),
 ("Here is a thread on the history of pandemics, from plague to flu", 0),
 ("The football match has been postponed due to the coronavirus outbreak", 0),
 ("Hospitals are running out of ventilators, officials say", 0),
 ("Tips to boost your immune system during the epidemic", 0),
 ("I'm so worried about this coronavirus, I keep checking the news every hour", 0),
 ("My office is closed so I'm working from home all week, my cat is thrilled", 0),
 ("I just bought three packs of masks and my wife thinks I've lost my mind", 0),
 ("I think the government is handling this outbreak really badly", 0),
 ("My flight to Rome was cancelled and I can't get a refund, so frustrating", 0),
 ("We are staying home this weekend, my kids are bored but safe", 0),
 ("I don't trust these numbers, my friends in Wuhan say it's much worse", 0),
 ("My mom is a nurse and I'm so proud of her working through this crisis", 0),
 ("I miss going to the gym, my routine is completely ruined by the lockdown", 0),
 ("I got my vaccine appointment for Friday, so relieved", 0),
]
manual_df = pd.DataFrame(MANUAL, columns=["text", "label"])

# %% [markdown]
# ## 4. Fine-tuning de DistilBERT

# %%
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

MODEL_NAME = "distilbert-base-uncased"
MAXLEN, BS = 64, 64
EPOCHS = 1 if QUICK else 3
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(DEVICE)

idx = np.random.RandomState(SEED).permutation(len(train_df))
n_te, n_va = int(0.1 * len(idx)), int(0.1 * len(idx))
te_df, va_df, tr_df = train_df.iloc[idx[:n_te]], train_df.iloc[idx[n_te:n_te + n_va]], train_df.iloc[idx[n_te + n_va:]]
tr_df = pd.concat([tr_df, tr_df[tr_df.label == 1], tr_df[tr_df.label == 1]])  # sur-echantillonnage x3 des rares positifs
print(len(tr_df), len(va_df), len(te_df))


class DS(Dataset):
    def __init__(self, df): self.t, self.y = df.text.tolist(), df.label.tolist()
    def __len__(self): return len(self.t)
    def __getitem__(self, i): return self.t[i], self.y[i]


def collate(b):
    texts, ys = zip(*b)
    enc = tok(list(texts), padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt")
    enc["labels"] = torch.tensor(ys); return enc


tr_dl = DataLoader(DS(tr_df), batch_size=BS, shuffle=True, collate_fn=collate)
opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
steps = EPOCHS * len(tr_dl)
sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
scaler = torch.amp.GradScaler(enabled=(DEVICE == "cuda"))


@torch.no_grad()
def predict_proba(texts, bs=256):
    model.eval(); out = []
    order = np.argsort([len(t) for t in texts]); texts_sorted = [texts[i] for i in order]
    for i in range(0, len(texts_sorted), bs):
        enc = tok(texts_sorted[i:i + bs], padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt").to(DEVICE)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")):
            lg = model(**enc).logits
        out.append(torch.softmax(lg.float(), -1)[:, 1].cpu().numpy())
    p = np.concatenate(out); res = np.empty_like(p); res[order] = p; return res


from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

def evaluate(df, name):
    p = predict_proba(df.text.tolist()); yhat = (p > 0.5).astype(int); y = df.label.values
    r = {"n": len(df), "accuracy": float(accuracy_score(y, yhat)), "precision": float(precision_score(y, yhat, zero_division=0)),
         "recall": float(recall_score(y, yhat, zero_division=0)), "f1": float(f1_score(y, yhat, zero_division=0))}
    print(name, r); return r


history = []
for ep in range(EPOCHS):
    model.train(); tot, t0 = 0.0, time.time()
    for step, batch in enumerate(tr_dl):
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        opt.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")):
            loss = model(**batch).loss
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step(); tot += loss.item()
    r = evaluate(va_df, f"epoch {ep+1} val")
    history.append({"epoch": ep + 1, "train_loss": tot / len(tr_dl), **{f"val_{k}": v for k, v in r.items()}})
    print(f"epoch {ep+1} loss={tot/len(tr_dl):.4f} ({time.time()-t0:.0f}s)")

# %% [markdown]
# ## 5. Evaluation : labels faibles (test) et jeu manuel (generalisation)

# %%
metrics = {"weak_test": evaluate(te_df, "weak test"), "manual_test": evaluate(manual_df, "manual test (paraphrases)")}
mp = predict_proba(manual_df.text.tolist())
manual_df["prob"] = mp
print(manual_df.assign(pred=(mp > 0.5).astype(int))[["text", "label", "prob"]].to_string(max_colwidth=70))
print("tweets predits positifs (echantillon 15) :"); _s = score_df_probe = tw.sample(20000, random_state=1); _s = _s.assign(prob=predict_proba(_s.text.tolist())); print(_s[_s.prob > 0.5].text.head(15).str.slice(0, 110).to_string())

# %% [markdown]
# ## 6. Signal quotidien de symptomes
# Pour chaque jour : part de tweets classes " symptome personnel " (probabilite > 0.5), sur un echantillon
# <= 4 000 tweets/jour. Un lissage glissant sur 7 jours est calcule **par fenetre de collecte continue**
# (les jeux de tweets ont des trous : jan-fev 2020, avr-juin 2020, aout-oct 2020, avr-juin 2021).

# %%
MAX_PER_DAY = 600 if QUICK else 4000
score_df = tw.groupby("date", group_keys=False).apply(lambda g: g.sample(min(len(g), MAX_PER_DAY), random_state=SEED)).reset_index(drop=True)
print("tweets a scorer:", len(score_df))
t0 = time.time()
score_df["prob"] = predict_proba(score_df.text.tolist(), bs=512)
print(f"scoring {time.time()-t0:.0f}s")
score_df["pred"] = (score_df.prob > 0.5).astype(int)

daily = score_df.groupby("date").agg(n_tweets=("pred", "size"), symptom_share=("pred", "mean"), mean_prob=("prob", "mean")).reset_index()
daily = daily[daily.n_tweets >= 200].sort_values("date").reset_index(drop=True)
daily["window_id"] = (daily.date.diff().dt.days.fillna(1) > 3).cumsum()
daily["symptom_share_7d"] = daily.groupby("window_id")["symptom_share"].transform(lambda s: s.rolling(7, min_periods=3).mean())
daily = daily.dropna(subset=["symptom_share_7d"])
daily.to_csv(f"{OUT}/daily_symptom_signal.csv", index=False)
print(daily.groupby("window_id").agg(start=("date", "min"), end=("date", "max"), days=("date", "size"), share=("symptom_share", "mean")))

# Echantillon de tweets anonymises pour la demo Streamlit (<= 40 / jour)
demo = score_df.groupby("date", group_keys=False).apply(lambda g: g.sample(min(len(g), 40), random_state=SEED))
demo[["date", "text", "prob"]].assign(text=lambda d: d.text.str.slice(0, 280)).to_csv(f"{OUT}/sample_tweets.csv", index=False)

# %% [markdown]
# ## 7. Sauvegarde (modele en fp16 pour reduire la taille)

# %%
model.half().save_pretrained(f"{OUT}/distilbert_symptoms"); tok.save_pretrained(f"{OUT}/distilbert_symptoms")
json.dump({"model": MODEL_NAME, "maxlen": MAXLEN, "metrics": metrics, "history": history,
           "n_train": len(tr_df), "n_pos_weak": int(n_pos), "n_tweets_scored": int(len(score_df)),
           "windows": daily.groupby("window_id").agg(start=("date", "min"), end=("date", "max")).astype(str).to_dict("records")},
          open(f"{OUT}/transformer_config.json", "w"), indent=2, ensure_ascii=False)
print(os.listdir(OUT))
