"""Exporte data/processed/series.csv : séries journalières par pays (admissions, cas, vaccination, rigueur)
utilisées par l'Agent LSTM à l'inférence. Même logique que notebooks/01_lstm_admissions.py."""
import os, numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data")
cols = ["iso_code", "location", "date", "weekly_hosp_admissions_per_million", "new_cases_smoothed_per_million",
        "people_fully_vaccinated_per_hundred", "stringency_index"]
owid = pd.read_csv(f"{RAW}/owid/owid-covid-data.csv", usecols=cols, parse_dates=["date"], low_memory=False)
owid = owid[~owid.iso_code.str.startswith("OWID", na=False)]
vac = pd.read_csv(f"{RAW}/vacc/country_vaccinations.csv", usecols=["country", "date", "people_fully_vaccinated_per_hundred"], parse_dates=["date"])
vac = vac.rename(columns={"country": "location", "people_fully_vaccinated_per_hundred": "vax_wvp"})
owid = owid.merge(vac, on=["location", "date"], how="left")
owid["vax_pct"] = owid["people_fully_vaccinated_per_hundred"].fillna(owid["vax_wvp"])
counts = owid.dropna(subset=["weekly_hosp_admissions_per_million"]).groupby("location").size()
countries = sorted(counts[counts >= 300].index)

out = []
for c in countries:
    df = owid[owid.location == c].sort_values("date").set_index("date")
    adm = df["weekly_hosp_admissions_per_million"].dropna()
    idx = pd.date_range(adm.index.min(), adm.index.max(), freq="D")
    o = pd.DataFrame(index=idx)
    o["adm_pm"] = df["weekly_hosp_admissions_per_million"].reindex(idx).interpolate(limit=7)
    o["cases_pm"] = df["new_cases_smoothed_per_million"].reindex(idx).interpolate(limit=7).fillna(0).clip(lower=0)
    o["vax_pct"] = df["vax_pct"].reindex(idx).ffill().fillna(0).clip(0, 100)
    o["stringency_index"] = df["stringency_index"].reindex(idx).interpolate(limit=14)
    o = o.dropna(subset=["adm_pm"]); o["adm_pm"] = o["adm_pm"].clip(lower=0)
    o["location"] = c; out.append(o.reset_index(names="date"))
res = pd.concat(out)
os.makedirs(f"{ROOT}/data/processed", exist_ok=True)
res.round(4).to_csv(f"{ROOT}/data/processed/series.csv", index=False)
print(len(res), "lignes,", len(countries), "pays ->", f"{ROOT}/data/processed/series.csv")
