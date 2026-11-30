"""Previsioni settimanali delle vendite per categoria: le funzioni comuni agli script."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ORIZZONTI = range(1, 9)                       # da 1 a 8 settimane avanti
COLONNE = ["categoria", "sett_anno", "ultima", "media_4"]


def vendite_settimanali(righe, scontrini, articoli):
    """Pezzi venduti per settimana (dal lunedì) e categoria: la tabella larga del capitolo 14."""
    r = righe.merge(scontrini, on="id_scontrino").merge(articoli, on="id_modello")
    r["settimana"] = r["data_ora"].dt.to_period("W-SUN").dt.start_time
    return r.pivot_table(index="settimana", columns="categoria", values="quantita", aggfunc="sum", fill_value=0)


def tabella_lunga(vendite):
    """Una riga per settimana e categoria, con la settimana dell'anno."""
    lunga = vendite.stack().rename("pezzi").reset_index()
    lunga = lunga.sort_values(["settimana", "categoria"]).reset_index(drop=True)
    lunga["sett_anno"] = lunga["settimana"].dt.isocalendar().week.astype(int).clip(upper=52)
    lunga["categoria"] = lunga["categoria"].astype("category")
    return lunga


def con_ritardi(lunga, h):
    """Le feature di ritardo disponibili h settimane prima (capitolo 14)."""
    gruppo = lunga.groupby("categoria", observed=True)["pezzi"]
    t = lunga.copy()
    t["ultima"] = gruppo.shift(h)
    t["media_4"] = gruppo.transform(lambda s: s.shift(h).rolling(4).mean())
    return t


def controlla(vendite, categorie_attese, lunedi):
    """Controlli sui dati prima di prevedere: restituisce gli errori che bloccano e gli avvisi."""
    errori, avvisi = [], []
    if vendite.index[-1] != pd.Timestamp(lunedi) - pd.Timedelta(weeks=1):
        errori.append(f"manca la settimana appena finita: l'ultima nei dati è {vendite.index[-1].date()}")
    mancanti = set(categorie_attese) - set(vendite.columns)
    if mancanti:
        errori.append(f"categorie mancanti: {sorted(mancanti)}")
    if (vendite.index.to_series().diff().dropna() != pd.Timedelta(days=7)).any():
        errori.append("ci sono settimane mancanti nella serie")
    if (vendite < 0).any().any():
        errori.append("ci sono vendite negative")
    ultima, precedenti = vendite.iloc[-1], vendite.iloc[-9:-1]
    totale = ultima.sum() / precedenti.sum(axis=1).median()            # la catena intera rispetto alle 8 settimane prima
    if not 0.5 <= totale <= 2:
        errori.append(f"totale dell'ultima settimana {totale:.2f} volte la mediana delle 8 precedenti")
    rapporto = ultima / precedenti.median().replace(0, np.nan)
    strane = rapporto[(rapporto < 0.2) | (rapporto > 5)]
    if len(strane):
        avvisi.append("categorie fuori scala: " + ", ".join(f"{c} ({x:.2f})" for c, x in strane.items()))
    return errori, avvisi


def allena(vendite, fino_al):
    """Allena un modello per ogni orizzonte con i dati fino alla settimana prima di `fino_al`."""
    lunga = tabella_lunga(vendite[vendite.index < fino_al])
    modelli = {}
    for h in ORIZZONTI:
        dati = con_ritardi(lunga, h).dropna(subset=COLONNE)
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, categorical_features="from_dtype",
                                          random_state=0)
        modelli[h] = m.fit(dati[COLONNE], np.log1p(dati["pezzi"]))
    scheda = {"versione": pd.Timestamp(fino_al).strftime("%Y-%m-%d"),
              "dati_dal": str(lunga["settimana"].min().date()), "dati_al": str(lunga["settimana"].max().date()),
              "categorie": list(lunga["categoria"].cat.categories), "colonne": COLONNE,
              "orizzonti": list(ORIZZONTI), "righe": int(len(lunga))}
    return modelli, scheda


def salva(modelli, scheda, cartella):
    cartella = Path(cartella)
    cartella.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelli, cartella / f"modello_{scheda['versione']}.joblib")       # i modelli, in un file solo
    (cartella / f"modello_{scheda['versione']}.json").write_text(json.dumps(scheda, indent=2))   # la scheda, leggibile


def carica_ultimo(cartella, lunedi):
    """Il modello più recente tra quelli allenati prima di `lunedi`."""
    giorno = pd.Timestamp(lunedi).strftime("%Y-%m-%d")
    file = [f for f in sorted(Path(cartella).glob("modello_*.joblib")) if f.stem[8:] <= giorno][-1]   # data nel nome
    scheda = json.loads(file.with_suffix(".json").read_text())
    return joblib.load(file), scheda


def prevedi(modelli, scheda, vendite, lunedi):
    """Previsioni fatte il lunedì `lunedi` per la settimana in corso e le 7 seguenti."""
    lunedi = pd.Timestamp(lunedi)
    storia = vendite[vendite.index < lunedi]                            # solo le settimane già finite
    # le stesse categorie, nello stesso ordine, viste durante l'allenamento
    categorie = pd.Categorical(storia.columns, categories=scheda["categorie"])
    righe = []
    for h in ORIZZONTI:
        settimana = lunedi + pd.Timedelta(weeks=h - 1)
        X = pd.DataFrame({"categoria": categorie,
                          "sett_anno": min(settimana.isocalendar().week, 52),
                          "ultima": storia.iloc[-1].to_numpy(),
                          "media_4": storia.iloc[-4:].mean().to_numpy()})
        righe.append(pd.DataFrame({"fatta_il": lunedi, "settimana": settimana, "h": h,
                                   "categoria": storia.columns, "prevista": np.expm1(modelli[h].predict(X)),
                                   "versione": scheda["versione"]}))
    return pd.concat(righe, ignore_index=True)
