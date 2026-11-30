"""Funzioni comuni per i dati di Ordito.

Si scarica nel notebook con

    !wget -q https://raw.githubusercontent.com/mid079/machine-learning-teoria-pratica/main/ordito.py

e si importa con ``from ordito import carica, tabella_clienti``.
Ogni funzione è spiegata nel capitolo in cui compare la prima volta.
"""

import os
import urllib.request

import pandas as pd

URL = "https://raw.githubusercontent.com/mid079/machine-learning-teoria-pratica/main/dati/"


def carica(nome, colonne=None):
    """Legge una tabella di Ordito, scaricandola la prima volta.

    ``nome`` è il nome della tabella senza estensione, ad esempio "scontrini",
    oppure un percorso dentro la cartella dei dati, come "verita/motivi_resi".
    """
    file = nome.split("/")[-1] + ".parquet"
    if not os.path.exists(file):
        urllib.request.urlretrieve(URL + nome + ".parquet", file)
    return pd.read_parquet(file, columns=colonne)


def tabella_clienti(data, clienti, scontrini):
    """Una riga per ogni cliente attivo nell'anno prima della data (capitoli 5 e 8).

    Contiene le abitudini d'acquisto nell'anno, i giorni dall'ultimo acquisto,
    alcune informazioni anagrafiche e il target ``abbandona``: 1 se il cliente
    non compra più nei sei mesi successivi alla data.
    """
    data = pd.Timestamp(data)
    storico = scontrini.dropna(subset=["id_cliente"])
    passato = storico[storico["data_ora"] < data]
    ultimo_anno = passato[passato["data_ora"] >= data - pd.DateOffset(years=1)]
    t = ultimo_anno.groupby("id_cliente").agg(
        acquisti=("id_scontrino", "size"),
        spesa=("totale", "sum"),
        quota_online=("canale", lambda c: (c == "online").mean()),
    )
    ultimo = passato.groupby("id_cliente")["data_ora"].max()
    t["giorni_ultimo"] = (data - ultimo.reindex(t.index)).dt.days
    anagrafica = clienti.set_index("id_cliente")[["anno_nascita", "data_iscrizione", "app", "consenso_marketing"]]
    t = t.join(anagrafica)
    t["eta"] = data.year - t["anno_nascita"].where(t["anno_nascita"] > 1900).astype(float)
    t["mesi_iscritto"] = (data - t["data_iscrizione"]).dt.days / 30.4
    t[["app", "consenso_marketing"]] = t[["app", "consenso_marketing"]].astype(int)
    futuro = storico[(storico["data_ora"] >= data) & (storico["data_ora"] < data + pd.DateOffset(months=6))]
    t["abbandona"] = (~t.index.isin(futuro["id_cliente"])).astype(int)
    return t.drop(columns=["anno_nascita", "data_iscrizione"])
