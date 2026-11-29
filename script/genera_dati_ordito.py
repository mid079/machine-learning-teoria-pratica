"""
Genera i dati sintetici di Ordito, la catena di abbigliamento immaginaria
che accompagna il libro «Machine Learning. Teoria, matematica e pratica
degli algoritmi».

Ordito ha 40 negozi in Italia e un sito di vendita online. I dati coprono
tre anni, dal 1° gennaio 2023 al 31 dicembre 2025, e sono divisi in nove
tabelle collegate tra loro:

    negozi, articoli, varianti, clienti, cassieri,
    scontrini, righe_scontrino, resi, ordini_online

I dati non sono puliti: contengono apposta valori mancanti, outlier,
errori di battitura, rotture di stock, saldi e promozioni, e una piccola
quota di frodi interne di cui solo una parte è stata scoperta.

La cartella «verita» contiene ciò che nella realtà nessuno conosce:
il segmento nascosto di ogni cliente, le frodi vere, le rotture di stock.
Serve per verificare gli esercizi: non apritela prima di averli fatti.

Il seme fisso garantisce che chiunque esegua lo script ottenga
esattamente gli stessi dati usati nel libro.

Uso:
    python genera_dati_ordito.py                 # scrive in ../dati
    python genera_dati_ordito.py --uscita cartella --formato csv

Licenza MIT. Tutti i nomi, i clienti e i fatti sono inventati.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

SEME = 42
INIZIO = pd.Timestamp("2023-01-01")
FINE = pd.Timestamp("2025-12-31")
GIORNI = pd.date_range(INIZIO, FINE, freq="D")
N_GIORNI = len(GIORNI)

# Obiettivi di dimensione (approssimativi)
N_MODELLI = 2000
N_CLIENTI = 60_000
N_SCONTRINI_ANONIMI = 790_000


# ---------------------------------------------------------------------------
# Calendario: saldi, collezioni, festività
# ---------------------------------------------------------------------------

PASQUA = [pd.Timestamp(d) for d in ("2023-04-09", "2024-03-31", "2025-04-20")]
# Primo sabato di luglio: inizio dei saldi estivi
SALDI_ESTIVI = {2023: "2023-07-01", 2024: "2024-07-06", 2025: "2025-07-05"}
# Venerdì nero: quarto venerdì di novembre
BLACK_FRIDAY = {2023: "2023-11-24", 2024: "2024-11-29", 2025: "2025-11-28"}
# Settimane fedeltà: sconto riservato ai titolari della carta
SETTIMANE_FEDELTA = ["2023-05-08", "2023-10-09", "2024-05-13",
                     "2024-10-07", "2025-05-12", "2025-10-13"]

# Collezioni in ordine cronologico. PE = primavera-estate, AI = autunno-inverno.
COLLEZIONI = ["AI21", "PE22", "AI22", "PE23", "AI23", "PE24", "AI24", "PE25", "AI25"]
CONTINUATIVO = "CONT"


def calendario():
    """Restituisce un DataFrame con una riga per giorno e le sue proprietà."""
    cal = pd.DataFrame({"data": GIORNI})
    cal["anno"] = cal.data.dt.year
    cal["mese"] = cal.data.dt.month
    cal["giorno_sett"] = cal.data.dt.dayofweek  # 0 = lunedì

    # Saldi invernali: 5 gennaio - 28 febbraio. Estivi: primo sabato di luglio - 31 agosto.
    inizio_saldi = np.full(N_GIORNI, np.datetime64("NaT", "ns"))
    for anno in (2023, 2024, 2025):
        inv = (cal.data >= f"{anno}-01-05") & (cal.data <= f"{anno}-02-28")
        est = (cal.data >= SALDI_ESTIVI[anno]) & (cal.data <= f"{anno}-08-31")
        inizio_saldi[inv.values] = np.datetime64(f"{anno}-01-05")
        inizio_saldi[est.values] = np.datetime64(SALDI_ESTIVI[anno])
    cal["saldi"] = ~pd.isna(inizio_saldi)
    cal["giorno_saldi"] = np.where(cal.saldi, (cal.data.values - inizio_saldi).astype("timedelta64[D]").astype(float), -1)

    # Collezione in vendita: AI dell'anno prima fino al 14 febbraio,
    # PE dal 15 febbraio al 19 agosto, AI dal 20 agosto.
    md = cal.mese * 100 + cal.data.dt.day
    idx_pe = {2023: 3, 2024: 5, 2025: 7}
    corrente = np.where(md < 215, cal.anno.map(idx_pe) - 1,
                        np.where(md < 820, cal.anno.map(idx_pe), cal.anno.map(idx_pe) + 1))
    cal["coll_corrente"] = corrente

    bf = np.zeros(N_GIORNI, bool)
    for d in BLACK_FRIDAY.values():
        d = pd.Timestamp(d)
        bf |= ((cal.data >= d - pd.Timedelta(days=4)) & (cal.data <= d + pd.Timedelta(days=3))).values
    cal["black_friday"] = bf

    fed = np.zeros(N_GIORNI, bool)
    for d in SETTIMANE_FEDELTA:
        d = pd.Timestamp(d)
        fed |= ((cal.data >= d) & (cal.data <= d + pd.Timedelta(days=6))).values
    cal["settimana_fedelta"] = fed

    cal["chiuso"] = (md.isin([101, 1225]) | cal.data.isin(PASQUA)).values
    cal["ferragosto"] = (md == 815).values

    # Moltiplicatore stagionale del traffico
    m = cal.mese.map({1: 1.0, 2: 0.75, 3: 0.95, 4: 1.0, 5: 1.0, 6: 0.95,
                      7: 1.0, 8: 0.72, 9: 1.0, 10: 1.05, 11: 1.05, 12: 1.3}).values.astype(float)
    gs = cal.giorno_saldi.values
    m *= np.where(cal.saldi & (gs < 14), 1.6, np.where(cal.saldi & (gs < 30), 1.2, np.where(cal.saldi, 0.95, 1.0)))
    m *= np.where((cal.mese == 12) & (cal.data.dt.day.between(8, 24)), 1.25, 1.0)
    m *= np.where((cal.mese == 12) & (cal.data.dt.day >= 27), 0.8, 1.0)
    m *= np.where(cal.black_friday, 1.4, 1.0)
    m *= 1 + 0.03 * (cal.data - INIZIO).dt.days.values / 365
    cal["stagionalita"] = m
    return cal


# ---------------------------------------------------------------------------
# Negozi
# ---------------------------------------------------------------------------

# città, regione, popolazione del comune (migliaia, approssimata), indice di reddito
CITTA = {
    "Milano": ("Lombardia", 1370, 1.35), "Roma": ("Lazio", 2750, 1.15),
    "Napoli": ("Campania", 910, 0.85), "Torino": ("Piemonte", 850, 1.1),
    "Palermo": ("Sicilia", 630, 0.8), "Genova": ("Liguria", 560, 1.05),
    "Bologna": ("Emilia-Romagna", 390, 1.25), "Firenze": ("Toscana", 360, 1.2),
    "Bari": ("Puglia", 315, 0.9), "Catania": ("Sicilia", 300, 0.8),
    "Verona": ("Veneto", 255, 1.15), "Padova": ("Veneto", 207, 1.15),
    "Trieste": ("Friuli-Venezia Giulia", 200, 1.1), "Brescia": ("Lombardia", 197, 1.15),
    "Parma": ("Emilia-Romagna", 198, 1.2), "Modena": ("Emilia-Romagna", 185, 1.2),
    "Reggio Calabria": ("Calabria", 170, 0.75), "Perugia": ("Umbria", 162, 1.0),
    "Cagliari": ("Sardegna", 148, 0.95), "Rimini": ("Emilia-Romagna", 150, 1.05),
    "Salerno": ("Campania", 127, 0.9), "Bergamo": ("Lombardia", 120, 1.25),
    "Pescara": ("Abruzzo", 119, 0.95), "Trento": ("Trentino-Alto Adige", 119, 1.25),
    "Caserta": ("Campania", 74, 0.85), "Lecce": ("Puglia", 95, 0.85),
    "Pisa": ("Toscana", 90, 1.1), "Ancona": ("Marche", 99, 1.0),
}

# 40 negozi: (città, tipo). I centri commerciali e gli outlet sono in periferia.
ELENCO_NEGOZI = [
    ("Milano", "centro"), ("Milano", "centro"), ("Milano", "centro commerciale"), ("Milano", "outlet"),
    ("Roma", "centro"), ("Roma", "centro"), ("Roma", "centro commerciale"), ("Roma", "outlet"),
    ("Napoli", "centro"), ("Napoli", "centro commerciale"), ("Torino", "centro"),
    ("Torino", "centro commerciale"), ("Palermo", "centro"), ("Palermo", "centro commerciale"),
    ("Genova", "centro"), ("Bologna", "centro"), ("Bologna", "centro commerciale"),
    ("Firenze", "centro"), ("Firenze", "outlet"), ("Bari", "centro"), ("Bari", "centro commerciale"),
    ("Catania", "centro commerciale"), ("Verona", "centro"), ("Padova", "centro"),
    ("Trieste", "centro"), ("Brescia", "centro commerciale"), ("Parma", "centro"),
    ("Modena", "centro commerciale"), ("Reggio Calabria", "centro"), ("Perugia", "centro commerciale"),
    ("Cagliari", "centro"), ("Rimini", "outlet"), ("Salerno", "centro"), ("Bergamo", "centro"),
    ("Pescara", "centro commerciale"), ("Trento", "centro"), ("Caserta", "outlet"),
    ("Lecce", "centro"), ("Pisa", "centro"), ("Ancona", "centro commerciale"),
]

# Negozi aperti durante il periodo coperto dai dati
APERTURE_RECENTI = {12: "2023-04-15", 27: "2023-10-01", 33: "2024-05-10", 38: "2025-03-20"}


def genera_negozi(rng):
    righe = []
    for i, (citta, tipo) in enumerate(ELENCO_NEGOZI):
        regione, pop, reddito = CITTA[citta]
        mq = {"centro": rng.uniform(140, 420), "centro commerciale": rng.uniform(300, 800),
              "outlet": rng.uniform(450, 1000)}[tipo]
        apertura = APERTURE_RECENTI.get(i)
        if apertura is None:
            apertura = pd.Timestamp("2006-01-01") + pd.Timedelta(days=int(rng.integers(0, 6000)))
        parcheggio = tipo != "centro" or rng.random() < 0.15
        righe.append(dict(id_negozio=f"N{i + 1:02d}", citta=citta, regione=regione, tipo=tipo,
                          mq=round(mq), parcheggio=parcheggio, data_apertura=pd.Timestamp(apertura),
                          popolazione_comune_migliaia=pop, indice_reddito_area=reddito))
    neg = pd.DataFrame(righe)
    # Effetto nascosto del singolo negozio (posizione, vetrina, personale)
    effetto = rng.lognormal(0, 0.18, len(neg))
    traffico = (25 + 0.06 * neg.mq) * neg.tipo.map({"centro": 1.0, "centro commerciale": 1.15, "outlet": 1.25})
    traffico *= (neg.popolazione_comune_migliaia / 500) ** 0.15 * neg.indice_reddito_area ** 0.8 * effetto
    neg["_traffico"] = traffico.values
    # Il sito online compare tra i negozi con il codice WEB
    web = dict(id_negozio="WEB", citta=None, regione=None, tipo="online", mq=np.nan, parcheggio=None,
               data_apertura=pd.Timestamp("2018-03-01"), popolazione_comune_migliaia=np.nan,
               indice_reddito_area=np.nan, _traffico=0.0)
    neg = pd.concat([neg, pd.DataFrame([web])], ignore_index=True)
    neg.loc[17, "mq"] = np.nan  # un dato mancante nell'anagrafica
    return neg


# ---------------------------------------------------------------------------
# Articoli e varianti
# ---------------------------------------------------------------------------

# categoria: (prezzo base €, tasso di reso relativo, stagione: PE/AI/entrambe, taglie)
CATEGORIE = {
    "t-shirt": (19, 0.7, "entrambe", "lettere"), "camicie": (45, 1.0, "entrambe", "lettere"),
    "maglieria": (49, 0.9, "AI", "lettere"), "felpe": (39, 0.8, "entrambe", "lettere"),
    "pantaloni": (55, 1.2, "entrambe", "numeri"), "jeans": (59, 1.4, "entrambe", "numeri"),
    "gonne": (45, 1.1, "entrambe", "numeri"), "abiti": (79, 1.5, "entrambe", "lettere"),
    "giacche": (119, 1.1, "entrambe", "lettere"), "cappotti": (179, 1.0, "AI", "lettere"),
    "piumini": (149, 0.9, "AI", "lettere"), "costumi": (35, 0.8, "PE", "lettere"),
    "bermuda": (35, 0.9, "PE", "numeri"), "scarpe": (79, 1.3, "entrambe", "scarpe"),
    "accessori": (25, 0.4, "entrambe", "unica"),
}
PESO_CATEGORIA = {"t-shirt": 1.4, "camicie": 1.1, "maglieria": 1.2, "felpe": 0.9, "pantaloni": 1.1,
                  "jeans": 1.0, "gonne": 0.6, "abiti": 0.8, "giacche": 0.6, "cappotti": 0.5,
                  "piumini": 0.5, "costumi": 0.6, "bermuda": 0.6, "scarpe": 0.7, "accessori": 1.0}
CATEGORIE_CONTINUATIVE = ["t-shirt", "jeans", "camicie", "maglieria", "pantaloni", "accessori"]
TAGLIE = {
    "lettere": (["XS", "S", "M", "L", "XL", "XXL"], [0.07, 0.2, 0.3, 0.24, 0.13, 0.06]),
    "numeri": (["40", "42", "44", "46", "48", "50", "52", "54"], [0.08, 0.14, 0.18, 0.18, 0.16, 0.13, 0.08, 0.05]),
    "scarpe": ([str(t) for t in range(36, 46)], [0.05, 0.09, 0.12, 0.12, 0.1, 0.1, 0.12, 0.12, 0.1, 0.08]),
    "unica": (["TU"], [1.0]),
}
COLORI = {"nero": 0.5, "blu": 0.4, "bianco": 0.35, "grigio": 0.15, "beige": 0.1, "verde": -0.1,
          "rosso": -0.1, "rosa": -0.2, "marrone": -0.15, "azzurro": -0.05, "giallo": -0.45,
          "fucsia": -0.5, "arancio": -0.55}
CODICI_COLORE = {"nero": "NER", "blu": "BLU", "bianco": "BIA", "grigio": "GRI", "beige": "BEI",
                 "verde": "VER", "rosso": "RSS", "rosa": "RSA", "marrone": "MAR", "azzurro": "AZZ",
                 "giallo": "GIA", "fucsia": "FUC", "arancio": "ARA"}
MATERIALI = {"t-shirt": ["cotone"], "camicie": ["cotone", "lino", "viscosa"], "maglieria": ["lana", "cotone", "cashmere"],
             "felpe": ["cotone", "poliestere"], "pantaloni": ["cotone", "lana", "lino", "viscosa"],
             "jeans": ["denim"], "gonne": ["viscosa", "cotone", "lana"], "abiti": ["viscosa", "seta", "cotone", "lino"],
             "giacche": ["lana", "cotone", "lino", "poliestere"], "cappotti": ["lana", "cashmere"],
             "piumini": ["nylon"], "costumi": ["poliestere"], "bermuda": ["cotone", "lino"],
             "scarpe": ["pelle", "tela"], "accessori": ["pelle", "lana", "cotone", "seta"]}
NOMI = {"t-shirt": ["T-shirt girocollo", "T-shirt scollo a V", "T-shirt stampata", "Polo"],
        "camicie": ["Camicia Oxford", "Camicia in popeline", "Camicia coreana", "Blusa"],
        "maglieria": ["Maglione girocollo", "Cardigan", "Dolcevita", "Maglia a coste"],
        "felpe": ["Felpa con cappuccio", "Felpa girocollo", "Felpa con zip"],
        "pantaloni": ["Chino", "Pantalone sartoriale", "Pantalone cargo", "Pantalone palazzo"],
        "jeans": ["Jeans dritto", "Jeans skinny", "Jeans a zampa", "Jeans mom"],
        "gonne": ["Gonna midi", "Minigonna", "Gonna a pieghe"], "abiti": ["Abito midi", "Abito chemisier", "Abito lungo"],
        "giacche": ["Blazer", "Giacca di jeans", "Giubbotto", "Trench"], "cappotti": ["Cappotto doppiopetto", "Cappotto lungo", "Montgomery"],
        "piumini": ["Piumino corto", "Piumino lungo", "Gilet imbottito"], "costumi": ["Costume intero", "Bikini", "Boxer mare"],
        "bermuda": ["Bermuda chino", "Bermuda in lino"], "scarpe": ["Sneaker", "Mocassino", "Stivaletto", "Sandalo"],
        "accessori": ["Sciarpa", "Cintura", "Borsa a tracolla", "Cappello", "Foulard"]}


def genera_articoli(rng):
    # Ripartizione dei modelli: 300 continuativi, il resto diviso tra le collezioni
    collezioni = [CONTINUATIVO] * 300
    per_coll = (N_MODELLI - 300) // len(COLLEZIONI)
    for c in COLLEZIONI:
        collezioni += [c] * per_coll
    collezioni += [COLLEZIONI[-1]] * (N_MODELLI - len(collezioni))
    collezioni = np.array(collezioni)

    cat_list = list(CATEGORIE)
    righe = []
    for i, coll in enumerate(collezioni):
        if coll == CONTINUATIVO:
            ammesse = CATEGORIE_CONTINUATIVE
        else:
            stag = coll[:2]
            ammesse = [c for c in cat_list if CATEGORIE[c][2] in ("entrambe", stag)]
        pesi = np.array([PESO_CATEGORIA[c] for c in ammesse])
        cat = ammesse[rng.choice(len(ammesse), p=pesi / pesi.sum())]
        if cat in ("gonne", "abiti"):
            genere = "donna"
        elif cat in ("accessori", "t-shirt") and rng.random() < 0.2:
            genere = "unisex"
        else:
            genere = "donna" if rng.random() < 0.58 else "uomo"
        premium = rng.random() < 0.2
        materiali = MATERIALI[cat]
        if coll.startswith("PE"):
            materiali = [m for m in materiali if m not in ("lana", "cashmere")] or materiali
        else:
            materiali = [m for m in materiali if m != "lino"] or materiali
        materiale = materiali[rng.integers(len(materiali))]
        if materiale == "cashmere":
            premium = True
        prezzo = CATEGORIE[cat][0] * rng.lognormal(0, 0.2) * (1.6 if premium else 1.0)
        prezzo = max(9.9, np.round(prezzo / 5) * 5 - 0.1)
        vest = None if cat in ("scarpe", "accessori") else rng.choice(["slim", "regular", "oversize"], p=[0.3, 0.55, 0.15])
        righe.append(dict(id_modello=f"M{i + 1:04d}", nome=f"{NOMI[cat][rng.integers(len(NOMI[cat]))]}",
                          categoria=cat, genere=genere, collezione=coll, linea="premium" if premium else "base",
                          materiale=materiale, vestibilita=vest, prezzo_listino=prezzo,
                          costo_acquisto=round(prezzo / 1.22 / rng.uniform(2.2, 3.0), 2)))
    art = pd.DataFrame(righe)

    # Colori del modello: da 1 a 4, il primo è il principale
    n_col = rng.choice([1, 2, 3, 4], N_MODELLI, p=[0.3, 0.35, 0.25, 0.1])
    nomi_col = np.array(list(COLORI))
    eff_col = np.array(list(COLORI.values()))
    prob_col = np.exp(eff_col * 1.5)
    prob_col /= prob_col.sum()
    colori_modello = [rng.choice(nomi_col, k, replace=False, p=prob_col) for k in n_col]
    art["colore_principale"] = [c[0] for c in colori_modello]

    # Popolarità nascosta: dipende in parte da caratteristiche osservabili
    z_prezzo = art.groupby("categoria").prezzo_listino.transform(lambda s: (s - s.mean()) / (s.std() + 1e-9)).fillna(0)
    log_pop = (art.categoria.map(PESO_CATEGORIA).apply(np.log)
               + art.colore_principale.map(COLORI)
               - 0.45 * z_prezzo
               + np.where(art.vestibilita == "oversize", -0.2, 0)
               + np.where(art.linea == "premium", -0.3, 0)
               + rng.normal(0, 0.7, N_MODELLI))
    art["_pop"] = np.exp(log_pop)
    # Difetti nascosti che fanno aumentare i resi
    art["_veste_piccolo"] = (rng.random(N_MODELLI) < 0.08) & art.vestibilita.notna()
    art["_qualita_scarsa"] = rng.random(N_MODELLI) < 0.04
    art["_mult_reso"] = (art.categoria.map(lambda c: CATEGORIE[c][1])
                         * np.where(art._veste_piccolo, 2.0, 1.0)
                         * np.where(art._qualita_scarsa, 1.8, 1.0)
                         * np.where(art.vestibilita == "slim", 1.2, 1.0))
    # Livello di sconto ai saldi: i modelli che vendono meno vengono scontati di più
    q = art._pop.rank(pct=True)
    art["_sconto_saldi"] = np.where(q < 0.33, 50, np.where(q < 0.75, 40, 30))
    art["_promo_continuativo"] = (art.collezione == CONTINUATIVO) & (rng.random(N_MODELLI) < 0.4)

    # Varianti: colore × taglia
    var = []
    for i, row in enumerate(art.itertuples()):
        taglie, quote = TAGLIE[CATEGORIE[row.categoria][3]]
        k = len(colori_modello[i])
        quote_col = np.array([0.55, 0.25, 0.13, 0.07][:k])
        quote_col /= quote_col.sum()
        for ci, col in enumerate(colori_modello[i]):
            for t, qt in zip(taglie, quote):
                var.append((row.id_modello, i, col, t, quote_col[ci] * qt))
    var = pd.DataFrame(var, columns=["id_modello", "_idx_modello", "colore", "taglia", "_quota"])
    var["sku"] = var.id_modello + "-" + var.colore.map(CODICI_COLORE) + "-" + var.taglia
    art.loc[rng.random(N_MODELLI) < 0.02, "materiale"] = None  # anagrafica incompleta
    return art, var


# ---------------------------------------------------------------------------
# Clienti con carta fedeltà
# ---------------------------------------------------------------------------

# segmento nascosto: quota, età media, visite/anno, quota online, abbandono/anno, quota donne
SEGMENTI = {
    "giovani di tendenza": (0.22, 25, 8.0, 0.55, 0.18, 0.62),
    "famiglie attente al prezzo": (0.25, 44, 6.0, 0.35, 0.12, 0.7),
    "classico professionale": (0.20, 48, 5.0, 0.35, 0.10, 0.45),
    "acquirenti occasionali": (0.28, 42, 1.8, 0.25, 0.35, 0.55),
    "grandi clienti": (0.05, 45, 16.0, 0.45, 0.05, 0.6),
}


def genera_clienti(rng, negozi):
    nomi_seg = list(SEGMENTI)
    quote = np.array([s[0] for s in SEGMENTI.values()])
    seg = rng.choice(len(nomi_seg), N_CLIENTI, p=quote)
    par = np.array([SEGMENTI[n][1:] for n in nomi_seg])
    eta_media, visite, quota_online, abbandono, quota_donne = par[seg].T

    eta = np.clip(rng.normal(eta_media, np.where(seg == 0, 4, 11)), 18, 85).round()
    anno_nascita = 2025 - eta
    genere = np.where(rng.random(N_CLIENTI) < quota_donne, "F", "M")

    # Iscrizione: due terzi prima del 2023, il resto durante il periodo
    prima = rng.random(N_CLIENTI) < 0.67
    giorni_prima = rng.integers(0, (INIZIO - pd.Timestamp("2016-01-01")).days, N_CLIENTI)
    giorni_dopo = rng.integers(0, N_GIORNI - 60, N_CLIENTI)
    iscrizione = np.where(prima, (pd.Timestamp("2016-01-01") + pd.to_timedelta(giorni_prima, "D")).values,
                          (INIZIO + pd.to_timedelta(giorni_dopo, "D")).values)
    iscrizione = pd.to_datetime(iscrizione)

    # Negozio di riferimento: tra quelli già aperti all'iscrizione, in proporzione al traffico
    fisici = negozi[negozi.id_negozio != "WEB"].reset_index(drop=True)
    aperture = fisici.data_apertura.values
    traffico = fisici._traffico.values
    aperto = aperture[None, :] <= iscrizione.values[:, None]  # clienti × negozi
    pesi = aperto * traffico[None, :]
    pesi = pesi / pesi.sum(1, keepdims=True)
    u = rng.random(N_CLIENTI)[:, None]
    scelta = (pesi.cumsum(1) < u).sum(1)
    negozio_rif = fisici.id_negozio.values[np.minimum(scelta, len(fisici) - 1)]
    citta = fisici.set_index("id_negozio").citta.reindex(negozio_rif).values

    canale = rng.choice(["negozio", "online", "app"], N_CLIENTI, p=[0.7, 0.2, 0.1])
    ha_app = rng.random(N_CLIENTI) < np.where(seg == 0, 0.6, np.where(seg == 4, 0.55, 0.3))
    ha_app |= canale == "app"
    consenso = rng.random(N_CLIENTI) < 0.65

    # Abbandono: tempo esponenziale dall'iscrizione
    h = abbandono * np.where(consenso, 0.7, 1.0) * np.where(ha_app, 0.7, 1.0) * np.where(eta < 25, 1.3, 1.0)
    anni_attivo = rng.exponential(1 / h)
    abbandono_data = iscrizione + pd.to_timedelta((anni_attivo * 365).astype(int), "D")

    cli = pd.DataFrame(dict(id_cliente=[f"C{i + 1:06d}" for i in range(N_CLIENTI)],
                            genere=genere, anno_nascita=anno_nascita, citta=citta,
                            negozio_riferimento=negozio_rif, data_iscrizione=iscrizione.normalize(),
                            canale_iscrizione=canale, app=ha_app, consenso_marketing=consenso))
    # Difetti: anni mancanti, valori segnaposto, genere non dichiarato
    cli["anno_nascita"] = cli.anno_nascita.astype("Int64")
    cli.loc[rng.random(N_CLIENTI) < 0.09, "anno_nascita"] = pd.NA
    cli.loc[rng.random(N_CLIENTI) < 0.003, "anno_nascita"] = 1900
    cli.loc[rng.random(N_CLIENTI) < 0.03, "genere"] = None

    nascosti = pd.DataFrame(dict(id_cliente=cli.id_cliente, segmento=np.array(nomi_seg)[seg],
                                 data_abbandono=abbandono_data.normalize()))
    nascosti["_seg"] = seg
    nascosti["_visite"] = 1.3 * visite * rng.gamma(2, 0.5, N_CLIENTI)
    nascosti["_quota_online"] = np.clip(rng.beta(2, 2, N_CLIENTI) * 2 * quota_online, 0, 0.95)
    return cli, nascosti


# ---------------------------------------------------------------------------
# Cassieri
# ---------------------------------------------------------------------------

def genera_cassieri(rng, negozi):
    fisici = negozi[negozi.id_negozio != "WEB"]
    righe = []
    k = 0
    for neg in fisici.itertuples():
        for j in range(10):
            k += 1
            if j < 6:  # nucleo storico
                assunz = max(neg.data_apertura - pd.Timedelta(days=14),
                             pd.Timestamp("2008-01-01") + pd.Timedelta(days=int(rng.integers(0, 5400))))
                assunz = min(assunz, max(neg.data_apertura - pd.Timedelta(days=14), INIZIO - pd.Timedelta(days=30)))
                cess = pd.NaT
                if rng.random() < 0.3:
                    cess = max(assunz, INIZIO) + pd.Timedelta(days=int(rng.integers(120, 1000)))
                    cess = cess if cess < FINE else pd.NaT
            else:  # nuove assunzioni
                assunz = max(neg.data_apertura - pd.Timedelta(days=14), INIZIO) + pd.Timedelta(days=int(rng.integers(0, 900)))
                cess = pd.NaT
            righe.append(dict(id_cassiere=f"K{k:03d}", id_negozio=neg.id_negozio,
                              data_assunzione=assunz.normalize(), data_cessazione=cess,
                              contratto="part-time" if rng.random() < 0.35 else "full-time",
                              turno_prevalente=rng.choice(["mattina", "pomeriggio", "spezzato"], p=[0.35, 0.4, 0.25])))
    cas = pd.DataFrame(righe)
    # Cassieri infedeli: 12, scelti tra chi lavora da tempo
    candidati = cas[cas.data_assunzione < INIZIO].index
    infedeli = rng.choice(candidati, 12, replace=False)
    cas["_infedele"] = False
    cas.loc[infedeli, "_infedele"] = True
    return cas


# ---------------------------------------------------------------------------
# Scontrini
# ---------------------------------------------------------------------------

PESI_SETT = np.array([0.8, 0.82, 0.88, 0.95, 1.1, 1.65, 1.0])
DOMENICA = {"centro": 0.6, "centro commerciale": 1.35, "outlet": 1.7}
ORE_NEGOZIO = np.arange(9, 20)
PESI_ORE_NEGOZIO = np.array([0.03, 0.07, 0.1, 0.11, 0.08, 0.06, 0.08, 0.1, 0.13, 0.14, 0.1])
PESI_ORE_ONLINE = np.array([1, 0.5, 0.3, 0.2, 0.2, 0.3, 0.6, 1.2, 1.8, 2.2, 2.4, 2.5, 2.8, 2.6, 2.4, 2.4,
                            2.6, 2.8, 3.0, 3.4, 4.0, 4.6, 4.2, 2.4])


def scegli_ora(rng, n, online):
    if online:
        ore = rng.choice(24, n, p=PESI_ORE_ONLINE / PESI_ORE_ONLINE.sum())
    else:
        ore = rng.choice(ORE_NEGOZIO, n, p=PESI_ORE_NEGOZIO / PESI_ORE_NEGOZIO.sum())
    return pd.to_timedelta(ore * 3600 + rng.integers(0, 3600, n), "s")


def campiona_giorni(rng, pesi, a, b):
    """Campiona un giorno per riga tra a e b (inclusi) con probabilità proporzionale ai pesi."""
    F = np.concatenate([[0], np.cumsum(pesi)])
    u = F[a] + rng.random(len(a)) * (F[b + 1] - F[a])
    return np.clip(np.searchsorted(F, u, side="right") - 1, a, b)


def genera_scontrini(rng, cal, negozi, clienti, nascosti):
    fisici = negozi[negozi.id_negozio != "WEB"].reset_index(drop=True)
    stag = cal.stagionalita.values
    dow = cal.giorno_sett.values

    # --- Scontrini anonimi: traffico per negozio e giorno
    blocchi = []
    for s, neg in fisici.iterrows():
        sett = PESI_SETT.copy()
        sett[6] = DOMENICA[neg.tipo]
        if neg.tipo == "outlet":
            sett[5] = 1.8
        mu = neg._traffico * stag * sett[dow]
        apertura = (GIORNI - neg.data_apertura).days.values
        mu *= np.where(apertura < 0, 0, np.clip(0.6 + 0.4 * apertura / 180, 0.6, 1.0))
        mu *= ~cal.chiuso.values
        if neg.tipo == "centro":
            mu *= ~cal.ferragosto.values
        blocchi.append(mu)
    mu = np.array(blocchi)
    mu *= N_SCONTRINI_ANONIMI / mu.sum()
    conteggi = rng.poisson(mu)
    s_idx, d_idx = np.nonzero(conteggi)
    reps = conteggi[s_idx, d_idx]
    anonimi = pd.DataFrame(dict(_negozio=np.repeat(s_idx, reps), _giorno=np.repeat(d_idx, reps)))
    anonimi["_cliente"] = -1

    # --- Visite dei clienti con carta
    seg = nascosti._seg.values
    a = np.clip((clienti.data_iscrizione - INIZIO).dt.days.values, 0, None)
    b = np.clip((nascosti.data_abbandono - INIZIO).dt.days.values, None, N_GIORNI - 1)
    attivo = (a <= b) & (a < N_GIORNI)
    anni = np.where(attivo, (b - a + 1) / 365, 0)
    n_visite = rng.poisson(nascosti._visite.values * anni)
    # Chi si iscrive durante il periodo compra il giorno stesso
    iscr_nel_periodo = (clienti.data_iscrizione >= INIZIO).values & attivo
    cl_rep = np.repeat(np.arange(N_CLIENTI), n_visite)
    giorni_v = np.empty(len(cl_rep), dtype=int)
    pesi_base = stag * PESI_SETT[dow]
    pesi_seg = {0: pesi_base, 1: pesi_base * np.where(cal.saldi, 2.2, 1.0),
                2: pesi_base * np.where(cal.saldi, 0.6, 1.0), 3: pesi_base * np.where(cal.mese == 12, 1.6, 1.0),
                4: pesi_base}
    seg_rep = seg[cl_rep]
    for k, p in pesi_seg.items():
        m = seg_rep == k
        giorni_v[m] = campiona_giorni(rng, p, a[cl_rep[m]], b[cl_rep[m]])
    primo = np.flatnonzero(iscr_nel_periodo)
    cl_rep = np.concatenate([cl_rep, primo])
    giorni_v = np.concatenate([giorni_v, a[primo]])

    q_online = nascosti._quota_online.values[cl_rep]
    online = rng.random(len(cl_rep)) < q_online
    # Chi si è iscritto online fa online il primo acquisto
    online[-len(primo):] = clienti.canale_iscrizione.values[primo] != "negozio"
    rif = pd.Index(fisici.id_negozio).get_indexer(clienti.negozio_riferimento.values[cl_rep])
    altro = rng.random(len(cl_rep)) < 0.12
    neg_v = np.where(altro, rng.integers(0, len(fisici), len(cl_rep)), rif)
    # se l'altro negozio non era ancora aperto, si torna a quello di riferimento
    ap = ((fisici.data_apertura.values[neg_v] - INIZIO.to_datetime64()) / np.timedelta64(1, "D"))
    neg_v = np.where(ap > giorni_v, rif, neg_v)
    # nei giorni di chiusura si va il giorno dopo
    chiuso = cal.chiuso.values[giorni_v] & ~online
    giorni_v = np.where(chiuso, np.minimum(giorni_v + 1, N_GIORNI - 1), giorni_v)
    fedeli = pd.DataFrame(dict(_negozio=np.where(online, -1, neg_v), _giorno=giorni_v, _cliente=cl_rep))

    sc = pd.concat([anonimi, fedeli], ignore_index=True)
    sc = sc.sample(frac=1, random_state=SEME).reset_index(drop=True)
    sc["_online"] = sc._negozio < 0
    ore = np.empty(len(sc), dtype="timedelta64[ns]")
    ore[sc._online.values] = scegli_ora(rng, sc._online.sum(), True)
    ore[~sc._online.values] = scegli_ora(rng, (~sc._online).sum(), False)
    sc["data_ora"] = GIORNI.values[sc._giorno.values] + ore
    sc = sc.sort_values("data_ora", kind="stable").reset_index(drop=True)
    sc["id_scontrino"] = np.arange(1, len(sc) + 1)
    codici = np.append(fisici.id_negozio.values, "WEB")
    sc["id_negozio"] = codici[sc._negozio.values]  # -1 → ultimo elemento: WEB
    sc["id_cliente"] = np.where(sc._cliente >= 0, clienti.id_cliente.values[np.maximum(sc._cliente, 0)], None)
    sc["_seg"] = np.where(sc._cliente >= 0, seg[np.maximum(sc._cliente, 0)], -1)

    # Pagamento: i contanti calano nel tempo
    n = len(sc)
    anno = sc.data_ora.dt.year.values
    p_cont = np.select([anno == 2023, anno == 2024], [0.28, 0.24], 0.2)
    u = rng.random(n)
    pag_neg = np.select([u < p_cont, u < p_cont + 0.5, u < p_cont + 0.72], ["contanti", "carta", "bancomat"], "buono regalo")
    pag_web = rng.choice(["carta", "paypal", "contrassegno"], n, p=[0.7, 0.25, 0.05])
    sc["pagamento"] = np.where(sc._online, pag_web, pag_neg)
    sc.loc[rng.random(n) < 0.003, "pagamento"] = None
    return sc


def assegna_cassieri(rng, sc, cassieri):
    sc["id_cassiere"] = None
    giorno = sc._giorno.values
    for neg, grp in cassieri.groupby("id_negozio"):
        righe = np.flatnonzero(sc.id_negozio.values == neg)
        if len(righe) == 0:
            continue
        inizio = ((grp.data_assunzione - INIZIO).dt.days.values)[:, None]
        fine = ((grp.data_cessazione.fillna(FINE + pd.Timedelta(days=1)) - INIZIO).dt.days.values)[:, None]
        g = giorno[righe][None, :]
        attivi = (g >= inizio) & (g < fine)
        peso = np.where(grp.contratto.values == "part-time", 0.6, 1.0)[:, None] * attivi
        peso = peso + 1e-12  # nessun giorno senza cassa
        cum = np.cumsum(peso / peso.sum(0, keepdims=True), axis=0)
        scelta = (cum < rng.random(len(righe))[None, :]).sum(0)
        sc.loc[sc.index[righe], "id_cassiere"] = grp.id_cassiere.values[np.minimum(scelta, len(grp) - 1)]
    return sc


# ---------------------------------------------------------------------------
# Righe degli scontrini
# ---------------------------------------------------------------------------

def genera_righe(rng, sc, cal, negozi, articoli, varianti):
    n = len(sc)
    seg = sc._seg.values
    online = sc._online.values
    lam = np.where(online, 1.5, np.where(seg < 0, 1.0, 1.3))
    lam = np.where(seg == 4, 2.4, lam)
    n_righe = 1 + rng.poisson(lam * 1.0)
    r_sc = np.repeat(np.arange(n), n_righe)
    m = len(r_sc)
    giorno = sc._giorno.values[r_sc]
    corrente = cal.coll_corrente.values[giorno]
    saldi = cal.saldi.values[giorno]
    tipo_neg = negozi.set_index("id_negozio").tipo.reindex(sc.id_negozio.values).values[r_sc]
    outlet = tipo_neg == "outlet"

    # Da quale collezione si compra
    u = rng.random(m)
    coll = np.where(saldi, np.select([u < 0.55, u < 0.75], [corrente, corrente - 1], -1),
                    np.select([u < 0.65, u < 0.75], [corrente, corrente - 1], -1))
    u2 = rng.random(m)
    coll_outlet = np.select([u2 < 0.4, u2 < 0.7], [np.maximum(corrente - 2, 0), np.maximum(corrente - 3, 0)], -1)
    coll = np.where(outlet, coll_outlet, coll)  # -1 = continuativo

    # Preferenze: i segmenti classico e grandi clienti preferiscono la linea premium
    pref = np.isin(seg[r_sc], [2, 4]).astype(int)
    # Ai saldi restano soprattutto i modelli che si sono venduti meno: la popolarità conta meno
    in_saldi = (saldi & (coll >= corrente - 1) & (coll >= 0)).astype(int)
    idx_coll = np.where(articoli.collezione == CONTINUATIVO, -1,
                        articoli.collezione.map({c: i for i, c in enumerate(COLLEZIONI)}).fillna(-1)).astype(int)
    premium = (articoli.linea == "premium").values
    pop = articoli._pop.values
    modello = np.empty(m, dtype=int)
    for c in np.unique(coll):
        cand = np.flatnonzero(idx_coll == c)
        for p in (0, 1):
            for sl in (0, 1):
                sel = np.flatnonzero((coll == c) & (pref == p) & (in_saldi == sl))
                if len(sel) == 0:
                    continue
                w = pop[cand] ** (0.3 if sl else 1.0) * np.where(premium[cand], 3.0 if p else 0.7, 1.0)
                modello[sel] = rng.choice(cand, len(sel), p=w / w.sum())

    # Variante (colore e taglia) dentro il modello
    quota = varianti._quota.values
    idx_m = varianti._idx_modello.values
    G = idx_m + varianti.groupby("_idx_modello")._quota.cumsum().values / varianti.groupby("_idx_modello")._quota.transform("sum").values
    variante = np.searchsorted(G, modello + rng.random(m) * 0.999999, side="right")
    variante = np.minimum(variante, len(varianti) - 1)

    righe = pd.DataFrame(dict(_sc=r_sc, _modello=modello, _variante=variante))

    # Doppia taglia negli ordini online: si prende la stessa cosa in due taglie
    prima = np.r_[True, r_sc[1:] != r_sc[:-1]]
    doppie = prima & online[r_sc] & (rng.random(m) < 0.12)
    cand = np.flatnonzero(doppie)
    vicina = cand.copy()
    v = variante[cand]
    su = np.minimum(v + 1, len(varianti) - 1)
    giu = np.maximum(v - 1, 0)
    stesso_su = (idx_m[su] == idx_m[v]) & (varianti.colore.values[su] == varianti.colore.values[v])
    stesso_giu = (idx_m[giu] == idx_m[v]) & (varianti.colore.values[giu] == varianti.colore.values[v])
    nuova = np.where(stesso_su, su, np.where(stesso_giu, giu, -1))
    ok = nuova >= 0
    extra = pd.DataFrame(dict(_sc=r_sc[cand[ok]], _modello=modello[cand[ok]], _variante=nuova[ok]))
    extra["_doppia_taglia"] = True
    righe["_doppia_taglia"] = False
    righe.loc[cand[ok], "_doppia_taglia"] = True
    righe = pd.concat([righe, extra], ignore_index=True).sort_values("_sc", kind="stable").reset_index(drop=True)
    return righe


def prezzi_e_sconti(rng, righe, sc, cal, negozi, articoli):
    m = len(righe)
    r_sc = righe._sc.values
    giorno = sc._giorno.values[r_sc]
    saldi = cal.saldi.values[giorno]
    gsaldi = cal.giorno_saldi.values[giorno]
    corrente = cal.coll_corrente.values[giorno]
    tipo_neg = negozi.set_index("id_negozio").tipo.reindex(sc.id_negozio.values).values[r_sc]
    mod = righe._modello.values
    listino = articoli.prezzo_listino.values[mod]
    coll = articoli.collezione.values[mod]
    idx_coll = pd.Series(coll).map({c: i for i, c in enumerate(COLLEZIONI)}).fillna(-99).values.astype(int)
    continuativo = idx_coll == -99
    fedele = sc.id_cliente.notna().values[r_sc]

    sconto = np.zeros(m)
    in_saldo = saldi & ~continuativo & (idx_coll >= corrente - 1)
    livello = articoli._sconto_saldi.values[mod] + np.where(gsaldi > 21, 10, 0)
    sconto = np.where(in_saldo, np.minimum(livello, 60), sconto)
    sconto = np.where(saldi & continuativo & articoli._promo_continuativo.values[mod], 20, sconto)
    outlet = tipo_neg == "outlet"
    sconto = np.where(outlet & ~continuativo, np.where(saldi, 50, 40), sconto)
    sconto = np.where(outlet & continuativo, 20, sconto)
    # Fine stagione fuori saldi: la collezione precedente resta in negozio a prezzo pieno
    sconto = np.where((sconto == 0) & cal.black_friday.values[giorno], 20, sconto)
    sconto = np.where((sconto == 0) & fedele & cal.settimana_fedelta.values[giorno], 15, sconto)

    categoria = articoli.categoria.values[mod]
    quantita = np.where(rng.random(m) < np.where(np.isin(categoria, ["t-shirt", "accessori"]), 0.12, 0.04), 2, 1)
    righe["sconto_pct"] = sconto.astype(int)
    righe["prezzo_listino"] = listino
    righe["prezzo_unitario"] = np.round(listino * (1 - sconto / 100), 2)
    righe["quantita"] = quantita
    return righe


# ---------------------------------------------------------------------------
# Rotture di stock: vendite che non sono avvenute
# ---------------------------------------------------------------------------

def rotture_di_stock(rng, righe, sc, cal, articoli):
    fisici = [f"N{i + 1:02d}" for i in range(len(ELENCO_NEGOZI))]
    eventi = []
    coll_modelli = articoli.collezione.map({c: i for i, c in enumerate(COLLEZIONI)}).values
    for neg in fisici:
        n_ev = rng.poisson(90)
        inizio = rng.integers(0, N_GIORNI - 30, n_ev)
        durata = rng.integers(10, 31, n_ev)
        for g, d in zip(inizio, durata):
            corr = cal.coll_corrente.values[g]
            cand = np.flatnonzero(coll_modelli == corr)
            w = articoli._pop.values[cand]
            mod = rng.choice(cand, p=w / w.sum())
            eventi.append((neg, mod, g, g + d))
    ev = pd.DataFrame(eventi, columns=["id_negozio", "_modello", "_da", "_a"])
    tmp = pd.DataFrame(dict(_riga=np.arange(len(righe)), id_negozio=sc.id_negozio.values[righe._sc.values],
                            _modello=righe._modello.values, _giorno=sc._giorno.values[righe._sc.values]))
    unione = tmp.merge(ev, on=["id_negozio", "_modello"])
    perse = unione[(unione._giorno >= unione._da) & (unione._giorno <= unione._a)]._riga.unique()
    ev["id_modello"] = articoli.id_modello.values[ev._modello]
    ev["data_inizio"] = GIORNI.values[ev._da]
    ev["data_fine"] = GIORNI.values[np.minimum(ev._a, N_GIORNI - 1)]
    return np.setdiff1d(np.arange(len(righe)), perse), ev[["id_negozio", "id_modello", "data_inizio", "data_fine"]], len(perse)


# ---------------------------------------------------------------------------
# Ordini online
# ---------------------------------------------------------------------------

def genera_ordini(rng, sc, righe, clienti, nascosti, cal):
    on = sc[sc._online].copy()
    n = len(on)
    regione = clienti.set_index("id_cliente").citta.reindex(on.id_cliente.values).map(
        lambda c: CITTA.get(c, ("?",))[0] if isinstance(c, str) else None).values
    sud = np.isin(regione, ["Sicilia", "Sardegna", "Calabria", "Puglia", "Campania"])
    picco = cal.black_friday.values[on._giorno.values] | (cal.mese.values[on._giorno.values] == 12)
    consegna = rng.choice(["domicilio", "ritiro in negozio", "locker"], n, p=[0.72, 0.18, 0.10])
    base = np.select([consegna == "domicilio", consegna == "locker"], [2.0, 2.5], 3.5)
    giorni = np.round(base + rng.gamma(1.5, 0.8, n) + sud * 1.2 + picco * 1.5).astype(float)
    eta = 2025 - clienti.set_index("id_cliente").anno_nascita.reindex(on.id_cliente.values).astype(float).values
    disp = np.where(rng.random(n) < np.where(eta < 35, 0.75, 0.45), "app", np.where(rng.random(n) < 0.5, "smartphone", "computer"))
    prima_volta = ~on.duplicated("id_cliente").values
    totale = righe.assign(_imp=righe.prezzo_unitario * righe.quantita).groupby("_sc")._imp.sum()
    tot = totale.reindex(on.index).fillna(0).values
    promo = np.where(prima_volta & (rng.random(n) < 0.6), "BENVENUTO10",
                     np.where(cal.black_friday.values[on._giorno.values], "BF20", None))
    ordini = pd.DataFrame(dict(id_ordine=[f"W{i + 1:07d}" for i in range(n)], id_scontrino=on.id_scontrino.values,
                               id_cliente=on.id_cliente.values, data_ordine=on.data_ora.values, dispositivo=disp,
                               metodo_consegna=consegna,
                               negozio_ritiro=np.where(consegna == "ritiro in negozio",
                                                       clienti.set_index("id_cliente").negozio_riferimento.reindex(on.id_cliente.values).values, None),
                               giorni_consegna=giorni, codice_promo=promo,
                               costo_spedizione=np.where((tot >= 49) | (consegna == "ritiro in negozio"), 0.0, 4.9),
                               primo_ordine=prima_volta))
    ordini["_sc"] = on.index.values
    return ordini


# ---------------------------------------------------------------------------
# Resi e motivi scritti a mano
# ---------------------------------------------------------------------------

MOTIVI = {
    "taglia piccola": ["taglia troppo piccola", "veste piccolo", "è stretto", "troppo stretta sui fianchi",
                       "piccolo di una taglia", "TG PICCOLA", "non mi entra", "stretto in vita"],
    "taglia grande": ["taglia troppo grande", "veste grande", "troppo largo", "TG GRANDE", "è abbondante",
                      "largo sulle spalle"],
    "colore": ["colore diverso dalla foto", "il colore non è quello del sito", "colore più scuro", "non mi piace il colore"],
    "difetto": ["difetto di fabbrica", "cucitura scucita", "si è rotta la zip", "tessuto rovinato", "macchia sul tessuto",
                "DIFETTOSO", "bottone mancante", "si è sfilato dopo un lavaggio"],
    "ripensamento": ["non mi piace", "ho cambiato idea", "non mi convince", "non mi sta bene", "ripensamento"],
    "regalo": ["regalo non gradito", "era un regalo", "regalo doppio", "cambio regalo"],
    "doppia taglia": ["ho preso due taglie", "tengo l'altra taglia", "ordinate due taglie, rendo questa"],
    "ritardo": ["arrivato in ritardo", "consegna troppo lenta", "non serviva più, arrivato tardi"],
    "danneggiato": ["arrivato danneggiato", "pacco rovinato", "confezione aperta"],
}


def con_refusi(rng, testi):
    """Aggiunge errori di battitura e variazioni di maiuscole, come in un testo scritto di fretta."""
    out = []
    for t in testi:
        if not isinstance(t, str):
            out.append(None)
            continue
        if rng.random() < 0.13 and len(t) > 4:
            i = int(rng.integers(1, len(t) - 2))
            op = rng.integers(3)
            t = t[:i] + t[i + 1] + t[i] + t[i + 2:] if op == 0 else (t[:i] + t[i + 1:] if op == 1 else t[:i] + t[i] + t[i:])
        r = rng.random()
        t = t.upper() if r < 0.1 else (t.capitalize() if r < 0.4 else t)
        if rng.random() < 0.05:
            t = t + "."
        out.append(t)
    return out


def scegli_motivo(rng, online, veste_piccolo, qualita_scarsa, doppia, ritardo):
    n = len(online)
    cat = np.empty(n, dtype=object)
    for i in range(n):
        p = {"taglia piccola": 0.2 + 0.5 * veste_piccolo[i], "taglia grande": 0.15, "colore": 0.06 + 0.06 * online[i],
             "difetto": 0.05 + 0.45 * qualita_scarsa[i], "ripensamento": 0.3, "regalo": 0.08,
             "doppia taglia": 1.5 * doppia[i], "ritardo": 0.5 * ritardo[i], "danneggiato": 0.02 * online[i]}
        k = list(p)
        w = np.array(list(p.values()))
        cat[i] = k[rng.choice(len(k), p=w / w.sum())]
    testo = [MOTIVI[c][rng.integers(len(MOTIVI[c]))] for c in cat]
    return cat, testo


def genera_resi(rng, righe, sc, ordini, articoli, cassieri, clienti):
    m = len(righe)
    r_sc = righe._sc.values
    online = sc._online.values[r_sc]
    mod = righe._modello.values
    ord_idx = pd.Series(np.arange(len(ordini)), index=ordini._sc.values)
    o = ord_idx.reindex(r_sc).values
    giorni_cons = np.where(online, ordini.giorni_consegna.values[np.nan_to_num(o, nan=0).astype(int)], 0)
    ritardo = online & (giorni_cons > 5)
    primo = np.where(online, ordini.primo_ordine.values[np.nan_to_num(o, nan=0).astype(int)], False)
    seg = sc._seg.values[r_sc]
    base = np.where(online, 0.085, 0.026)
    p = base * articoli._mult_reso.values[mod] * np.where(ritardo, 1.5, 1.0) * np.where(primo, 1.2, 1.0)
    p *= np.where(seg == 0, 1.3, np.where(seg == 2, 0.8, 1.0))
    p *= np.where(righe.sconto_pct.values >= 40, 0.7, 1.0)
    doppia = righe._doppia_taglia.values
    p = np.where(doppia, 0.5, p)
    reso = rng.random(m) < np.clip(p, 0, 0.95)
    sel = np.flatnonzero(reso)

    data_acq = sc.data_ora.values[r_sc[sel]]
    ritardo_reso = np.where(online[sel], 5 + rng.geometric(0.15, len(sel)), rng.geometric(0.12, len(sel)))
    ritardo_reso = np.minimum(ritardo_reso, 30)
    giorno_reso = (pd.to_datetime(data_acq).normalize() + pd.to_timedelta(ritardo_reso, "D"))
    entro = giorno_reso <= FINE
    sel, giorno_reso = sel[entro], giorno_reso[entro]

    neg_acq = sc.id_negozio.values[r_sc[sel]]
    rif = clienti.set_index("id_cliente").negozio_riferimento.reindex(sc.id_cliente.values[r_sc[sel]]).values
    neg_reso = np.where(online[sel], np.where(rng.random(len(sel)) < 0.4, rif, "WEB"), neg_acq)
    neg_reso = np.where(pd.isna(neg_reso), "WEB", neg_reso)
    ora = scegli_ora(rng, len(sel), False)

    cat, testo = scegli_motivo(rng, online[sel], articoli._veste_piccolo.values[mod[sel]],
                               articoli._qualita_scarsa.values[mod[sel]], doppia[sel], ritardo[sel])
    pag = sc.pagamento.values[r_sc[sel]]
    metodo = np.where(pag == "contanti", "contanti", np.where(pag == "buono regalo", "buono", "carta"))
    metodo = np.where(np.isin(cat, ["regalo"]) & (rng.random(len(sel)) < 0.7), "buono", metodo)

    resi = pd.DataFrame(dict(_riga=sel, data_ora=giorno_reso.values + ora.values, id_negozio=neg_reso,
                             importo_rimborsato=np.round(righe.prezzo_unitario.values[sel] * righe.quantita.values[sel], 2),
                             metodo_rimborso=metodo, motivo=testo, _motivo_cat=cat, _frode=False))

    # Resi senza scontrino, legittimi: si rimborsano con un buono
    n_senza = int(len(resi) * 0.03)
    idx = rng.choice(len(resi), n_senza, replace=False)
    resi.loc[idx, "_riga"] = -1
    resi.loc[idx, "metodo_rimborso"] = "buono"
    resi.loc[idx[: n_senza // 2], "metodo_rimborso"] = "contanti"  # qualche cassiere onesto rimborsa comunque in contanti
    return resi


def frodi(rng, sc, righe, resi, cassieri, articoli, varianti):
    """Due tipi di frode interna: resi fittizi e sconti manuali agli amici."""
    infedeli = cassieri[cassieri._infedele]
    finti = []
    for c in infedeli.itertuples():
        inizio = max(c.data_assunzione, INIZIO)
        fine = c.data_cessazione if pd.notna(c.data_cessazione) else FINE
        mesi = max((fine - inizio).days / 30, 0)
        k = rng.poisson(1.6 * mesi)
        giorni = inizio + pd.to_timedelta(rng.integers(0, max((fine - inizio).days, 1), k), "D")
        u = rng.random(k)
        ore = np.where(u < 0.5, 19, np.where(u < 0.7, 9, rng.integers(9, 20, k)))
        ts = giorni.values + pd.to_timedelta(ore * 3600 + rng.integers(0, 3600, k), "s").values
        # Riga di origine: spesso nessuna, a volte uno scontrino anonimo pagato in contanti di almeno un mese prima
        cand = np.flatnonzero((sc.id_negozio.values[righe._sc.values] == c.id_negozio)
                              & sc.id_cliente.isna().values[righe._sc.values]
                              & (sc.pagamento.values[righe._sc.values] == "contanti"))
        riga = np.full(k, -1)
        usa = rng.random(k) < 0.5
        if len(cand):
            scelte = rng.choice(cand, k)
            vecchie = sc.data_ora.values[righe._sc.values[scelte]] < ts - np.timedelta64(30, "D")
            riga = np.where(usa & vecchie, scelte, -1)
        mod = rng.choice(len(articoli), k)
        importo = np.where(riga >= 0, righe.prezzo_unitario.values[np.maximum(riga, 0)], articoli.prezzo_listino.values[mod])
        motivo = [None if rng.random() < 0.4 else ["non piace", "taglia", "cambio", "reso"][rng.integers(4)] for _ in range(k)]
        finti.append(pd.DataFrame(dict(_riga=riga, data_ora=ts, id_negozio=c.id_negozio, importo_rimborsato=importo,
                                       metodo_rimborso="contanti", motivo=motivo, _motivo_cat="frode",
                                       _frode=True, id_cassiere=c.id_cassiere, _mod_finto=mod)))
    finti = pd.concat(finti, ignore_index=True)

    # Sconti manuali: gli infedeli fanno grossi sconti a scontrini anonimi (amici e parenti)
    sc["sconto_manuale_pct"] = 0
    anon = sc.id_cliente.isna().values & ~sc._online.values
    infedele = sc.id_cassiere.isin(infedeli.id_cassiere).values
    amici = anon & infedele & (rng.random(len(sc)) < 0.03)
    sc.loc[amici, "sconto_manuale_pct"] = rng.choice([20, 30, 40, 50], amici.sum(), p=[0.3, 0.3, 0.25, 0.15])
    onesti = ~sc._online.values & (rng.random(len(sc)) < 0.003)
    sc.loc[onesti, "sconto_manuale_pct"] = rng.choice([5, 10, 15, 20, 30], onesti.sum(),
                                                       p=[0.3, 0.3, 0.2, 0.12, 0.08])  # capo danneggiato, ecc.
    return finti, np.flatnonzero(amici)


# ---------------------------------------------------------------------------
# Programma principale
# ---------------------------------------------------------------------------

def salva(df, cartella, nome, formato):
    cartella.mkdir(parents=True, exist_ok=True)
    if formato == "parquet":
        df.to_parquet(cartella / f"{nome}.parquet", index=False, compression="zstd")
    else:
        df.to_csv(cartella / f"{nome}.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description="Genera i dati sintetici della catena Ordito.")
    ap.add_argument("--uscita", default=str(Path(__file__).resolve().parent.parent / "dati"))
    ap.add_argument("--formato", choices=["parquet", "csv"], default="parquet")
    ap.add_argument("--seme", type=int, default=SEME)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seme)
    uscita = Path(args.uscita)
    t0 = time.time()

    def passo(msg):
        print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    cal = calendario()
    negozi = genera_negozi(rng)
    passo("negozi")
    articoli, varianti = genera_articoli(rng)
    passo(f"articoli: {len(articoli)} modelli, {len(varianti)} varianti")
    clienti, nascosti = genera_clienti(rng, negozi)
    passo(f"clienti: {len(clienti)}")
    cassieri = genera_cassieri(rng, negozi)
    passo(f"cassieri: {len(cassieri)}")

    sc = genera_scontrini(rng, cal, negozi, clienti, nascosti)
    sc = assegna_cassieri(rng, sc, cassieri)
    passo(f"scontrini (prima delle rotture di stock): {len(sc)}")
    righe = genera_righe(rng, sc, cal, negozi, articoli, varianti)
    righe = prezzi_e_sconti(rng, righe, sc, cal, negozi, articoli)
    tenute, rotture, n_perse = rotture_di_stock(rng, righe, sc, cal, articoli)
    righe = righe.iloc[tenute].reset_index(drop=True)
    passo(f"righe: {len(righe)} (vendite perse per rottura di stock: {n_perse})")
    # Gli scontrini rimasti senza righe non ci sono mai stati: il cliente è uscito a mani vuote
    vivi = np.unique(righe._sc.values)
    mappa = np.full(len(sc), -1)
    mappa[vivi] = np.arange(len(vivi))
    sc = sc.iloc[vivi].reset_index(drop=True)
    righe["_sc"] = mappa[righe._sc.values]
    sc["id_scontrino"] = np.arange(1, len(sc) + 1)

    # Acquisti aziendali per divise: pochi scontrini con quantità enormi (outlier veri)
    grandi = rng.choice(np.flatnonzero(~sc._online.values & sc.id_cliente.isna().values), 25, replace=False)
    tshirt = np.flatnonzero((articoli.categoria == "t-shirt").values & (articoli.collezione == CONTINUATIVO).values)
    for g in grandi:
        i = np.flatnonzero(righe._sc.values == g)[0]
        mod = rng.choice(tshirt)
        righe.loc[i, ["_modello", "quantita", "sconto_pct"]] = [mod, int(rng.integers(20, 61)), 0]
        righe.loc[i, "_variante"] = int(np.flatnonzero(varianti._idx_modello.values == mod)[0])
        righe.loc[i, ["prezzo_listino", "prezzo_unitario"]] = articoli.prezzo_listino.values[mod]

    ordini = genera_ordini(rng, sc, righe, clienti, nascosti, cal)
    resi = genera_resi(rng, righe, sc, ordini, articoli, cassieri, clienti)
    finti, amici = frodi(rng, sc, righe, resi, cassieri, articoli, varianti)
    passo(f"ordini online: {len(ordini)}, resi veri: {len(resi)}, resi fittizi: {len(finti)}, sconti agli amici: {len(amici)}")

    # --- Composizione delle tabelle finali
    righe["id_riga"] = np.arange(1, len(righe) + 1)
    righe["id_scontrino"] = sc.id_scontrino.values[righe._sc.values]
    righe["sku"] = varianti.sku.values[righe._variante.values]
    righe["id_modello"] = articoli.id_modello.values[righe._modello.values]

    # Cassiere dei resi: un cassiere del negozio in servizio quel giorno
    resi = pd.concat([resi, finti], ignore_index=True)
    resi["_giorno"] = (pd.to_datetime(resi.data_ora).dt.normalize() - INIZIO).dt.days
    mancante = resi.id_cassiere.isna() & (resi.id_negozio != "WEB")
    tmp = assegna_cassieri(rng, resi.loc[mancante, ["id_negozio", "_giorno"]].copy(), cassieri)
    resi.loc[mancante, "id_cassiere"] = tmp.id_cassiere.values
    resi = resi.sort_values("data_ora", kind="stable").reset_index(drop=True)
    resi["id_reso"] = [f"R{i + 1:07d}" for i in range(len(resi))]
    con_riga = resi._riga.values >= 0
    resi["id_riga_origine"] = pd.array(np.where(con_riga, righe.id_riga.values[np.maximum(resi._riga.values, 0)], 0), dtype="Int64")
    resi.loc[~con_riga, "id_riga_origine"] = pd.NA
    sku_finto = varianti.groupby("_idx_modello").sku.first()
    resi["sku"] = np.where(con_riga, righe.sku.values[np.maximum(resi._riga.values, 0)],
                           sku_finto.reindex(resi._mod_finto.fillna(0).astype(int)).values)
    # Resi senza scontrino legittimi: articolo a caso
    leg = ~con_riga & ~resi._frode.values
    resi.loc[leg, "sku"] = varianti.sku.values[rng.integers(0, len(varianti), leg.sum())]
    resi.loc[leg, "importo_rimborsato"] = articoli.prezzo_listino.values[varianti._idx_modello.values[
        pd.Index(varianti.sku).get_indexer(resi.loc[leg, "sku"])]]
    resi["motivo"] = con_refusi(rng, [None if (rng.random() < 0.06) else t for t in resi.motivo])

    # Verifiche dell'ufficio antifrode: controllano soprattutto i resi sospetti
    p_ver = 0.04 + 0.3 * ~con_riga + 0.06 * (resi.metodo_rimborso == "contanti").values
    verificato = rng.random(len(resi)) < p_ver
    resi["esito_verifica"] = np.where(verificato, np.where(resi._frode, "frode", "regolare"), None)

    # Totali degli scontrini
    imp = righe.prezzo_unitario * righe.quantita
    lordo = (righe.prezzo_listino * righe.quantita).groupby(righe._sc).sum()
    netto = imp.groupby(righe._sc).sum()
    sc["n_articoli"] = righe.quantita.groupby(righe._sc).sum().reindex(sc.index).values
    sc["totale_listino"] = lordo.reindex(sc.index).round(2).values
    sc["totale"] = (netto.reindex(sc.index) * (1 - sc.sconto_manuale_pct / 100)).round(2).values
    sc["canale"] = np.where(sc._online, "online", "negozio")

    # Ordini: totale e reso
    ordini["totale"] = sc.totale.values[ordini._sc.values]
    ordini["n_articoli"] = sc.n_articoli.values[ordini._sc.values]
    resi_online = set(righe.id_scontrino.values[resi._riga.values[(resi._riga.values >= 0)]])
    ordini["reso"] = ordini.id_scontrino.isin(resi_online)
    ordini.loc[rng.random(len(ordini)) < 0.03, "giorni_consegna"] = np.nan

    # Errori di battitura nei prezzi: la virgola spostata (il totale dello scontrino è quello vero)
    typo = rng.random(len(righe)) < 0.00005
    righe.loc[typo, "prezzo_unitario"] = righe.loc[typo, "prezzo_unitario"] * 10

    # --- Salvataggio
    T = {
        "negozi": negozi.drop(columns=["_traffico"]),
        "articoli": articoli[["id_modello", "nome", "categoria", "genere", "collezione", "linea", "materiale",
                              "vestibilita", "colore_principale", "prezzo_listino", "costo_acquisto"]],
        "varianti": varianti[["sku", "id_modello", "colore", "taglia"]],
        "clienti": clienti,
        "cassieri": cassieri.drop(columns=["_infedele"]),
        "scontrini": sc[["id_scontrino", "data_ora", "id_negozio", "canale", "id_cassiere", "id_cliente",
                         "pagamento", "n_articoli", "totale_listino", "sconto_manuale_pct", "totale"]],
        "righe_scontrino": righe[["id_riga", "id_scontrino", "sku", "id_modello", "quantita", "prezzo_listino",
                                  "sconto_pct", "prezzo_unitario"]],
        "resi": resi[["id_reso", "data_ora", "id_negozio", "id_cassiere", "id_riga_origine", "sku",
                      "importo_rimborsato", "metodo_rimborso", "motivo", "esito_verifica"]],
        "ordini_online": ordini[["id_ordine", "id_scontrino", "id_cliente", "data_ordine", "dispositivo",
                                 "metodo_consegna", "negozio_ritiro", "giorni_consegna", "codice_promo",
                                 "costo_spedizione", "n_articoli", "totale", "primo_ordine", "reso"]],
    }
    for nome, df in T.items():
        salva(df, uscita, nome, args.formato)
        passo(f"salvato {nome}: {len(df):,} righe")

    verita = uscita / "verita"
    salva(nascosti[["id_cliente", "segmento", "data_abbandono"]], verita, "segmenti_clienti", args.formato)
    salva(cassieri.loc[cassieri._infedele, ["id_cassiere", "id_negozio"]], verita, "cassieri_infedeli", args.formato)
    fr = pd.concat([resi.loc[resi._frode, ["id_reso"]].assign(tipo="reso fittizio", id_scontrino=pd.NA),
                    pd.DataFrame(dict(id_reso=pd.NA, tipo="sconto manuale agli amici",
                                      id_scontrino=sc.id_scontrino.values[amici]))],
                   ignore_index=True)
    salva(fr, verita, "frodi", args.formato)
    salva(rotture, verita, "rotture_di_stock", args.formato)
    salva(articoli[["id_modello"]].assign(popolarita=articoli._pop.round(4), veste_piccolo=articoli._veste_piccolo,
                                          qualita_scarsa=articoli._qualita_scarsa), verita, "propensioni_articoli", args.formato)
    salva(resi[["id_reso"]].assign(motivo_vero=resi._motivo_cat), verita, "motivi_resi", args.formato)
    passo("fatto")


if __name__ == "__main__":
    main()
