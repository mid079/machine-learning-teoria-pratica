# I dati di Ordito

Ordito è una catena italiana di abbigliamento e moda **inventata**: 40 negozi in 28 città e un sito di vendita online. I dati coprono tre anni, dal 1° gennaio 2023 al 31 dicembre 2025, e accompagnano tutti i capitoli del libro.

Tutti i dati sono sintetici. Li genera lo script [`script/genera_dati_ordito.py`](../script/genera_dati_ordito.py) con un seme fisso, quindi rieseguendolo si ottengono sempre gli stessi numeri del libro. Nomi, clienti e fatti sono inventati. I dati delle città (popolazione, reddito) sono indicativi.

## Come caricarli

Su Colab o in locale, con pandas:

```python
import pandas as pd

URL = "https://raw.githubusercontent.com/mid079/machine-learning-teoria-pratica/main/dati/"
scontrini = pd.read_parquet(URL + "scontrini.parquet")
```

I file sono in formato Parquet, più leggero e veloce del CSV. Chi preferisce il CSV può rigenerare i dati con `python script/genera_dati_ordito.py --formato csv`.

## Le tabelle

| Tabella | Righe | Una riga è… | Chiave |
| --- | ---: | --- | --- |
| `negozi` | 41 | un negozio (più il sito, con codice `WEB`) | `id_negozio` |
| `articoli` | 2.000 | un modello | `id_modello` |
| `varianti` | 27.501 | un modello in un colore e una taglia | `sku` |
| `clienti` | 60.000 | un titolare della carta fedeltà | `id_cliente` |
| `cassieri` | 400 | un addetto alla cassa | `id_cassiere` |
| `scontrini` | 1.563.992 | un acquisto, in negozio o online | `id_scontrino` |
| `righe_scontrino` | 3.586.584 | un articolo di uno scontrino | `id_riga` |
| `resi` | 195.916 | un reso con rimborso | `id_reso` |
| `ordini_online` | 322.453 | un ordine dal sito o dall'app | `id_ordine` |

Collegamenti principali:

- `scontrini.id_negozio` → `negozi`; `scontrini.id_cliente` → `clienti` (vuoto se il cliente non ha la carta); `scontrini.id_cassiere` → `cassieri` (vuoto online)
- `righe_scontrino.id_scontrino` → `scontrini`; `righe_scontrino.sku` → `varianti`; `righe_scontrino.id_modello` → `articoli`
- `resi.id_riga_origine` → `righe_scontrino` (vuoto se il reso è senza scontrino)
- `ordini_online.id_scontrino` → `scontrini`

## Le colonne

**negozi**: `citta`, `regione`, `tipo` (centro, centro commerciale, outlet, online), `mq`, `parcheggio`, `data_apertura`, `popolazione_comune_migliaia`, `indice_reddito_area`. Quattro negozi aprono durante il periodo.

**articoli**: `nome`, `categoria`, `genere`, `collezione` (PE = primavera-estate, AI = autunno-inverno, CONT = continuativo, sempre in vendita), `linea` (base o premium), `materiale`, `vestibilita`, `colore_principale`, `prezzo_listino` (€, IVA inclusa), `costo_acquisto` (€, IVA esclusa).

**varianti**: `colore`, `taglia`.

**clienti**: `genere`, `anno_nascita`, `citta`, `negozio_riferimento`, `data_iscrizione`, `canale_iscrizione`, `app` (ha installato l'app), `consenso_marketing`.

**cassieri**: `id_negozio`, `data_assunzione`, `data_cessazione`, `contratto`, `turno_prevalente`.

**scontrini**: `data_ora`, `id_negozio`, `canale`, `id_cassiere`, `id_cliente`, `pagamento`, `n_articoli`, `totale_listino` (a prezzo pieno), `sconto_manuale_pct` (sconto applicato a mano dal cassiere), `totale` (pagato).

**righe_scontrino**: `sku`, `id_modello`, `quantita`, `prezzo_listino`, `sconto_pct` (saldi, outlet, promozioni), `prezzo_unitario`.

**resi**: `data_ora`, `id_negozio` (dove è stato fatto il reso; `WEB` se spedito indietro), `id_cassiere`, `id_riga_origine`, `sku`, `importo_rimborsato`, `metodo_rimborso`, `motivo` (scritto a mano, con errori), `esito_verifica` (frode, regolare, oppure vuoto se nessuno ha controllato).

**ordini_online**: `id_cliente`, `data_ordine`, `dispositivo`, `metodo_consegna`, `negozio_ritiro`, `giorni_consegna`, `codice_promo`, `costo_spedizione`, `n_articoli`, `totale`, `primo_ordine`, `reso` (almeno un articolo reso).

## I difetti, messi apposta

I dati veri non sono mai puliti, e questi nemmeno. Contengono:

- valori mancanti (anno di nascita, genere, materiale, giorni di consegna, motivo del reso, metodo di pagamento, i metri quadri di un negozio);
- valori segnaposto (clienti nati nel «1900»);
- errori di battitura nei motivi dei resi e qualche prezzo con la virgola spostata;
- outlier veri, come gli acquisti aziendali di decine di magliette per le divise;
- mancanze strutturali: scarpe e accessori non hanno `vestibilita`, il sito non ha metri quadri, gli scontrini online non hanno cassiere;
- saldi, Black Friday, settimane fedeltà, chiusure festive, rotture di stock;
- una piccola quota di **frodi interne**. Solo una parte è stata scoperta da chi le ha verificate.

## La cartella `verita`

Contiene ciò che nella realtà nessuno conosce: il segmento nascosto di ogni cliente e la data in cui smette di comprare, le frodi vere, i cassieri infedeli, le rotture di stock, la popolarità e i difetti nascosti degli articoli, il motivo vero di ogni reso.

Serve a controllare il proprio lavoro alla fine degli esercizi. **Non apritela prima.**
