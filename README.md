# machine-learning-teoria-pratica

Repository con codice ed esercizi del libro *Machine Learning. Teoria, matematica e pratica degli algoritmi* (con Python e scikit-learn).

## Struttura

| Cartella | Contenuto |
| --- | --- |
| [`dati/`](dati/LEGGIMI.md) | I dati di Ordito, la catena di abbigliamento inventata che fa da filo conduttore al libro |
| [`script/`](script/) | Lo script che genera i dati (`genera_dati_ordito.py`) |
| [`soluzioni/`](soluzioni/) | I notebook con le soluzioni degli esercizi, uno per capitolo dal 2 in poi; si aprono in Google Colab |
| [`ordito.py`](ordito.py) | Le funzioni comuni a più capitoli, come `carica` e `tabella_clienti`: si scarica nel notebook con `wget` e si importa |

## Rigenerare i dati

```bash
pip install numpy pandas pyarrow
python script/genera_dati_ordito.py
```

Lo script impiega circa 20 secondi e usa un seme fisso: i dati ottenuti sono identici a quelli del libro.

## Licenza

Codice e dati sono rilasciati con licenza [MIT](LICENSE).
