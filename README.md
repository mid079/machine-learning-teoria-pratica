# Machine Learning. Teoria, matematica e pratica degli algoritmi

Il repository del libro *Machine Learning. Teoria, matematica e pratica degli algoritmi* (con Python e scikit-learn), di Michele di Nuzzo.

Il libro segue un'azienda inventata, **Ordito**, una catena italiana di abbigliamento con 40 negozi e un sito online. Ogni capitolo parte da una domanda dell'azienda, spiega la matematica con un esempio svolto a mano, scrive l'algoritmo da zero con NumPy e poi lo usa con scikit-learn, sui dati di Ordito. Qui trovate tutto quello che serve per rifare gli esempi e gli esercizi: i dati, le funzioni comuni, le soluzioni, gli script dell'Officina B e le figure.

## Struttura

| Cartella o file | Contenuto |
| --- | --- |
| [`dati/`](dati/LEGGIMI.md) | I dati di Ordito, sintetici, in formato Parquet, con la descrizione di ogni tabella |
| [`ordito.py`](ordito.py) | Le funzioni comuni a più capitoli, come `carica` e `tabella_clienti`: si scarica nel notebook con `wget` e si importa |
| [`soluzioni/`](soluzioni/) | Un notebook per capitolo con le soluzioni degli esercizi, dal capitolo 2 in poi e per le due Officine |
| [`officina_b/`](officina_b/LEGGIMI.md) | Gli script della messa in produzione dell'Officina B: `previsioni.py`, `allena.py`, `prevedi.py` |
| [`figure/`](figure/) | Tutte le figure del libro, una cartella per capitolo: i grafici prodotti dal codice e le illustrazioni |
| [`script/`](script/) | Lo script che genera i dati (`genera_dati_ordito.py`) |

## I capitoli

| | Capitolo | Soluzioni |
| --- | --- | --- |
| 1 | Che cos'è il machine learning | nell'appendice del libro |
| 2 | Gli strumenti | [capitolo_02.ipynb](soluzioni/capitolo_02.ipynb) |
| 3 | Un progetto dall'inizio alla fine | [capitolo_03.ipynb](soluzioni/capitolo_03.ipynb) |
| 4 | La regressione lineare | [capitolo_04.ipynb](soluzioni/capitolo_04.ipynb) |
| 5 | La regressione logistica | [capitolo_05.ipynb](soluzioni/capitolo_05.ipynb) |
| 6 | I vicini e le parole: KNN e Naive Bayes | [capitolo_06.ipynb](soluzioni/capitolo_06.ipynb) |
| 7 | Gli alberi di decisione | [capitolo_07.ipynb](soluzioni/capitolo_07.ipynb) |
| 8 | I metodi ensemble | [capitolo_08.ipynb](soluzioni/capitolo_08.ipynb) |
| 9 | Le Support Vector Machine | [capitolo_09.ipynb](soluzioni/capitolo_09.ipynb) |
| A | Officina A — Fuori da Ordito | [officina_a.ipynb](soluzioni/officina_a.ipynb) |
| 10 | Capire i modelli | [capitolo_10.ipynb](soluzioni/capitolo_10.ipynb) |
| 11 | La riduzione della dimensionalità | [capitolo_11.ipynb](soluzioni/capitolo_11.ipynb) |
| 12 | Il clustering | [capitolo_12.ipynb](soluzioni/capitolo_12.ipynb) |
| 13 | Le anomalie | [capitolo_13.ipynb](soluzioni/capitolo_13.ipynb) |
| 14 | Le serie temporali | [capitolo_14.ipynb](soluzioni/capitolo_14.ipynb) |
| B | Officina B — Dal notebook al negozio | [officina_b.ipynb](soluzioni/officina_b.ipynb) |
| 15 | L'apprendimento semi-supervisionato | [capitolo_15.ipynb](soluzioni/capitolo_15.ipynb) |
| 16 | Le reti neurali | [capitolo_16.ipynb](soluzioni/capitolo_16.ipynb) |

Gli esercizi del capitolo 1 sono di ragionamento, senza codice: le soluzioni sono solo nell'appendice del libro.

## Come usare i notebook

Il modo più semplice è Google Colab, che non richiede installazioni. Per aprire un notebook delle soluzioni basta sostituire, nel suo indirizzo, `github.com` con `colab.research.google.com/github`. Per esempio:

```
https://colab.research.google.com/github/mid079/machine-learning-teoria-pratica/blob/main/soluzioni/capitolo_05.ipynb
```

Ogni notebook scarica da solo, con `wget`, i dati e `ordito.py` da questo repository. Funziona quindi anche in Jupyter, con una connessione a internet e il comando `wget` disponibile.

Per lavorare in locale servono Python 3.10 o successivo, Jupyter e queste librerie:

```bash
pip install numpy pandas pyarrow matplotlib scikit-learn
pip install shap imbalanced-learn   # usate solo nei capitoli 10 e 5
```

## Le figure

La cartella [`figure/`](figure/) contiene le figure del libro, con il nome `figura_<capitolo>_<numero>.png`, per esempio `figure/capitolo_04/figura_4_2.png`. I grafici sono prodotti dal codice del capitolo, che li precede nel testo: eseguendolo si ottiene la stessa immagine. Ci sono anche gli schemi e le illustrazioni.

## Rigenerare i dati

```bash
pip install numpy pandas pyarrow
python script/genera_dati_ordito.py
```

Lo script impiega circa 20 secondi e usa un seme fisso: i dati ottenuti sono identici a quelli del libro.

## Licenza

Codice, dati e figure sono rilasciati con licenza [MIT](LICENSE).
