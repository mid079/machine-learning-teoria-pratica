# Machine Learning. Teoria, matematica e pratica degli algoritmi

Il repository del libro *Machine Learning. Teoria, matematica e pratica degli algoritmi* (con Python e scikit-learn), di Michele di Nuzzo.

Il libro segue un'azienda inventata, **Ordito**, una catena italiana di abbigliamento con 40 negozi e un sito online. Ogni capitolo parte da una domanda dell'azienda, spiega la matematica con un esempio svolto a mano, scrive l'algoritmo da zero con NumPy e poi lo usa con scikit-learn, sui dati di Ordito. Qui trovate tutto quello che serve per rifare gli esempi e gli esercizi: il codice dei capitoli, i dati, le funzioni comuni, le soluzioni, gli script dell'Officina B e le figure.

## Struttura

| Cartella o file | Contenuto |
| --- | --- |
| [`dati/`](dati/LEGGIMI.md) | I dati di Ordito, sintetici, in formato Parquet, con la descrizione di ogni tabella |
| [`ordito.py`](ordito.py) | Le funzioni comuni a più capitoli, come `carica` e `tabella_clienti`: si scarica nel notebook con `wget` e si importa |
| [`capitoli/`](capitoli/) | Un notebook per capitolo e per Officina con tutto il codice del testo, nell'ordine del libro, già eseguito |
| [`soluzioni/`](soluzioni/) | Un notebook per capitolo con le soluzioni degli esercizi, dal capitolo 2 in poi e per le due Officine |
| [`officina_b/`](officina_b/LEGGIMI.md) | Gli script della messa in produzione dell'Officina B: `previsioni.py`, `allena.py`, `prevedi.py` |
| [`laboratori/qr/`](laboratori/qr/) | I QR code dei laboratori interattivi |
| [`figure/`](figure/) | Tutte le figure del libro, una cartella per capitolo: i grafici prodotti dal codice e le illustrazioni |
| [`script/`](script/) | Lo script che genera i dati (`genera_dati_ordito.py`) |
| [`requirements.txt`](requirements.txt) | Le librerie Python necessarie per lavorare in locale |

## I capitoli

| | Capitolo | Codice del capitolo | Soluzioni |
| --- | --- | --- | --- |
| 1 | Che cos'è il machine learning | [capitolo_01.ipynb](capitoli/capitolo_01.ipynb) | nell'appendice del libro |
| 2 | Gli strumenti | [capitolo_02.ipynb](capitoli/capitolo_02.ipynb) | [capitolo_02.ipynb](soluzioni/capitolo_02.ipynb) |
| 3 | Un progetto dall'inizio alla fine | [capitolo_03.ipynb](capitoli/capitolo_03.ipynb) | [capitolo_03.ipynb](soluzioni/capitolo_03.ipynb) |
| 4 | La regressione lineare | [capitolo_04.ipynb](capitoli/capitolo_04.ipynb) | [capitolo_04.ipynb](soluzioni/capitolo_04.ipynb) |
| 5 | La regressione logistica | [capitolo_05.ipynb](capitoli/capitolo_05.ipynb) | [capitolo_05.ipynb](soluzioni/capitolo_05.ipynb) |
| 6 | I vicini e le parole: KNN e Naive Bayes | [capitolo_06.ipynb](capitoli/capitolo_06.ipynb) | [capitolo_06.ipynb](soluzioni/capitolo_06.ipynb) |
| 7 | Gli alberi di decisione | [capitolo_07.ipynb](capitoli/capitolo_07.ipynb) | [capitolo_07.ipynb](soluzioni/capitolo_07.ipynb) |
| 8 | I metodi ensemble | [capitolo_08.ipynb](capitoli/capitolo_08.ipynb) | [capitolo_08.ipynb](soluzioni/capitolo_08.ipynb) |
| 9 | Le Support Vector Machine | [capitolo_09.ipynb](capitoli/capitolo_09.ipynb) | [capitolo_09.ipynb](soluzioni/capitolo_09.ipynb) |
| A | Officina A — Fuori da Ordito | [officina_a.ipynb](capitoli/officina_a.ipynb) | [officina_a.ipynb](soluzioni/officina_a.ipynb) |
| 10 | Capire i modelli | [capitolo_10.ipynb](capitoli/capitolo_10.ipynb) | [capitolo_10.ipynb](soluzioni/capitolo_10.ipynb) |
| 11 | La riduzione della dimensionalità | [capitolo_11.ipynb](capitoli/capitolo_11.ipynb) | [capitolo_11.ipynb](soluzioni/capitolo_11.ipynb) |
| 12 | Il clustering | [capitolo_12.ipynb](capitoli/capitolo_12.ipynb) | [capitolo_12.ipynb](soluzioni/capitolo_12.ipynb) |
| 13 | Le anomalie | [capitolo_13.ipynb](capitoli/capitolo_13.ipynb) | [capitolo_13.ipynb](soluzioni/capitolo_13.ipynb) |
| 14 | Le serie temporali | [capitolo_14.ipynb](capitoli/capitolo_14.ipynb) | [capitolo_14.ipynb](soluzioni/capitolo_14.ipynb) |
| B | Officina B — Dal notebook al negozio | [officina_b.ipynb](capitoli/officina_b.ipynb) | [officina_b.ipynb](soluzioni/officina_b.ipynb) |
| 15 | L'apprendimento semi-supervisionato | [capitolo_15.ipynb](capitoli/capitolo_15.ipynb) | [capitolo_15.ipynb](soluzioni/capitolo_15.ipynb) |
| 16 | Le reti neurali | [capitolo_16.ipynb](capitoli/capitolo_16.ipynb) | [capitolo_16.ipynb](soluzioni/capitolo_16.ipynb) |

Gli esercizi del capitolo 1 sono di ragionamento, senza codice: le soluzioni sono solo nell'appendice del libro.

## Come usare i notebook

I notebook di [`capitoli/`](capitoli/) contengono il codice del testo, cella per cella, con i titoli dei paragrafi e le didascalie delle figure; le spiegazioni sono nel libro. Vanno eseguiti dall'alto in basso, perché ogni cella usa le variabili delle precedenti. Sono salvati già eseguiti: su GitHub si leggono con i risultati e i grafici, gli stessi stampati nel libro (cambiano solo i tempi di calcolo, che dipendono dalla macchina).

Il modo più semplice per eseguirli è Google Colab, che non richiede installazioni. Ogni notebook dei capitoli ha in testa il pulsante «Open in Colab». Per aprire un notebook delle soluzioni basta sostituire, nel suo indirizzo, `github.com` con `colab.research.google.com/github`. Per esempio:

```
https://colab.research.google.com/github/mid079/machine-learning-teoria-pratica/blob/main/soluzioni/capitolo_05.ipynb
```

Ogni notebook scarica da solo, con `wget`, i dati e `ordito.py` da questo repository. Funziona quindi anche in Jupyter, con una connessione a internet e il comando `wget` disponibile.

Per lavorare in locale servono Python 3.10 o successivo, Jupyter e queste librerie:

```bash
pip install -r requirements.txt
```

`shap` serve solo nel capitolo 10, `imbalanced-learn` solo nel capitolo 5.

Il codice è verificato con scikit-learn 1.9 e richiede almeno la versione 1.8: con le versioni precedenti alcune istruzioni si comportano in modo diverso. Su Colab la versione si controlla con `import sklearn; print(sklearn.__version__)` e, se serve, si aggiorna con `!pip install -U scikit-learn`, riavviando poi la sessione.

## I laboratori

Ogni capitolo ha un laboratorio interattivo, da usare nel browser, nella serie «Dentro Ordito» del sito dell'autore: [micheledinuzzo.it/ml](https://micheledinuzzo.it/ml). Nel libro, alla fine di ogni capitolo, un riquadro con un QR code porta al laboratorio corrispondente. Ogni laboratorio ha un articolo con tre esperimenti e lo stesso esperimento in Python.

| | Capitolo | Laboratorio | Indirizzo | QR |
| --- | --- | --- | --- | --- |
| 1 | Che cos'è il machine learning | La retta dei cinque negozi | [micheledinuzzo.it/ml/01](https://micheledinuzzo.it/ml/01) | [ml-01.png](laboratori/qr/ml-01.png) |
| 2 | Gli strumenti | Un negozio simulato | [micheledinuzzo.it/ml/02](https://micheledinuzzo.it/ml/02) | [ml-02.png](laboratori/qr/ml-02.png) |
| 3 | Un progetto dall'inizio alla fine | Dove si nasconde la fuga | [micheledinuzzo.it/ml/03](https://micheledinuzzo.it/ml/03) | [ml-03.png](laboratori/qr/ml-03.png) |
| 4 | La regressione lineare | La valle dei cinque negozi | [micheledinuzzo.it/ml/04](https://micheledinuzzo.it/ml/04) | [ml-04.png](laboratori/qr/ml-04.png) |
| 5 | La regressione logistica | La soglia | [micheledinuzzo.it/ml/05](https://micheledinuzzo.it/ml/05) | [ml-05.png](laboratori/qr/ml-05.png) |
| 6 | I vicini e le parole: KNN e Naive Bayes | Perché l'ha reso? | [micheledinuzzo.it/ml/06](https://micheledinuzzo.it/ml/06) | [ml-06.png](laboratori/qr/ml-06.png) |
| 7 | Gli alberi di decisione | Costruisci un albero | [micheledinuzzo.it/ml/07](https://micheledinuzzo.it/ml/07) | [ml-07.png](laboratori/qr/ml-07.png) |
| 8 | I metodi ensemble | Boosting passo per passo | [micheledinuzzo.it/ml/08](https://micheledinuzzo.it/ml/08) | [ml-08.png](laboratori/qr/ml-08.png) |
| 9 | Le Support Vector Machine | Il margine | [micheledinuzzo.it/ml/09](https://micheledinuzzo.it/ml/09) | [ml-09.png](laboratori/qr/ml-09.png) |
| A | Officina A — Fuori da Ordito | Il prezzo è il luogo | [micheledinuzzo.it/ml/a](https://micheledinuzzo.it/ml/a) | [ml-a.png](laboratori/qr/ml-a.png) |
| 10 | Capire i modelli | Shapley a mano | [micheledinuzzo.it/ml/10](https://micheledinuzzo.it/ml/10) | [ml-10.png](laboratori/qr/ml-10.png) |
| 11 | La riduzione della dimensionalità | Ruota la nuvola | [micheledinuzzo.it/ml/11](https://micheledinuzzo.it/ml/11) | [ml-11.png](laboratori/qr/ml-11.png) |
| 12 | Il clustering | Gruppi e zone dense | [micheledinuzzo.it/ml/12](https://micheledinuzzo.it/ml/12) | [ml-12.png](laboratori/qr/ml-12.png) |
| 13 | Le anomalie | Isolare un punto | [micheledinuzzo.it/ml/13](https://micheledinuzzo.it/ml/13) | [ml-13.png](laboratori/qr/ml-13.png) |
| 14 | Le serie temporali | Previsioni ingenue | [micheledinuzzo.it/ml/14](https://micheledinuzzo.it/ml/14) | [ml-14.png](laboratori/qr/ml-14.png) |
| B | Officina B — Dal notebook al negozio | Un anno in produzione | [micheledinuzzo.it/ml/b](https://micheledinuzzo.it/ml/b) | [ml-b.png](laboratori/qr/ml-b.png) |
| 15 | L'apprendimento semi-supervisionato | La macchia d'inchiostro | [micheledinuzzo.it/ml/15](https://micheledinuzzo.it/ml/15) | [ml-15.png](laboratori/qr/ml-15.png) |
| 16 | Le reti neurali | Retropropagazione | [micheledinuzzo.it/ml/16](https://micheledinuzzo.it/ml/16) | [ml-16.png](laboratori/qr/ml-16.png) |

La cartella [`laboratori/qr/`](laboratori/qr/) contiene i QR code ad alta risoluzione, per l'impaginazione.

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
