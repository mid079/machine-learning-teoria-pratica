# Officina B — Dal notebook al negozio

Gli script della messa in produzione del modello delle vendite settimanali per categoria.

- `previsioni.py`: il modulo con le funzioni comuni (serie settimanale, feature, controlli, allenamento, salvataggio, previsione).
- `allena.py`: allena gli otto modelli (da 1 a 8 settimane avanti) e li salva in `modelli/` con la loro scheda JSON.
- `prevedi.py`: il lavoro del lunedì; controlla i dati, prevede, scrive il file delle previsioni e aggiorna il registro.

Uso, dalla cartella che contiene `vendite_settimanali.parquet`:

```
python allena.py --fino-al 2025-01-06
python prevedi.py --lunedi 2025-03-03
```

Il file `vendite_settimanali.parquet` si crea con la funzione `vendite_settimanali` del modulo, come nell'officina.
