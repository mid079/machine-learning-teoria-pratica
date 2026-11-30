"""Il lavoro del lunedì: controlla i dati, prevede le prossime 8 settimane, aggiorna il registro."""
import argparse
import sys
from pathlib import Path

import pandas as pd

from previsioni import carica_ultimo, controlla, prevedi

parser = argparse.ArgumentParser(description="Previsioni del lunedì per categoria.")
parser.add_argument("--lunedi", required=True, help="il lunedì di oggi (AAAA-MM-GG)")
parser.add_argument("--vendite", default="vendite_settimanali.parquet")
parser.add_argument("--modelli", default="modelli")
parser.add_argument("--uscita", default="previsioni")
args = parser.parse_args()

lunedi = pd.Timestamp(args.lunedi)
vendite = pd.read_parquet(args.vendite)
storia = vendite[vendite.index < lunedi]
modelli, scheda = carica_ultimo(args.modelli, lunedi)

errori, avvisi = controlla(storia, scheda["categorie"], lunedi)
for a in avvisi:
    print("AVVISO:", a)
if errori:
    for e in errori:
        print("ERRORE:", e)
    sys.exit(1)                        # nessuna previsione: meglio nessuna che una sbagliata

p = prevedi(modelli, scheda, vendite, lunedi)
uscita = Path(args.uscita)
uscita.mkdir(exist_ok=True)
p.to_csv(uscita / f"previsioni_{lunedi.date()}.csv", index=False)          # il file per la pianificazione
registro = uscita / "registro.csv"
p.to_csv(registro, mode="a", header=not registro.exists(), index=False)    # la memoria di tutte le previsioni
print(f"{len(p)} previsioni scritte con il modello {scheda['versione']}")
