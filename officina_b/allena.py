"""Allena i modelli delle previsioni settimanali e li salva con la loro scheda."""
import argparse

import pandas as pd

from previsioni import allena, salva

parser = argparse.ArgumentParser(description="Allena i modelli delle vendite settimanali per categoria.")
parser.add_argument("--fino-al", required=True, help="il lunedì da cui il modello sarà usato (AAAA-MM-GG)")
parser.add_argument("--vendite", default="vendite_settimanali.parquet")
parser.add_argument("--cartella", default="modelli")
args = parser.parse_args()

vendite = pd.read_parquet(args.vendite)
modelli, scheda = allena(vendite, pd.Timestamp(args.fino_al))
salva(modelli, scheda, args.cartella)
print(f"modello {scheda['versione']}: dati dal {scheda['dati_dal']} al {scheda['dati_al']}, {scheda['righe']} righe")
