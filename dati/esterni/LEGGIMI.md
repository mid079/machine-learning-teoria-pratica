# Dataset esterni

Questi dati non vengono da Ordito: sono i dataset classici usati nell'Officina A, «Fuori da Ordito». Sono copiati qui perché il libro funzioni anche se le fonti originali cambiano indirizzo.

## california_housing.csv

I valori delle case in California dal censimento del 1990: una riga per ogni gruppo di isolati (*block group*), 20.640 righe.

- Fonte originale: R. Kelley Pace e Ronald Barry, «Sparse Spatial Autoregressions», *Statistics & Probability Letters*, 33 (1997), pp. 291–297, distribuito dall'archivio StatLib della Carnegie Mellon University.
- Questa versione, con la colonna `ocean_proximity` e alcuni valori mancanti in `total_bedrooms`, è quella pubblicata da Aurélien Géron nel repository [handson-ml2](https://github.com/ageron/handson-ml2), con licenza Apache 2.0.

Colonne: `longitude`, `latitude`, `housing_median_age`, `total_rooms`, `total_bedrooms`, `population`, `households`, `median_income` (in decine di migliaia di dollari), `median_house_value` (in dollari, troncato a 500.001), `ocean_proximity`.

## adult.csv

Il reddito di 48.842 adulti statunitensi dal censimento del 1994. Il target è `income`: `>50K` se il reddito annuo supera i 50.000 dollari.

- Fonte: Barry Becker e Ronny Kohavi, *Adult*, UCI Machine Learning Repository, 1996, https://doi.org/10.24432/C5XW20.
- Licenza: Creative Commons Attribution 4.0 International (CC BY 4.0).
- Il file unisce le parti di addestramento e di prova originali; i valori mancanti sono indicati con `?`. Abbiamo aggiunto la riga con i nomi delle colonne.

Colonne: `age`, `workclass`, `fnlwgt`, `education`, `education_num`, `marital_status`, `occupation`, `relationship`, `race`, `sex`, `capital_gain`, `capital_loss`, `hours_per_week`, `native_country`, `income`.

## Iris e Wine

Non sono in questa cartella perché scikit-learn li contiene già: si caricano con `sklearn.datasets.load_iris()` e `load_wine()`. Entrambi vengono dall'UCI Machine Learning Repository (licenza CC BY 4.0).
