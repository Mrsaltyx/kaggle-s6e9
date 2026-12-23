# Données

Les données de la compétition ne sont pas versionnées (trop volumineuses, licence Kaggle).

Télécharger depuis https://www.kaggle.com/competitions/playground-series-s6e9/data
et placer ici :

- `train.csv` (~43 Mo)
- `test.csv` (~18 Mo)
- `sample_submission.csv`

Via l'API Kaggle :

```bash
kaggle competitions download -c playground-series-s6e9 -p data/
unzip -o data/playground-series-s6e9.zip -d data/
```

Les notebooks s'exécutent sur Kaggle (chemins `/kaggle/input/...`) ;
le script `src/v3_src.py` accepte aussi `./data` comme répertoire local.
