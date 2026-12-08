# AutoKeras sur MNIST

Projet compagnon de l’article de Philippe Bouaziz [Top AutoML open-source tools to automate your deep learning applications](https://medium.com/data-science/top-automl-open-source-tools-to-automate-your-deep-learning-applications-7e66ef5df96c). Il reprend le volet de classification d’images du [notebook AutoKeras d’origine](https://github.com/yeonathan/Best_AutoML_Tools_2021/blob/main/image_classification_auto_keras.ipynb). L’[exemple AutoViML pour Telco](https://github.com/yeonathan/Best_AutoML_Tools_2021/blob/main/Churn_prediction_AutoViML.ipynb) est disponible à la racine du dépôt.

## Protocole

1. Télécharger et vérifier le [dataset MNIST](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz). Les images 28 × 28 sont converties en un canal et mises à l’échelle entre 0 et 1.
2. Tirer un échantillon stratifié de 6 000 images parmi les 60 000 images officielles d’entraînement. En réserver 1 200 à la validation.
3. Entraîner un réseau dense de référence et lancer trois essais AutoKeras sur un espace convolutionnel limité à 16, 24 ou 32 filtres par couche, avec trois époques par essai. Le budget CPU fixe Adam à un taux d’apprentissage de 0,001 dans les essais. AutoKeras sélectionne une configuration selon l’exactitude de validation.
4. Évaluer les deux modèles sur les 10 000 images du test officiel, exporter le modèle AutoKeras et vérifier son rechargement pour prédire un chiffre.

## Résultats

| Modèle | Exactitude de test | F1 macro | Paramètres |
|---|---:|---:|---:|
| Réseau dense | 90.57 % | 0.9045 | 50,890 |
| AutoKeras | 94.43 % | 0.9442 | 15,194 |

[Notebook Jupyter avec les sorties](mnist_autokeras.ipynb) · [Indicateurs et configurations d’essai](resultats/indicateurs.json) · [Matrice de confusion CSV](resultats/matrice_confusion.csv) · [Extrait des prédictions CSV](resultats/predictions_extrait.csv) · [Exemple d’inférence](resultats/inference.json)

![Exactitude des deux modèles sur MNIST et matrice de confusion d’AutoKeras](resultats/benchmark.png)

Ce benchmark compare deux approches à budget limité. La recherche AutoKeras entraîne plusieurs configurations. Les deux approches utilisent les mêmes partitions, avec un coût de calcul différent.

## Exécution

Depuis `automl-mnist/`, avec Python 3.11 ou 3.12 sur Linux.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python benchmark.py
python predire.py --indice 0
jupyter lab mnist_autokeras.ipynb
```

Le premier lancement met en cache le dataset vérifié par SHA-256. Le script régénère les résultats, `predictions.csv` et le modèle `autokeras.keras` dans `executions/`. Tu peux régler le budget avec `--echantillon`, `--epochs` et `--essais`. Pour une image personnelle, utilise `python predire.py --image chiffre.png` avec un chiffre clair centré sur fond sombre, ou ajoute `--inverser` si l’image est sur fond clair.
