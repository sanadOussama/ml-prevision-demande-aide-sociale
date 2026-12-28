# Prévision de la demande d'aide sociale

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-R%C3%A9gression%20logistique-FF6F00)
![Tests](https://github.com/sanadOussama/ml-prevision-demande-aide-sociale/actions/workflows/tests.yml/badge.svg)
![Licence](https://img.shields.io/badge/Licence-MIT-2E7D32)

Projet de machine learning simple et explicable, pensé pour un ingénieur statisticien.

**Résultat : 74,7 % d'exactitude** sur le jeu de test synthétique. Détails et interprétation dans [RESULTS.md](RESULTS.md).

## Question

Peut-on prévoir si une commune aura une **demande élevée d'aide sociale** à partir de quelques indicateurs ?

Indicateurs utilisés :

- population ;
- taux de chômage ;
- revenu médian ;
- distance moyenne aux services ;
- taux de scolarisation ;
- part des personnes âgées.

## Important

Les données sont **synthétiques** : elles sont générées par le programme pour apprendre et tester la méthode. Elles ne représentent aucune commune réelle et ne doivent pas servir à prendre une décision réelle.

## Méthode

Le projet implémente une **régression logistique** en Python pur, sans bibliothèque externe :

1. génération de 1 200 communes fictives ;
2. séparation entraînement / test ;
3. normalisation des variables ;
4. entraînement par descente de gradient ;
5. évaluation : exactitude, précision, rappel et matrice de confusion ;
6. interprétation des coefficients pour comprendre les variables importantes.

## Lancer le projet

```bash
python3 src/train.py
python3 src/predict.py
python3 -m unittest discover -s tests
```

Aucune installation n'est nécessaire : Python 3.10 ou plus suffit.

## Structure

```text
src/
  data.py       génération des données synthétiques
  model.py      régression logistique
  train.py      entraînement et évaluation
  predict.py    exemple de prédiction
tests/
  test_model.py tests automatiques
```

## Idées pour aller plus loin

- remplacer les données synthétiques par des données officielles anonymisées ;
- comparer avec un arbre de décision et une forêt aléatoire ;
- ajouter une validation croisée ;
- créer un tableau de bord pour visualiser les communes à risque ;
- étudier l'équité du modèle entre zones urbaines et rurales.
