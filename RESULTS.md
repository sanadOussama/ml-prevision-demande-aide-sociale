# Résultats

Évaluation sur 300 communes synthétiques de test, jamais vues pendant l'entraînement.

| Indicateur | Valeur |
|---|---:|
| Exactitude | **74,7 %** |
| Précision | **77,6 %** |
| Rappel | **61,5 %** |

Matrice de confusion :

|  | Prédit : demande élevée | Prédit : demande faible |
|---|---:|---:|
| Réel : demande élevée | 83 | 52 |
| Réel : demande faible | 24 | 141 |

## Interprétation

Variables les plus influentes, par coefficient normalisé :

1. revenu médian : effet négatif ;
2. taux de chômage : effet positif ;
3. taux de scolarisation : effet négatif ;
4. part des personnes âgées : effet positif ;
5. distance aux services : effet positif.

La population a peu d'effet dans ce jeu synthétique : ce sont surtout les conditions sociales qui comptent.

## Limites

- données entièrement synthétiques ;
- modèle volontairement simple et explicable ;
- avant tout usage réel, il faudrait des données officielles, une validation externe et une analyse d'équité entre territoires.
