# TP9 — Prévision de séries temporelles

Le but du TP est de prévoir la consommation électrique des 321 clients pour les 24 prochaines heures. On compare des baselines, quatre modèles entraînés et trois versions de Chronos-2 avec le même protocole temporel. On regarde la précision, les intervalles de prévision et le coût de calcul.

## Exercice 0 — Environnement

| Élément | Version / matériel |
|---|---|
| PyTorch | 2.14.1+cu130 |
| CUDA | 13.0 |
| Transformers | 5.20.2 |
| Chronos | 2.3.2 |
| GPU | NVIDIA L4 (23,7 Go) |

```text
Chronos-2-small : quantiles (1, 24, 3), MAE de la médiane 0.017 (amplitude 1), 539 ms sur CPU
```

La MAE de 0,017 est faible par rapport à l'amplitude de la sinusoïde (1). Le modèle parvient donc à prolonger correctement ce signal périodique.

## Exercice 1 — Exploration des données

On utilise 26 304 heures de consommation, de janvier 2012 à décembre 2014, pour 321 clients.

Source : Artur Trindade, ElectricityLoadDiagrams20112014,
UCI Machine Learning Repository, 2015.
DOI : 10.24432/C58C86, licence CC BY 4.0.

### Échelles

| Client | Consommation moyenne (kW) |
|---|---:|
| Plus petit | 2,46 |
| Médian | 147,5 |
| Plus gros | 50 133 |

![Consommation de trois clients](figs/clients.png)

Le rapport entre les deux extrêmes est d'environ 20 384. Une MAE globale en kW donnerait beaucoup plus de poids aux gros consommateurs, notamment au client MT_362. La MASE permet de mieux comparer des clients d'échelles différentes.

### Saisonnalité

![Semaine type](figs/semaine_type.png)

On observe surtout un cycle de 24 h : la consommation baisse la nuit et augmente en journée. Les jours ouvrés se ressemblent ; les pics sont un peu plus faibles le samedi et surtout le dimanche. On choisit donc m = 24 pour la baseline principale et pour l'échelle de la MASE. On teste aussi m = 168 pour tenir compte du cycle hebdomadaire.

### Changements d'heure

![Changements d'heure](figs/changement_heure.png)

À 1 h, la consommation normalisée chute à 0,19 le 31 mars 2013 et monte à 1,05 le 27 octobre 2013. Selon la [notice UCI](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014), le fichier conserve 96 quarts d'heure par jour : au printemps, l'heure manquante est remplie de zéros ; en automne, la consommation des deux heures répétées est regroupée.

Ce ne sont donc pas des mesures ordinaires d'une seule heure. Pour les corriger, il faudrait les timestamps avec le fuseau horaire portugais et, si possible, les mesures originales séparées. Sans ces informations, on peut signaler ou masquer les valeurs concernées plutôt que d'inventer une mesure.

### Zéros

Six clients ont plus de 10 % d'heures à zéro. Ces zéros peuvent correspondre à un arrêt de consommation ou à un compteur inactif. On observe par exemple un client dont la dernière valeur non nulle date du 23 septembre 2012.

Pour une série d'entraînement constante, le dénominateur de la MASE est nul. Le code ajoute un epsilon de 0,001 pour éviter la division par zéro, mais la métrique reste très sensible aux erreurs de prévision dans ce cas.

## Exercice 2 — Backtesting sans fuite

On utilise un contexte de L = 336 heures et un horizon H = 24 heures. Les origines sont à minuit. L'entraînement commence le 1er janvier 2012 pour chaque pli.

| Pli | Fin entraînement | Validation | Test |
|---|---|---|---|
| 1 | 09/03/2014 | 10/03 – 06/04 | 07/04 – 04/05 |
| 2 | 06/07/2014 | 07/07 – 03/08 | 04/08 – 31/08 |
| 3 | 02/11/2014 | 03/11 – 30/11 | 01/12 – 28/12 |

Dates inclusives, toutes en 2014.

| Pli | Heures d'entraînement | Fenêtres validation | Fenêtres test | SHA |
|---|---:|---:|---:|---|
| 1 | 19 176 | 8 988 | 8 988 | `079a44a0eed12fb4` |
| 2 | 22 032 | 8 988 | 8 988 | `7a9a691a76f9b503` |
| 3 | 24 888 | 8 988 | 8 988 | `50c49821067a0891` |

On a 28 × 321 = 8 988 fenêtres par bloc d'évaluation. Les 27 tests anti-fuite passent. Le SHA est conservé dans les prédictions afin de vérifier que tous les modèles sont évalués sur les mêmes fenêtres, dans le même ordre.

### Normalisation et fuite

La normalisation doit être calculée uniquement sur les données d'entraînement. Utiliser toute la série introduirait des informations du futur, comme l'arrêt de consommation d'un client en décembre 2014.

En production, seules les données passées sont disponibles. RevIN ne crée pas de fuite, car il utilise uniquement le contexte observé. Il peut aussi réduire l'effet d'une fuite de normalisation.

Les mesures du 7 avril peuvent être utilisées pour prévoir le 8 avril, puisqu'elles sont déjà connues.

On évite le découpage aléatoire, car les fenêtres se chevauchent et le modèle pourrait apprendre à partir de données futures. On conserve donc l'ordre chronologique.

## Exercice 3 — Baselines et métriques

On prévoit neuf quantiles, de 0,1 à 0,9, à partir des résidus de validation de chaque client.

| Modèle | Pli | MASE | CRPS (WQL) | Couverture 80 % |
|---|---:|---:|---:|---:|
| naive | 1 | 3.0573 | 0.2541 | 76.6 % |
| naive | 2 | 3.7418 | 0.2803 | 80.6 % |
| naive | 3 | 3.4188 | 0.2339 | 70.7 % |
| snaive24 | 1 | 0.9191 | 0.0639 | 77.8 % |
| snaive24 | 2 | 0.9923 | 0.0590 | 82.1 % |
| snaive24 | 3 | 1.2648 | 0.0891 | 75.3 % |
| snaive168 | 1 | 1.1015 | 0.0905 | 73.0 % |
| snaive168 | 2 | 1.2998 | 0.0784 | 79.2 % |
| snaive168 | 3 | 1.1633 | 0.0768 | 76.5 % |

Snaive24 est meilleur sur les plis 1 et 2, tandis que snaive168 gagne sur le pli 3. Snaive24 est sensible aux changements entre semaine et week-end, alors que snaive168 est sensible aux jours fériés et aux variations entre semaines.

La MASE de snaive24 n'est pas exactement égale à 1, car son échelle est calculée sur l'entraînement et son erreur sur le test. De plus, sa médiane est corrigée par les résidus de validation.

Une MASE de 0,8 correspond à une erreur inférieure de 20 % à l'erreur saisonnière de référence sur l'entraînement. La MASE donne le même poids aux clients, contrairement au WQL qui favorise le poids des grosses consommations.

La naïve simple est moins performante, car elle répète la dernière valeur sans prendre en compte le cycle journalier.

La couverture n'atteint pas toujours 80 %, car la distribution des résidus peut changer entre validation et test et leur estimation repose sur un nombre limité d'observations.

## Exercice 4 — Modèles entraînés

### Adaptation du LSTM du CI 4

| Élément | CI 4 | CI 9 |
|---|---|---|
| Entrée | Embedding d'un indice de caractère | Couche linéaire de 1 vers 64 |
| Sortie | Logits sur le vocabulaire à chaque pas | 24 × 9 quantiles à partir du dernier état |
| Perte | Entropie croisée | Pinball |
| Génération | Autorégressive, un caractère après l'autre | Directe, les 24 heures en une fois |

La prévision directe évite de réinjecter les prédictions et d'accumuler leurs erreurs au fil de l'horizon.

Nombre de paramètres du LSTM :

| Couche | Calcul | Paramètres |
|---|---|---:|
| Embedding linéaire | 1 × 64 + 64 | 128 |
| LSTM | 4 × 256 × 64 + 4 × 256 × 256 + 2 × 4 × 256 | 329 728 |
| Sortie | 256 × 216 + 216 | 55 512 |
| RevIN | gamma et beta | 2 |
| Total | | 385 370 |

On retrouve le nombre affiché par train.py.

### TCN

Avec deux convolutions de noyau 3 par bloc et sept dilatations (1, 2, 4, 8, 16, 32, 64), le champ réceptif vaut :

$$R = 1 + 2(3-1)(1+2+4+8+16+32+64) = 509.$$

Le contexte de 336 heures est donc couvert. Cinq blocs donnent 125 pas, six blocs donnent 253 pas. Il faut au minimum six blocs pour couvrir 168 heures.

### PatchTST

Avec P = 16 et S = 8 :

$$N = (336-16)/8+1 = 41.$$

Le nombre de tokens passe de 336 à 41. Le coût quadratique de l'attention est réduit d'un facteur d'environ $(336/41)^2 = 67,2$. Cela concerne l'attention, pas le temps total du modèle.

La plupart des paramètres sont dans la tête de sortie aplatie : (41 × 128) × 216 + 216 = 1 133 784 paramètres, sur 1 538 650 au total.

### Indépendance par canal

Pour le pli 1, on dispose de (19 176 − 336 − 24 + 1) × 321 = 6 040 257 fenêtres d'entraînement distinctes.

Un modèle commun apprend des motifs partagés entre les clients. En revanche, il ne prend pas directement en compte les corrélations entre leurs consommations.

### Résultats

Budget : 2 000 pas d'entraînement, batch de 256, graine 0. Pour chaque client, on calcule le scaler sur l'entraînement du pli, puis on applique RevIN sur le contexte. Le meilleur pas est sélectionné sur la perte de validation mesurée tous les 200 pas.

| Modèle | Pli | MASE | CRPS (WQL) | Couverture 80 % |
|---|---:|---:|---:|---:|
| dlinear | 1 | 0.8159 | 0.0604 | 77.6 % |
| dlinear | 2 | 0.8924 | 0.0568 | 78.4 % |
| dlinear | 3 | 1.0548 | 0.0727 | 75.7 % |
| lstm | 1 | 0.9630 | 0.0691 | 80.5 % |
| lstm | 2 | 1.0459 | 0.0645 | 74.5 % |
| lstm | 3 | 1.1786 | 0.0754 | 73.7 % |
| tcn | 1 | 0.8645 | 0.0636 | 80.4 % |
| tcn | 2 | 0.9412 | 0.0579 | 82.0 % |
| tcn | 3 | 1.0951 | 0.0726 | 74.5 % |
| patchtst | 1 | 0.7891 | 0.0572 | 78.6 % |
| patchtst | 2 | 0.8550 | 0.0509 | 74.8 % |
| patchtst | 3 | 0.9985 | 0.0658 | 78.8 % |

DLinear, TCN et PatchTST battent snaive24 en MASE sur les trois plis. Le LSTM ne la bat que sur le troisième. En moyenne, PatchTST est le meilleur modèle entraîné. DLinear reste intéressant : il est plus simple et obtient de meilleurs résultats moyens que le TCN et le LSTM.

![Perte de validation des quatre modèles sur le pli 1](figs/validation_pinball.png)

| Modèle | Meilleur pas pli 1 | Pli 2 | Pli 3 |
|---|---:|---:|---:|
| DLinear | 2000 | 1800 | 2000 |
| LSTM | 2000 | 2000 | 2000 |
| TCN | 2000 | 2000 | 2000 |
| PatchTST | 2000 | 1400 | 2000 |

Les courbes diminuent sur le pli 1. Le meilleur pas est le dernier dans 10 des 12 entraînements. Le budget permet d'obtenir des résultats, mais on ne peut pas affirmer que tous les modèles ont convergé.

### Expériences de fuite (pli 1)

| Configuration | MASE | CRPS (WQL) |
|---|---:|---:|
| Sans fuite (dlinear-ref) | 0,8164 | 0,0603 |
| Fuite du scaler | 0,8168 | 0,0604 |
| Fuite des fenêtres | 0,8131 | 0,0607 |

L'effet de la fuite du scaler est presque nul avec RevIN, ce qui correspond à l'effet attendu. La fuite des fenêtres améliore très légèrement la MASE mais pas le CRPS. DLinear a une capacité limitée et les fenêtres de test représentent une petite partie de l'ensemble des fenêtres possibles. Les deux semaines de contexte entraînent aussi beaucoup de recouvrement entre fenêtres.

Même si les chiffres changent peu, ces fuites ne sont pas acceptables : elles utilisent des informations indisponibles en production et faussent le protocole.

## Exercice 5 — Chronos-2 en zéro-shot

On donne aux trois modèles les mêmes 8 988 fenêtres de test par pli, avec un contexte de 336 heures, un horizon de 24 h et les mêmes neuf quantiles. Chronos-2 reçoit les données en kW et les normalise lui-même. Aucun réentraînement n'est effectué.

Limiter le contexte à 336 heures permet une comparaison à information égale. Cela ne mesure pas tout le potentiel de Chronos-2, qui peut exploiter un contexte plus long.

| Modèle | Pli | MASE | CRPS (WQL) | Couverture 80 % |
|---|---:|---:|---:|---:|
| chronos-2-small | 1 | 0.7313 | 0.0516 | 76.2 % |
| chronos-2-small | 2 | 0.7982 | 0.0490 | 76.0 % |
| chronos-2-small | 3 | 0.9868 | 0.0644 | 72.2 % |
| chronos-2 | 1 | 0.7160 | 0.0507 | 77.5 % |
| chronos-2 | 2 | 0.7578 | 0.0460 | 78.1 % |
| chronos-2 | 3 | 0.8781 | 0.0574 | 74.7 % |
| chronos-2-synth | 1 | 0.8022 | 0.0576 | 75.0 % |
| chronos-2-synth | 2 | 0.8412 | 0.0519 | 76.2 % |
| chronos-2-synth | 3 | 1.0106 | 0.0647 | 72.1 % |

Chronos-2 obtient les meilleures valeurs de MASE et de CRPS sur les trois plis. Les trois versions battent snaive24. Chronos-2-synth est proche de PatchTST en moyenne.

### Contamination

Dans la table 6 de l'article [Chronos-2 (Ansari et al., 2025)](https://arxiv.org/abs/2510.15821), Electricity apparaît avec 370 séries, aux fréquences 15 minutes, 1 heure, 1 jour et 1 semaine., Electricity apparaît avec 370 séries, aux fréquences 15 minutes, 1 heure, 1 jour et 1 semaine.

Il existe donc un risque de contamination pour Chronos-2 et Chronos-2-small. On ne peut pas considérer leurs scores comme une preuve de généralisation à des séries totalement inédites, ni déterminer à partir de cette table quelles fenêtres exactes ont été vues.

Chronos-2-synth, pré-entraîné uniquement sur des données synthétiques, obtient une MASE moyenne de 0,885 contre 0,784 pour Chronos-2. Il reste meilleur que la baseline saisonnière. Le pré-entraînement synthétique est donc utile même sans Electricity, mais l'écart de performance ne suffit pas à isoler l'effet de la contamination.

### Coût d'inférence

| Chronos-2-small, pli 1 | Temps / 1 000 fenêtres |
|---|---:|
| CPU | 3,5688 s |
| NVIDIA L4 | 1,2888 s |

Le GPU est environ 2,77 fois plus rapide sur ce pli. Sur les trois plis, Chronos-2-small prend en moyenne 0,7449 s pour 1 000 fenêtres sur GPU, et les deux grands modèles environ 1,19 s. Il n'y a pas de coût d'entraînement local, mais chaque prévision demande plus de calcul que pour les modèles entraînés dans le TP. Le tableau de synthèse détaille les coûts.

## Exercice 6 — Prévision probabiliste et synthèse

### Précision et calibration

Résultats moyens sur les trois plis. Les écarts-types sont calculés entre les plis. Le gain de MASE est calculé pli par pli par rapport à snaive24. Les configurations de fuite et le bonus sont exclus du classement principal.

| Modèle | Plis | MASE | Gain MASE / naïve saisonnière | CRPS (WQL) | Couverture 80 % | Largeur 80 % | Croisements |
|---|---|---|---|---|---|---|---|
| chronos-2 | 3 | 0.784 ± 0.069 | +25.4 % | 0.0514 ± 0.0047 | 76.7 % | 0.170 | 0.14 % |
| chronos-2-small | 3 | 0.839 ± 0.108 | +20.7 % | 0.0550 ± 0.0067 | 74.8 % | 0.174 | 0.11 % |
| patchtst | 3 | 0.881 ± 0.087 | +16.3 % | 0.0580 ± 0.0061 | 77.4 % | 0.201 | 4.24 % |
| chronos-2-synth | 3 | 0.885 ± 0.090 | +16.0 % | 0.0581 ± 0.0052 | 74.4 % | 0.193 | 0.13 % |
| dlinear | 3 | 0.921 ± 0.100 | +12.6 % | 0.0633 ± 0.0068 | 77.2 % | 0.290 | 9.08 % |
| tcn | 3 | 0.967 ± 0.096 | +8.2 % | 0.0647 ± 0.0061 | 79.0 % | 0.251 | 1.01 % |
| lstm | 3 | 1.062 ± 0.089 | -1.1 % | 0.0697 ± 0.0045 | 76.2 % | 0.258 | 2.71 % |
| snaive24 | 3 | 1.059 ± 0.149 | +0.0 % | 0.0707 ± 0.0132 | 78.4 % | 0.233 | 0.00 % |
| snaive168 | 3 | 1.188 ± 0.083 | -14.3 % | 0.0819 ± 0.0061 | 76.3 % | 0.304 | 0.00 % |
| naive | 3 | 3.406 ± 0.280 | -226.7 % | 0.2561 ± 0.0190 | 76.0 % | 0.925 | 0.00 % |

TCN est le mieux calibré avec une couverture de 79 %. Tous les modèles ont une couverture moyenne inférieure à 80 %. Chronos-2 propose des intervalles assez étroits tout en gardant une bonne couverture.
Les modèles sont légèrement trop confiants. À couverture comparable, Chronos-2 donne un intervalle plus étroit que DLinear et PatchTST.

### Croisements des quantiles

DLinear présente le plus de croisements (9,08 %), contrairement aux baselines qui n'en ont aucun.

Les modèles entraînés ne garantissent pas l'ordre des quantiles. Chronos-2 présente très peu de croisements, probablement grâce à son pré-entraînement.

Pour deux quantiles croisés, leur échange réduit la somme des pertes pinball de $(\beta-\alpha)(q_\alpha-q_\beta)$. Le tri ne peut donc pas augmenter la perte pinball totale.

### CRPS d'une prévision ponctuelle

Pour une prévision ponctuelle, tous les quantiles sont égaux à $\hat{y}$.

En posant $u=y-\hat{y}$ :

$$
CRPS =
\begin{cases}
2u\int_0^1\alpha\,d\alpha=u & u\geq0\\
-2u\int_0^1(1-\alpha)\,d\alpha=-u & u<0
\end{cases}
$$

On obtient donc :

$$CRPS=|y-\hat{y}|$$

Le CRPS correspond à l'erreur absolue pour une prévision ponctuelle. Il permet ainsi de comparer les prévisions ponctuelles et probabilistes.

### Comparaison d'une prévision

![Prévision du 15 décembre 2014](figs/prevision_2014-12-15_MT_297.png)

Les modèles suivent globalement la consommation réelle. Les intervalles varient selon l'heure, sauf pour snaive24 qui utilise les mêmes quantiles de résidus à chaque heure.

Sur cet exemple, snaive24 obtient le meilleur CRPS (4,7 kWh), suivi de Chronos-2 (4,8 kWh). Un modèle simple peut donc être meilleur sur certaines prévisions.

## Coût et précision

| Modèle | Paramètres | Entraînement (s) | Inférence (s / 1 000 fenêtres) | Matériel |
|---|---:|---:|---:|---|
| chronos-2 | 119 477 664 | 0 | 1.1942 | NVIDIA L4 |
| chronos-2-small-cpu | 27 934 624 | 0 | 3.5688 | CPU |
| chronos-2-small | 27 934 624 | 0 | 0.7449 | NVIDIA L4 |
| patchtst | 1 538 650 | 34 | 0.0031 | NVIDIA H100 NVL |
| chronos-2-synth | 118 985 888 | 0 | 1.1934 | NVIDIA L4 |
| dlinear | 145 586 | 14 | 0.0003 | NVIDIA H100 NVL |
| tcn | 175 002 | 56 | 0.0107 | NVIDIA H100 NVL |
| lstm | 385 370 | 74 | 0.0062 | NVIDIA H100 NVL |
| snaive24 | 0 | 0 | 0.0034 | CPU |
| snaive168 | 0 | 0 | 0.0033 | CPU |
| naive | 0 | 0 | 0.0084 | CPU |

Chronos-2 ne nécessite pas d'entraînement dans ce TP, mais son inférence est plus coûteuse. Les mesures ont été réalisées sur différents matériels, ce qui limite leur comparaison directe.

![Coût total et CRPS](figs/cout_crps.png)

Le coût total correspond au temps d'entraînement et d'inférence sur les trois plis. Le gain est calculé par rapport au CRPS moyen de snaive24.

| Modèle | Gain CRPS / snaive24 | Coût total (s) |
|---|---:|---:|
| naive | -262.4 % | 0.23 |
| snaive24 | 0.0 % | 0.09 |
| snaive168 | -15.9 % | 0.09 |
| dlinear | +10.4 % | 14.41 |
| lstm | +1.4 % | 73.67 |
| tcn | +8.4 % | 55.79 |
| patchtst | +18.0 % | 33.98 |
| chronos-2-small | +22.2 % | 20.09 |
| chronos-2 | +27.3 % | 32.20 |
| chronos-2-synth | +17.8 % | 32.18 |

DLinear offre un bon compromis entre précision et coût. PatchTST améliore davantage le CRPS, tandis que Chronos-2 obtient le meilleur score, avec un risque de contamination des données.

Les résultats de PatchTST et Chronos-2-synth sont très proches par rapport aux variations entre les plis. On ne peut donc pas conclure que l'un est nettement meilleur que l'autre.

## Recommandation et limites
Pour prévoir la consommation de 300 000 clients, on choisirait PatchTST pour sa précision et sa rapidité. DLinear et snaive24 restent de bonnes alternatives moins coûteuses.

En production, on réentraînerait régulièrement le modèle et on surveillerait les erreurs, la couverture des intervalles et l'évolution des consommations.

Pour Chronos-2, il faudrait vérifier ses performances sur des données inédites et s'assurer que sa licence autorise l'usage commercial.

Les résultats restent limités à trois plis, une seule graine et aucun réglage d'hyperparamètres. Il faudrait donc réaliser d'autres expériences avant de généraliser nos conclusions.

## Bonus — Influence de RevIN

On compare les quatre configurations de DLinear sur le même pli 1 et sur NVIDIA L4.

![Courbes de validation avec et sans RevIN](figs/bonus_revin.png)

| Configuration | MASE | CRPS (WQL) | Couverture 80 % | Croisements |
|---|---:|---:|---:|---:|
| RevIN, sans fuite | 0,8164 | 0,0603 | 77,49 % | 8,10 % |
| RevIN, fuite du scaler | 0,8168 | 0,0604 | 77,88 % | 7,72 % |
| Sans RevIN, sans fuite | 0,8241 | 0,0615 | 76,95 % | 12,38 % |
| Sans RevIN, fuite du scaler | 0,8142 | 0,0598 | 78,00 % | 8,75 % |

Sans RevIN, la fuite du scaler améliore légèrement la MASE et le CRPS. Avec RevIN, son effet est presque nul. On observe donc que RevIN réduit la sensibilité à cette fuite de normalisation sur le pli testé. Sans fuite, RevIN réduit aussi le taux de croisements de quantiles.

Cette expérience est limitée à un seul pli et ne doit pas être comparée directement aux moyennes sur trois plis.
