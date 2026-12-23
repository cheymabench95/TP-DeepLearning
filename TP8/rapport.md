# TP8 — Recommandation de films

## Exercice 0 — Mise en place

| Élément | Résultat |
|---|---|
| PyTorch | 2.14.1+cu130 |
| NumPy | 2.2.6 |
| FAISS | 1.14.3 (CPU) |
| GPU | NVIDIA L4, 23,7 Go |
| Concordance FAISS / PyTorch | 100 % |
| Temps pour 1 000 requêtes | 16,8 ms |

Les données sont accessibles et FAISS donne les mêmes résultats que PyTorch sur les 1 000 requêtes.

## Exercice 1 — Préparation de MovieLens-1M

### 1.1. Statistiques du jeu de données

| Statistique | Toutes les notes | Notes ≥ 4 |
|---|---:|---:|
| Utilisateurs | 6 040 | 6 038 |
| Films | 3 706 | 3 533 |
| Interactions | 1 000 209 | 575 281 |
| Densité | 4,47 % | 2,70 % |
| Minimum d'interactions par utilisateur | 20 | 1 |
| Médiane | 96 | 58 |
| Maximum | 2 314 | 1 435 |
| Interactions captées par les 20 % de films les plus vus | 65,2 % | 72,8 % |

On remarque que les interactions sont concentrées sur les films populaires. Il est donc important de comparer les modèles à la baseline popularité.

### 1.2. Dates identiques

Avec toutes les notes, 53,2 % des interactions consécutives ont la même date et 42,1 % des utilisateurs ont leurs deux derniers films à la même date. Avec les notes ≥ 4, ces proportions sont de 43 % et 31,5 %.

On départage les égalités par l'identifiant du film. Cela rend le découpage reproductible, mais l'ordre obtenu n'est pas forcément l'ordre réel.

### 1.3. Influence du seuil de note

Avec un seuil de 4, on garde moins d'interactions et les films populaires prennent plus de place. Toutes les notes représentent une interaction, alors que les notes ≥ 4 représentent plutôt une appréciation positive. On garde toutes les notes pour la suite du TP.

## Exercice 2 — Évaluation et baseline popularité

### 2.1. Résultats sur tout le catalogue

| Configuration | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 |
|---|---:|---:|---:|---:|
| Popularité | 0.0353 | 0.0173 | 0.0636 | 0.0244 |

### 2.2. Les 100 négatifs échantillonnés

Le HR@10_s100 est de 0.4363 contre un Recall@10 de 0.0353 sur le catalogue complet, soit environ 12,4 fois plus. Avec seulement 100 négatifs, il est plus facile de retrouver le film cible.

### 2.3. Sans filtrage des films déjà vus

| Recall@10 | NDCG@10 | Recall@20 | NDCG@20 |
|---:|---:|---:|---:|
| 0.0164 | 0.0085 | 0.0363 | 0.0135 |

Le Recall@10 baisse de 0.0353 à 0.0164, car les films déjà vus peuvent prendre la place du film cible.

### 2.4. Modèle constant et ex aequo

| Traitement des ex aequo | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 |
|---|---:|---:|---:|---:|
| Pessimiste | 0 | 0 | 0 | 0 |
| Optimiste | 1 | 1 | 1 | 1 |

Tous les films ont le même score. Dans le cas pessimiste, la cible est placée en dernier parmi les ex aequo ; dans le cas optimiste, elle est placée en premier. Les égalités existent aussi avec la popularité lorsque plusieurs films ont le même nombre d'interactions.

### 2.5. Biais de popularité

| Popularité moyenne | Couverture | Part de films populaires | ΔGAP niche | ΔGAP divers | ΔGAP blockbuster |
|---:|---:|---:|---:|---:|---:|
| 0.4163 | 0.0534 | 1.0000 | 2.8355 | 1.6637 | 1.0338 |

On recommande uniquement des films populaires et on couvre seulement 5,34 % du catalogue. Le biais touche surtout les utilisateurs niche.

## Exercice 3 — Two-Tower, négatifs in-batch et FAISS

### 3.1. Tests de la fonction de coût

| Test | Perte |
|---|---:|
| Utilisateur = film | 0.049151 |
| Vecteurs indépendants | 6.931485 |
| Tous égaux | 6.238326 |
| Un film deux fois | 0 |
| LogQ uniforme | 0.049151 |

- Utilisateur = film : la similarité du positif est élevée, donc la perte est faible.
- Vecteurs indépendants : le positif ne se distingue pas des négatifs. La variation des scores explique une perte supérieure à log(512).
- Tous égaux : la perte vaut log(512) ≈ 6.238325.
- Un film deux fois : on masque l'autre occurrence pour éviter un faux négatif.
- LogQ uniforme : on soustrait la même constante à tous les scores, donc la perte ne change pas.

### 3.2. Comparaison des configurations

| Configuration | R@10 | NDCG@10 | HR@10_s100 | avg_pop | coverage | ΔGAP N | ΔGAP D | ΔGAP B | Meilleure époque | Durée (min) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Popularité | 0.0353 | 0.0173 | 0.4363 | 0.4163 | 0.0534 | 2.8355 | 1.6637 | 1.0338 | — | — |
| sm | 0.0434 | 0.0204 | 0.5205 | 0.0493 | 0.9957 | -0.8794 | -0.7393 | -0.4652 | 5 | 0.49 |
| sm-logq | 0.0790 | 0.0394 | 0.7008 | 0.1948 | 0.5626 | 0.1339 | 0.2549 | 0.2732 | 16 | 0.51 |
| sm-logq-feat | 0.0823 | 0.0409 | 0.6944 | 0.1927 | 0.5820 | 0.1411 | 0.2396 | 0.2523 | 20 | 0.74 |
| sm-logq-t05 | 0.0775 | 0.0375 | 0.6656 | 0.1814 | 0.6603 | 0.0470 | 0.1658 | 0.1964 | 18 | 0.52 |

![NDCG@10 de validation des quatre configurations Two-Tower](tt_ndcg.png)

*Figure 1 — NDCG@10 de validation des quatre variantes.*

On voit que logQ améliore les résultats. La variante avec features obtient le meilleur NDCG@10 de validation (0.0463).

### 3.3. Effet de logQ

Sans logQ, les films populaires apparaissent plus souvent comme négatifs et sont donc pénalisés. Avec logQ, le NDCG@10 passe de 0.0204 à 0.0394, mais la couverture diminue de 99,57 % à 56,26 % et la popularité moyenne augmente.

### 3.4. Effet des features

| Configuration | R@20_tail | Recall@10 | NDCG@10 |
|---|---:|---:|---:|
| sm-logq | 0.0533 | 0.0790 | 0.0394 |
| sm-logq-feat | 0.0570 | 0.0823 | 0.0409 |

On obtient une légère amélioration, notamment pour les films moins populaires. Les features peuvent aussi aider en cold-start, mais ce cas n'est pas directement évalué par le découpage LLO.

### 3.5. Recherche FAISS

| Mesure | Résultat |
|---|---:|
| Films | 3 706 |
| Dimension | 64 |
| Requêtes | 6 040 |
| Listes identiques à PyTorch | 100 % |
| Recall@10 | 0.0790 |
| Latence totale en lot | 758,7 ms |
| Latence moyenne en lot | 125,6 µs/requête |
| Latence d'une requête seule | 0,288 ms |

On demande 2 323 voisins pour garder au moins 10 films après avoir retiré jusqu'à 2 313 films déjà vus. Cela augmente le coût de la recherche et du filtrage. Avec un très grand catalogue, la recherche exacte devient coûteuse.

### 3.6. Bonus — Index IVF

| nprobe | Rappel de l'index | Latence (µs/requête) |
|---:|---:|---:|
| 1 | 0.4183 | 1.8 |
| 2 | 0.6316 | 2.3 |
| 4 | 0.8217 | 3.3 |
| 8 | 0.9315 | 5.0 |
| 16 | 0.9835 | 2.8 |
| 64 | 1.0000 | 6.6 |

On choisirait nprobe = 16 : le rappel de l'index atteint 98,35 % pour 2,8 µs par requête. C'est environ 45 fois moins que les 125,6 µs mesurées précédemment, mais les recherches ne sont pas directement comparables : ici, on récupère 10 voisins sans filtrage, contre 2 323 pour la recherche précédente.

## Exercice 4 — Pointwise, pairwise et listwise

### 4.1. Comparaison sur trois graines

Moyennes et écarts-types sur les graines 0, 1 et 2 :

| Perte | NDCG@10 | Recall@10 | Popularité moyenne | HR@10_s100 |
|---|---:|---:|---:|---:|
| BCE | 0.0317 ± 0.0017 | 0.0662 ± 0.0035 | 0.2227 ± 0.0014 | 0.6654 ± 0.0088 |
| BPR | 0.0312 ± 0.0006 | 0.0630 ± 0.0008 | 0.1697 ± 0.0003 | 0.6518 ± 0.0023 |
| Softmax | 0.0206 ± 0.0002 | 0.0437 ± 0.0020 | 0.0480 ± 0.0012 | 0.5257 ± 0.0048 |
| Softmax + logQ | 0.0396 ± 0.0002 | 0.0810 ± 0.0017 | 0.1949 ± 0.0002 | 0.6987 ± 0.0021 |

La softmax avec logQ donne les meilleurs résultats. L'écart avec la softmax seule est bien supérieur aux variations entre graines. BCE et BPR restent proches.

### 4.2. Nombre de négatifs

| Perte | Négatifs par positif |
|---|---:|
| BCE | 1 |
| BPR | 1 |
| Softmax | Jusqu'à 1 023 |
| Softmax + logQ | Jusqu'à 1 023 |

Comme dans le TP7, les négatifs in-batch permettent de comparer plusieurs candidats à la fois. Mais leur nombre ne suffit pas : la correction logQ permet de limiter le biais lié à leur distribution.

### 4.3. Paires faciles de BPR

![Proportion des paires faciles pendant l'entraînement BPR](bpr_easy_frac.png)

*Figure 2 — Évolution de train/easy_frac.*

La proportion de paires faciles augmente puis se stabilise autour de 35,2 %. Comme pour les triplets faciles du TP7, elles donnent un gradient faible. On pourrait utiliser des négatifs plus difficiles ou semi-difficiles.

### 4.4. Métriques échantillonnées

Le classement moyen des pertes reste le même avec HR@10_s100 : softmax + logQ, BCE, BPR, puis softmax. Les valeurs sont cependant plus élevées avec les négatifs échantillonnés. Comme expliqué dans le cours (Krichene et Rendle, 2020), ce classement n'est pas toujours conservé.

## Exercice 5 — SASRec

### 5.1. Comparaison des modèles

| Modèle | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 | avg_pop | coverage |
|---|---:|---:|---:|---:|---:|---:|
| Popularité | 0.0353 | 0.0173 | 0.0636 | 0.0244 | 0.4163 | 0.0534 |
| Two-Tower + logQ + features | 0.0823 | 0.0409 | 0.1386 | 0.0551 | 0.1927 | 0.5820 |
| SASRec | 0.3272 | 0.1912 | 0.4326 | 0.2179 | 0.1297 | 0.6848 |

SASRec obtient les meilleurs résultats, recommande des films moins populaires et couvre une plus grande partie du catalogue que Two-Tower avec features.

![NDCG@10 de validation de SASRec avec et sans ordre chronologique](sasrec_ndcg.png)

*Figure 3 — Comparaison de SASRec et SASRec shuffled.*

### 5.2. Influence de l'ordre

| Configuration | Recall@10 | NDCG@10 |
|---|---:|---:|
| SASRec | 0.3272 | 0.1912 |
| Shuffled | 0.0705 | 0.0353 |

Lorsque l'on mélange l'ordre des films, le NDCG@10 baisse de 81,5 %. Le gain par rapport à Two-Tower disparaît. L'ordre des interactions est donc important, même si les horodatages identiques ne permettent pas toujours de connaître l'ordre réel.

### 5.3. Masque de remplissage

| Configuration | Perte à l'époque 1 | Nombre d'époques réalisées | Recall@10 test | NDCG@10 test |
|---|---:|---:|---:|---:|
| ce | 7.6635 | 200 | 0.3272 | 0.1912 |
| padmask | 7.6632 | 1 | 0.0091 | 0.0045 |

Les pertes de la première époque sont proches. Les résultats de padmask sont faibles, mais on ne compare pas le même nombre d'époques.

| Appareil | NaN en entraînement | NaN en évaluation | Norme position 0 en entraînement |
|---|---|---|---:|
| CPU | Non | Oui | 4.005 |
| CUDA | Non | Oui | 4.467 |

Avec le masque causal et le remplissage à gauche, certaines positions ne peuvent accéder à aucune clé. On observe des NaN en évaluation sur les six positions de la séquence avec remplissage, mais pas sur celle sans remplissage.

Sans la protection dans `rank_of_target`, une cible NaN aurait un rang de -1. Cela fausserait le Recall et pourrait donner un NDCG infini.

### 5.4. FAISS avec SASRec

| Mesure | Résultat |
|---|---:|
| Listes identiques à PyTorch | 100 % |
| Recall@10 | 0.3272 |
| Latence totale pour 6 040 requêtes | 841,4 ms |
| Latence moyenne en lot | 139,3 µs/requête |
| Latence d'une requête seule | 0,383 ms |

On retrouve exactement les mêmes listes que PyTorch. FAISS utilise ici le produit scalaire, comme SASRec : la normalisation n'est donc pas nécessaire.

## Rapport final

### 1. Tableau général des résultats

Résultats LLO pour la graine 0. Les résultats sur trois graines sont donnés dans l'exercice 4.

| Modèle | R@10 | NDCG@10 | R@20 | NDCG@20 | HR@10_s100 | avg_pop | coverage | ΔGAP N | ΔGAP D | ΔGAP B | Durée (min) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Popularité | 0.0353 | 0.0173 | 0.0636 | 0.0244 | 0.4363 | 0.4163 | 0.0534 | 2.8355 | 1.6637 | 1.0338 | — |
| sm | 0.0434 | 0.0204 | 0.0808 | 0.0297 | 0.5205 | 0.0493 | 0.9957 | -0.8794 | -0.7393 | -0.4652 | 0.49 |
| sm-logq | 0.0790 | 0.0394 | 0.1387 | 0.0544 | 0.7008 | 0.1948 | 0.5626 | 0.1339 | 0.2549 | 0.2732 | 0.51 |
| sm-logq-feat | 0.0823 | 0.0409 | 0.1386 | 0.0551 | 0.6944 | 0.1927 | 0.5820 | 0.1411 | 0.2396 | 0.2523 | 0.74 |
| sm-logq-t05 | 0.0775 | 0.0375 | 0.1358 | 0.0521 | 0.6656 | 0.1814 | 0.6603 | 0.0470 | 0.1658 | 0.1964 | 0.52 |
| BCE | 0.0695 | 0.0334 | 0.1174 | 0.0453 | 0.6753 | 0.2222 | 0.4895 | 0.4518 | 0.4247 | 0.3854 | 0.64 |
| BPR | 0.0632 | 0.0307 | 0.1132 | 0.0432 | 0.6543 | 0.1696 | 0.5861 | -0.0544 | 0.0789 | 0.1603 | 0.44 |
| EASE | 0.0972 | 0.0476 | 0.1642 | 0.0644 | 0.6882 | 0.2314 | 0.3748 | 0.5938 | 0.5040 | 0.3558 | 0.068 (total) |
| SASRec ce | 0.3272 | 0.1912 | 0.4326 | 0.2179 | 0.8278 | 0.1297 | 0.6848 | -0.2010 | -0.1654 | -0.1739 | 1.12 |
| SASRec shuffled | 0.0705 | 0.0353 | 0.1237 | 0.0486 | 0.6904 | 0.1904 | 0.6959 | 0.0082 | 0.2253 | 0.2993 | 1.16 |
| SASRec padmask | 0.0091 | 0.0045 | 0.0157 | 0.0062 | 0.0974 | 0.1660 | 0.0545 | 1.1047 | 0.0767 | -0.5174 | 0.02 |

La popularité ne nécessite pas d'entraînement ; son calcul et son évaluation ont pris 1,5 s. Pour EASE, les 4,1 s correspondent au temps total mesuré, pas à l'entraînement seul.

### 2. Biais de popularité

La popularité, BCE, EASE, les variantes logQ et SASRec shuffled amplifient la popularité pour les trois groupes. BPR recommande des films légèrement moins populaires au groupe niche, mais amplifie la popularité pour les deux autres groupes. Padmask l'amplifie pour les groupes niche et divers, mais pas pour les blockbusters.

La softmax seule et SASRec ce ont des ΔGAP négatifs pour tous les groupes. La softmax seule couvre presque tout le catalogue, mais sa précision reste faible. SASRec ce a le meilleur NDCG, sans être forcément le moins biaisé : les ΔGAP de BPR sont plus proches de zéro.

### 3. Coupure temporelle globale

| Statistique | Leave-last-out | Global |
|---|---:|---:|
| Interactions d'entraînement | 988 129 | 800 164 |
| Utilisateurs de validation | 6 040 | 523 |
| Utilisateurs de test | 6 040 | 1 180 |
| Utilisateurs de test sans interaction d'entraînement | 0 | 171 |

On trouve 171 utilisateurs en cold-start, soit environ 14,5 % des utilisateurs de test.

| Modèle | R@10 | NDCG@10 | R@20 | NDCG@20 | HR@10_s100 | avg_pop | coverage | ΔGAP N | ΔGAP D | ΔGAP B | Durée (min) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pop-global | 0.0568 | 0.0309 | 0.0949 | 0.0405 | 0.4805 | 0.3400 | 0.0399 | 8.9161 | 1.7078 | 1.0589 | — |
| sm-logq-global | 0.0398 | 0.0193 | 0.0746 | 0.0280 | 0.4559 | 0.1431 | 0.6082 | 0.6259 | 0.2892 | 0.2913 | 0.32 |
| ce-global | 0.0669 | 0.0322 | 0.1042 | 0.0415 | 0.5619 | 0.1049 | 0.4609 | 1.9096 | -0.2101 | -0.1719 | 0.97 |

On utilise sm-logq, comme dans le script ex6.sh, même si sm-logq-feat donne un meilleur résultat en LLO.

SASRec reste premier, mais son NDCG@10 passe de 0.1912 à 0.0322. La popularité dépasse désormais Two-Tower. Les utilisateurs et les cibles évalués ne sont pas exactement les mêmes.

La coupure globale est plus réaliste, car on entraîne sur le passé et on teste sur le futur. Two-Tower ne dispose pas d'un embedding appris pour un nouvel utilisateur. SASRec peut utiliser son historique disponible avant la requête ; s'il n'en a pas, on peut utiliser la popularité.

### 4. Métriques échantillonnées

Le classement peut changer. Par exemple, EASE dépasse sm-logq en NDCG@10 complet (0.0476 contre 0.0394), mais il est derrière en HR@10_s100 (0.6882 contre 0.7008). On privilégie donc l'évaluation sur le catalogue complet.

### 5. Recommandation pour une plateforme de 10 millions d'articles

Pour viser 50 ms par requête, on proposerait deux étapes :

1. Two-Tower avec logQ et features, négatifs in-batch, embeddings précalculés et index FAISS approximatif (IVF ou IVF-PQ) pour sélectionner les candidats.
2. Reclassement avec SASRec ou un modèle plus riche, en utilisant des négatifs difficiles et une perte listwise. On retire les films déjà vus et on diversifie les recommandations.

On évaluerait avec une coupure globale et le catalogue complet comme référence hors ligne. On mesurerait aussi le rappel de l'index, la latence p95, la mémoire, la couverture, le biais de popularité et le cold-start. Il faudrait vérifier le budget de 50 ms en pratique.

### 6. Bonus — EASE

| λ | NDCG@10 validation |
|---:|---:|
| 100 | 0.0478 |
| 300 | 0.0492 |
| 1 000 | 0.0471 |
| 3 000 | 0.0442 |

On retient λ = 300, qui donne le meilleur NDCG@10 de validation (0.0492). En test, on obtient un Recall@10 de 0.0972 et un NDCG@10 de 0.0476.

EASE dépasse les variantes Two-Tower, mais pas SASRec. Comme pour NCF, on voit qu'un modèle simple peut être plus performant qu'un réseau neuronal : il est donc important d'avoir de bonnes baselines.


## Annexe — Résultats détaillés


### results_baselines.csv

| tag | model | split | R@10 | NDCG@10 | R@20 | NDCG@20 | HR@10_s100 | avg_pop | coverage | pct_popular | dGAP_N | dGAP_D | dGAP_B | R@20_tail |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pop | pop | llo | 0.0353 | 0.0173 | 0.0636 | 0.0244 | 0.4363 | 0.4163 | 0.0534 | 1.0 | 2.8355 | 1.6637 | 1.0338 | 0.0 |
| pop-global | pop | global | 0.0568 | 0.0309 | 0.0949 | 0.0405 | 0.4805 | 0.34 | 0.0399 | 1.0 | 8.9161 | 1.7078 | 1.0589 | 0.0 |

### results_ease.csv

| tag | model | split | lambda | R@10 | NDCG@10 | R@20 | NDCG@20 | HR@10_s100 | avg_pop | coverage | pct_popular | dGAP_N | dGAP_D | dGAP_B | R@20_tail |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ease | ease | llo | 300 | 0.0972 | 0.0476 | 0.1642 | 0.0644 | 0.6882 | 0.2314 | 0.3748 | 0.9539 | 0.5938 | 0.504 | 0.3558 | 0.0383 |

### results_sasrec.csv

| tag | model | split | loss | shuffle | padding_mask | dim | max_len | seed | best_epoch | NDCG10_val | train_min | R@10 | NDCG@10 | R@20 | NDCG@20 | HR@10_s100 | avg_pop | coverage | pct_popular | dGAP_N | dGAP_D | dGAP_B | R@20_tail |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ce | sasrec | llo | ce-full | 0 | 0 | 64 | 200 | 0 | 190 | 0.2012 | 1.12 | 0.3272 | 0.1912 | 0.4326 | 0.2179 | 0.8278 | 0.1297 | 0.6848 | 0.6612 | -0.201 | -0.1654 | -0.1739 | 0.3411 |
| shuffled | sasrec | llo | ce-full | 1 | 0 | 64 | 200 | 0 | 165 | 0.0389 | 1.16 | 0.0705 | 0.0353 | 0.1237 | 0.0486 | 0.6904 | 0.1904 | 0.6959 | 0.8126 | 0.0082 | 0.2253 | 0.2993 | 0.0444 |
| padmask | sasrec | llo | ce-full | 0 | 1 | 64 | 200 | 0 | 1 | 0.0049 | 0.02 | 0.0091 | 0.0045 | 0.0157 | 0.0062 | 0.0974 | 0.166 | 0.0545 | 0.6936 | 1.1047 | 0.0767 | -0.5174 | 0.0 |
| ce-global | sasrec | global | ce-full | 0 | 0 | 64 | 200 | 0 | 100 | 0.06 | 0.97 | 0.0669 | 0.0322 | 0.1042 | 0.0415 | 0.5619 | 0.1049 | 0.4609 | 0.6358 | 1.9096 | -0.2101 | -0.1719 | 0.0565 |

### results_tt.csv

| tag | model | split | loss | logq | features | tau | dim | seed | best_epoch | NDCG10_val | train_min | R@10 | NDCG@10 | R@20 | NDCG@20 | HR@10_s100 | avg_pop | coverage | pct_popular | dGAP_N | dGAP_D | dGAP_B | R@20_tail |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sm | two-tower | llo | softmax | 0 | 0 | 0.1 | 64 | 0 | 5 | 0.0265 | 0.49 | 0.0434 | 0.0204 | 0.0808 | 0.0297 | 0.5205 | 0.0493 | 0.9957 | 0.2325 | -0.8794 | -0.7393 | -0.4652 | 0.105 |
| sm-logq | two-tower | llo | softmax | 1 | 0 | 0.1 | 64 | 0 | 16 | 0.0444 | 0.51 | 0.079 | 0.0394 | 0.1387 | 0.0544 | 0.7008 | 0.1948 | 0.5626 | 0.8616 | 0.1339 | 0.2549 | 0.2732 | 0.0533 |
| sm-logq-feat | two-tower | llo | softmax | 1 | 1 | 0.1 | 64 | 0 | 20 | 0.0463 | 0.74 | 0.0823 | 0.0409 | 0.1386 | 0.0551 | 0.6944 | 0.1927 | 0.582 | 0.8501 | 0.1411 | 0.2396 | 0.2523 | 0.057 |
| sm-logq-t05 | two-tower | llo | softmax | 1 | 0 | 0.05 | 64 | 0 | 18 | 0.0426 | 0.52 | 0.0775 | 0.0375 | 0.1358 | 0.0521 | 0.6656 | 0.1814 | 0.6603 | 0.8108 | 0.047 | 0.1658 | 0.1964 | 0.0562 |
| bce | two-tower | llo | bce | 0 | 0 | 0.1 | 64 | 0 | 20 | 0.037 | 0.64 | 0.0695 | 0.0334 | 0.1174 | 0.0453 | 0.6753 | 0.2222 | 0.4895 | 0.9065 | 0.4518 | 0.4247 | 0.3854 | 0.0273 |
| bpr | two-tower | llo | bpr | 0 | 0 | 0.1 | 64 | 0 | 20 | 0.0359 | 0.44 | 0.0632 | 0.0307 | 0.1132 | 0.0432 | 0.6543 | 0.1696 | 0.5861 | 0.8237 | -0.0544 | 0.0789 | 0.1603 | 0.0468 |
| bce-s1 | two-tower | llo | bce | 0 | 0 | 0.1 | 64 | 1 | 13 | 0.0358 | 0.52 | 0.0664 | 0.0317 | 0.1184 | 0.0447 | 0.6626 | 0.2242 | 0.4811 | 0.9136 | 0.5446 | 0.4317 | 0.371 | 0.0265 |
| bpr-s1 | two-tower | llo | bpr | 0 | 0 | 0.1 | 64 | 1 | 20 | 0.0357 | 0.54 | 0.0637 | 0.031 | 0.1154 | 0.044 | 0.6513 | 0.1701 | 0.5866 | 0.8264 | -0.0326 | 0.0799 | 0.1588 | 0.0391 |
| sm-s1 | two-tower | llo | softmax | 0 | 0 | 0.1 | 64 | 1 | 12 | 0.0251 | 0.51 | 0.0459 | 0.0208 | 0.0821 | 0.0299 | 0.53 | 0.047 | 0.9906 | 0.2175 | -0.8816 | -0.7542 | -0.4839 | 0.1099 |
| sm-logq-s1 | two-tower | llo | softmax | 1 | 0 | 0.1 | 64 | 1 | 17 | 0.0463 | 0.52 | 0.0823 | 0.0397 | 0.1401 | 0.0542 | 0.6967 | 0.1947 | 0.5602 | 0.8619 | 0.1311 | 0.2578 | 0.2663 | 0.0529 |
| bce-s2 | two-tower | llo | bce | 0 | 0 | 0.1 | 64 | 2 | 14 | 0.0352 | 0.47 | 0.0626 | 0.03 | 0.1093 | 0.0418 | 0.6584 | 0.2216 | 0.4879 | 0.9109 | 0.4561 | 0.4195 | 0.3795 | 0.0269 |
| bpr-s2 | two-tower | llo | bpr | 0 | 0 | 0.1 | 64 | 2 | 20 | 0.0345 | 0.59 | 0.0621 | 0.0318 | 0.1127 | 0.0445 | 0.6497 | 0.1695 | 0.5893 | 0.8198 | -0.0495 | 0.0833 | 0.146 | 0.0456 |
| sm-s2 | two-tower | llo | softmax | 0 | 0 | 0.1 | 64 | 2 | 8 | 0.0261 | 0.5 | 0.0419 | 0.0206 | 0.077 | 0.0294 | 0.5265 | 0.0478 | 0.997 | 0.2219 | -0.88 | -0.7488 | -0.4789 | 0.1062 |
| sm-logq-s2 | two-tower | llo | softmax | 1 | 0 | 0.1 | 64 | 2 | 19 | 0.046 | 0.48 | 0.0816 | 0.0397 | 0.1401 | 0.0543 | 0.6985 | 0.1951 | 0.5615 | 0.8656 | 0.1494 | 0.2562 | 0.2691 | 0.0513 |
| sm-logq-global | two-tower | global | softmax | 1 | 0 | 0.1 | 64 | 0 | 5 | 0.0294 | 0.32 | 0.0398 | 0.0193 | 0.0746 | 0.028 | 0.4559 | 0.1431 | 0.6082 | 0.7654 | 0.6259 | 0.2892 | 0.2913 | 0.0109 |
