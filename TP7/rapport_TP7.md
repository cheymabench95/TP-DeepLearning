# TP7 — Représentations contrastives

## Introduction

Dans ce TP, on étudie SimCLR sur CIFAR-10, puis on compare Triplet et ArcFace sur CUB-200.

## Exercice 0 — Mise en place

On utilise le cluster Arcadia avec l'environnement `deeplearning2` et SLURM. Les entraînements SimCLR et CUB ont été réalisés sur H100, les évaluations et les visualisations sur L4.

| Élément | Version ou caractéristique |
|---|---|
| Python | 3.10.21 |
| PyTorch | 2.14.1+cu130 |
| Torchvision | 0.29.2+cu132 |
| CUDA | 13.0 |
| TensorBoard | 2.20.0 |
| GPU détecté | NVIDIA H100 NVL |
| Mémoire GPU annoncée | 100 Go |
| Support bf16 | Oui |
| Nombre de CPU alloués | 4 |

Les chemins des données et des checkpoints de l’enseignant sont accessibles. Les poids ImageNet ont été téléchargés correctement. Le job 57573 s’est terminé sans erreur en 1 min 37 s.

## Exercice 1 — Pré-entraînement SimCLR

### 1. Test de NT-Xent et perte initiale

SimCLR rapproche deux vues augmentées d'une même image et éloigne les vues des autres images. Le ResNet-18 produit une représentation h de dimension 512, puis une projection z de dimension 128. On utilise les probabilités 0.8 pour la distorsion de couleur et 0.2 pour les niveaux de gris.

| Situation | Perte obtenue |
|---|---:|
| Deux vues identiques | 1.5690007209777832 |
| Deux vues indépendantes | 6.355913162231445 |
| Toutes les représentations égales | 6.236368179321289 |
| Valeur théorique log(511) | 6.23637 |

On attend une perte faible pour les vues identiques, proche de log(511) pour les vues indépendantes et égale à log(511) si toutes les vues sont identiques.

Pour l'entraînement avec N = 512 et une température de 0.2, la perte initiale est de 6.8997, proche de log(1023) = 6.9305. C'est cohérent avec un réseau qui commence son apprentissage.

### 2. Matrice des logits et mémoire

Avec 512 images et deux vues par image, la matrice contient 1024 × 1024 éléments. Chaque ancre a un positif et 1022 négatifs, sans compter elle-même.

En fp32, cette matrice occupe 1024 × 1024 × 4 = 4 194 304 octets, soit 4 Mio. Le pic mesuré est de 2.64 Go : la mémoire est surtout utilisée par les activations du réseau, les gradients, les paramètres et l'optimiseur.

### 3. Évolution de la perte et du k-NN

![Évolution de la perte SimCLR](simclr_loss.png)

![Évolution de la précision k-NN](simclr_knn.png)

La perte passe de 5.4768 à 3.0822, rapidement au début puis plus lentement. Le k-NN passe de 63.10 % à 78.39 %, et gagne encore 1.04 point entre les époques 25 et 30. Les deux courbes progressent donc encore à la fin du job. L'entraînement a duré 9.8 minutes.

### 4. Faux négatifs

CIFAR-10 contient 10 classes équilibrées. Environ 10 % des négatifs, soit 102 vues sur 1022, peuvent appartenir à la même classe que l'ancre. Par exemple, deux photos différentes de chats sont considérées comme négatives. Cela peut gêner l'apprentissage, surtout avec une température faible qui donne plus de poids aux négatifs difficiles.

### 5. Masquage de la diagonale

La similarité d'un vecteur normalisé avec lui-même vaut 1 et son gradient est nul. Sans masquage, cette comparaison augmente inutilement le dénominateur de NT-Xent, réduit la probabilité du vrai positif et modifie les gradients des autres termes.

## Exercice 2 — Évaluation des représentations

On gèle les encodeurs et on évalue leurs représentations avec k-NN (20 voisins) et une sonde linéaire.

### 1. Résultats avec 100 % des étiquettes

| Encodeur | Époques | k-NN | Sonde linéaire |
|---|---:|---:|---:|
| Aléatoire | 0 | 39.01 % | 42.64 % |
| SimCLR (30 époques) | 30 | 78.40 % | 80.96 % |
| Teacher | 10 | 66.87 % | 73.15 % |
| Teacher | 25 | 70.34 % | 75.93 % |
| Teacher | 50 | 72.64 % | 77.00 % |
| Teacher | 100 | 71.40 % | 77.51 % |
| Teacher | 200 | 75.03 % | 79.57 % |
| Teacher | 500 | 87.53 % | 88.87 % |
| Supervisé | 30 | 92.71 % | 92.70 % |

La tête originale du modèle supervisé atteint 92.60 %. Le supervisé reste meilleur avec toutes les étiquettes, mais mon SimCLR atteint déjà 80.96 % avec la sonde sans utiliser les étiquettes pendant le pré-entraînement. Les deux évaluations k-NN de le modèle donnent 78.39 % et 78.40 %.

### 2. Durée du pré-entraînement

![Précision des checkpoints SimCLR en fonction du nombre d'époques](evaluation_simclr.png)

La sonde de l'enseignant passe de 73.15 % à 88.87 % entre 10 et 500 époques. Le k-NN augmente globalement, malgré une baisse entre 50 et 100 époques.

Le modèle à 30 époques dépasse le checkpoint à 25 époques de 8.06 points en k-NN et de 5.03 points en sonde. Les checkpoints de l'enseignant viennent d'un seul entraînement de 500 époques : à 25 époques, son learning rate reste élevé, alors que l’entraînement de 30 époques arrive à la fin de sa décroissance cosinus. La différence ne vient donc pas uniquement des cinq époques supplémentaires. La courbe montre aussi l'intérêt d'un budget de pré-entraînement plus important.

### 3. Comparaison de h et z

| Modèle | Étiquettes | Sonde sur h | Sonde sur z |
|---|---:|---:|---:|
| SimCLR (30 époques) | 100 % | 80.96 % | 76.49 % |
| SimCLR (30 époques) | 10 % | 77.72 % | 74.39 % |
| SimCLR (30 époques) | 1 % | 68.10 % | 65.47 % |
| Teacher-500 | 10 % | 87.33 % | 86.38 % |
| Teacher-500 | 1 % | 80.70 % | 79.57 % |

La sonde est meilleure sur h dans tous les cas comparés, ce qui confirme le constat de SimCLR. La projection z est spécialisée pour la perte contrastive, tandis que h conserve davantage d’informations utiles à la classification. Pour k-NN, cette tendance n’est pas systématique.

### 4. Comparaison à budget égal

- Époques : à 30 époques, la sonde supervisée atteint 92.70 %, contre 80.96 % pour SimCLR.
- Images traitées : le supervisé traite environ 1.5 million de vues, contre 30 × 97 × 512 × 2 = 2 979 840 vues pour SimCLR.
- Temps GPU : SimCLR prend 9.8 min sur H100, contre 3.7 min sur L4 pour le supervisé. Le rapport est de 2.65, mais les GPU sont différents et les durées incluent des évaluations. Ce n'est donc pas une comparaison stricte à temps GPU égal.

### 5. Peu d'étiquettes

| Encodeur | Étiquettes utilisées pour l'évaluation | k-NN | Sonde linéaire |
|---|---:|---:|---:|
| Aléatoire | 10 % | 32.27 % | 37.74 % |
| Aléatoire | 1 % | 24.89 % | 26.45 % |
| SimCLR (30 époques) | 10 % | 74.16 % | 77.72 % |
| SimCLR (30 époques) | 1 % | 68.68 % | 68.10 % |
| Teacher-500 | 10 % | 85.76 % | 87.33 % |
| Teacher-500 | 1 % | 80.88 % | 80.70 % |
| Supervisé entraîné avec 10 % | 10 % | 63.82 % | 65.26 % |

Avec 10 % des étiquettes, la sonde Teacher-500 atteint 87.33 %, contre 64.56 % pour la tête supervisée, soit 22.77 points de plus. Même avec 1 %, elle atteint 80.70 %. L’auto-supervisé est donc intéressant lorsque beaucoup d’images non annotées sont disponibles et que les annotations sont rares.

### 6. Encodeur aléatoire

Le hasard correspond à 10 %, mais l'encodeur aléatoire atteint 39.01 % en k-NN et 42.64 % en sonde. Même sans entraînement, les convolutions conservent certaines informations sur les couleurs, les textures et les formes. Les classifieurs peuvent exploiter ces informations.

## Exercice 3 — Température et augmentations

### 1. Résultats des six runs

Les six entraînements durent 10 époques, avec un batch de 256 et la même graine. L'alignement mesure la proximité des vues positives et l'uniformité leur répartition sur l'hypersphère.

| Configuration | Température | Augmentations | k-NN | Alignement | Uniformité | Perte finale |
|---|---:|---|---:|---:|---:|---:|
| abl-ref | 0.2 | Complètes | 70.19 % | 0.3566 | -3.6965 | 2.6971 |
| abl-tau005 | 0.05 | Complètes | 67.63 % | 0.3767 | -3.4433 | 0.7130 |
| abl-tau05 | 0.5 | Complètes | 66.97 % | 0.2796 | -3.2921 | 4.6796 |
| abl-tau1 | 1.0 | Complètes | 62.25 % | 0.2391 | -2.7925 | 5.4327 |
| abl-nocolor | 0.2 | Sans distorsion de couleur | 45.90 % | 0.1596 | -3.8430 | 2.0166 |
| abl-nocrop | 0.2 | Sans recadrage | 43.32 % | 0.0202 | -3.9248 | 1.6042 |

### 2. Effet de la température

On obtient le meilleur k-NN à 0.2 (70.19 %). À 0.05, les négatifs difficiles, dont les faux négatifs, pèsent davantage. À 0.5 et 1.0, le contraste diminue. On ne compare pas directement les pertes, car la température change les logits.

### 3. Effet des augmentations

Sans distorsion de couleur, le k-NN baisse de 24.29 points. Le réseau peut reconnaître les deux vues à partir de leurs couleurs plutôt que du contenu de l'image. Sans recadrage, il baisse de 26.87 points : le réseau peut utiliser la position des objets ou le décor. Une perte faible et un bon alignement ne garantissent donc pas de bonnes représentations. Les mesures d'alignement et d'uniformité utilisent les augmentations propres à chaque run, ce qui limite leur comparaison.

### 4. Généralisation à 500 époques

Ces résultats ne suffisent pas pour conclure à 500 époques. Il faudrait refaire les six runs sur 500 époques, idéalement avec plusieurs graines. Les six runs ont pris 17.2 min. En multipliant par 50, on obtient une estimation de 860 min, soit 14 h 20, pour une graine. Ce n'est pas une durée mesurée.

### 5. Accumulation de gradients

| Configuration | Micro-batch | Accumulation | Batch effectif | k-NN | Perte finale | Pic mémoire |
|---|---:|---:|---:|---:|---:|---:|
| abl-ref | 256 | 1 | 256 | 70.19 % | 2.6971 | 1.42 Go |
| abl-b64 | 64 | 1 | 64 | 69.74 % | 1.4962 | 0.82 Go |
| abl-b64-acc4 | 64 | 4 | 256 | 69.40 % | 1.5188 | 0.87 Go |

Un batch de 256 fournit 510 négatifs par ancre, contre 126 pour un batch de 64. L’accumulation sur quatre micro-batchs ne change pas ce nombre, car NT-Xent est calculée séparément sur chacun. Elle réduit le pic mémoire de 1.42 à 0.87 Go, mais le k-NN baisse de 0.79 point par rapport au vrai batch de 256. Avec une seule graine, cet écart reste à relativiser. Le script fourni conserve potentiellement un gradient résiduel entre les époques, car 781 micro-batchs ne sont pas divisibles par quatre. On conserve le code du sujet.

### 6. Temps par époque

| Configuration | Durée de la dernière époque | Durée totale |
|---|---:|---:|
| abl-ref | 21.1 s | 3.8 min |
| abl-tau005 | 16.7 s | 3.0 min |
| abl-tau05 | 14.1 s | 2.6 min |
| abl-tau1 | 19.8 s | 3.7 min |
| abl-nocolor | 9.8 s | 1.7 min |
| abl-nocrop | 11.4 s | 2.4 min |
| abl-b64 | 22.9 s | 3.7 min |
| abl-b64-acc4 | 17.7 s | 3.5 min |

Sans couleur ou sans recadrage, la dernière époque prend 9.8 ou 11.4 s, contre 21.1 s pour la référence. Cela suggère que les augmentations et la préparation des données sur CPU limitent une partie de l’entraînement. Les variations entre runs similaires empêchent toutefois de conclure précisément sans profiler.

## Exercice 4 — Recherche d'images sur CUB-200

CUB contient 200 espèces, réparties en 80 pour l'entraînement, 20 pour la validation et 100 pour le test. Recall@k mesure la proportion de requêtes ayant au moins un voisin correct parmi les k premiers. Les modèles sont entraînés pendant 15 époques et sélectionnés selon le Recall@1 de validation.

### 1. Tests CPU et résultats de recherche

| Test | Résultat |
|---|---:|
| Triplet Loss sur des embeddings aléatoires | 0.3533521891 |
| Proportion d'ancres actives | 1.0 |
| Triplet Loss sur des classes parfaitement séparées | 0.0 |
| Perte ArcFace | 13.4201393127 |
| Gradient ArcFace fini | True |

Pour les classes parfaitement séparées, le positif est à distance nulle et le négatif est suffisamment éloigné pour respecter la marge de 0.2. La Triplet Loss vaut donc zéro. Sur les embeddings aléatoires, toutes les ancres sont actives. Le test ArcFace donne des gradients finis.

| Modèle | Recall@1 | Recall@2 | Recall@4 | Recall@8 |
|---|---:|---:|---:|---:|
| ImageNet | 47.84 % | 60.55 % | 73.26 % | 83.85 % |
| Triplet | 46.59 % | 59.08 % | 71.10 % | 81.94 % |
| ArcFace | 49.54 % | 61.93 % | 73.01 % | 83.09 % |

ArcFace améliore le Recall@1 de 1.70 point par rapport à ImageNet et de 2.95 points par rapport à Triplet. Cependant, ImageNet reste meilleur en Recall@4 et Recall@8. Le fine-tuning ne garantit donc pas une amélioration.

### 2. Courbes TensorBoard et meilleure époque

![Évolution des pertes Triplet et ArcFace](cub_loss.png)

Les deux pertes diminuent. Sur la capture, la Triplet Loss passe approximativement de 0.23 à 0.13. ArcFace passe de 2.8175 à l’époque 7 à 1.6144 à l’époque 15. Les valeurs des deux pertes ne sont pas directement comparables, car leurs objectifs sont différents.

![Évolution du Recall@1 de validation](cub_recall.png)

| Modèle | Meilleure époque | Meilleur Recall@1 de validation |
|---|---:|---:|
| Triplet | 10 | 86.07 % |
| ArcFace | 5 | 86.91 % |

ArcFace atteint son maximum dès l’époque 5 et Triplet à l’époque 10. À l’époque 15, ArcFace redescend à 83.64 % malgré la baisse de sa perte. Il est donc important de choisir le checkpoint sur la validation.

![Proportion d'ancres actives pour Triplet](triplet_active.png)

La proportion d’ancres actives reste proche de 100 % jusqu’à l’époque 8, puis descend à environ 71 % à l’époque 15 (lecture de la courbe). De plus en plus de triplets respectent la marge, mais les exemples difficiles continuent à fournir un signal d’apprentissage.

### 3. Entraînement, validation et test

| Modèle | R@1 classes d'entraînement | R@1 validation | R@1 test |
|---|---:|---:|---:|
| ImageNet | 60.98 % | 86.41 % | 47.84 % |
| Triplet | 80.48 % | 86.07 % | 46.59 % |
| ArcFace | 87.71 % | 86.91 % | 49.54 % |

Les écarts entraînement-test sont de 33.89 points pour Triplet et 38.17 pour ArcFace. Le fine-tuning améliore surtout les représentations des espèces vues pendant l’entraînement. La généralisation est plus difficile, et le test contient 100 espèces contre 20 en validation. La perte d’entraînement ne suffit donc pas pour choisir la meilleure époque.

### 4. Recouvrement CUB et ImageNet

Certaines images de CUB peuvent être présentes dans ImageNet. Les trois modèles utilisent les poids ImageNet, donc tous leurs Recall@k peuvent être concernés. L'initialisation commune ne supprime pas ce biais. Pour l'éviter, il faudrait pré-entraîner sur un jeu de données vérifié comme disjoint de CUB.

### 5. Graine et marge ArcFace

| Méthode | Graine | Meilleure époque | R@1 validation | R@1 test |
|---|---:|---:|---:|---:|
| Triplet | 0 | 10 | 86.07 % | 46.59 % |
| Triplet | 1 | 5 | 87.08 % | 46.83 % |
| ArcFace | 0 | 5 | 86.91 % | 49.54 % |
| ArcFace | 1 | 3 | 87.50 % | 48.31 % |

La variation entre graines est de 0.24 point pour Triplet et 1.23 pour ArcFace. L’écart entre méthodes est de 2.95 points avec la graine 0 et 1.48 avec la graine 1. ArcFace est meilleur dans les deux cas, mais deux graines ne suffisent pas pour une conclusion statistique solide.

| Configuration | Marge | R@1 validation | R@1 test |
|---|---:|---:|---:|
| arcface | 0.3 | 86.91 % | 49.54 % |
| arcface-m05 | 0.5 | 86.07 % | 47.28 % |

On retient la marge 0.3 car elle donne le meilleur Recall@1 de validation (86.91 % contre 86.07 %). Une marge plus grande peut rendre l’optimisation plus difficile. Le test ne sert pas à choisir la marge.

### 6. Learning rate et limites du fine-tuning

| Configuration | Learning rate | R@1 validation | R@1 test | R@2 | R@4 | R@8 |
|---|---:|---:|---:|---:|---:|---:|
| ImageNet | — | 86.41 % | 47.84 % | 60.55 % | 73.26 % | 83.85 % |
| Triplet | 0.0001 | 86.07 % | 46.59 % | 59.08 % | 71.10 % | 81.94 % |
| Triplet-lr3e5 | 0.00003 | 86.24 % | 47.72 % | 60.80 % | 73.38 % | 83.66 % |
| ArcFace | 0.0001 | 86.91 % | 49.54 % | 61.93 % | 73.01 % | 83.09 % |
| ArcFace-lr3e5 | 0.00003 | 87.58 % | 50.39 % | 63.64 % | 74.73 % | 84.18 % |

Avec un learning rate de 0.00003, Triplet gagne 1.13 point et ArcFace 0.85 point en Recall@1. ArcFace atteint 50.39 %, contre 47.84 % pour ImageNet. Le réglage améliore les résultats, mais le gain reste limité. Cela peut venir du faible nombre d’espèces d’entraînement, de leur ressemblance et de la qualité initiale des poids ImageNet. Il serait intéressant de tester le gel partiel de l’encodeur, la dimension des embeddings ou un entraînement plus long. Ces essais n’ont pas été réalisés.

## Exercice 5 — Visualisation et analyse des échecs

### 1. Projections CIFAR-10

Les captures UMAP utilisent 2 000 images, des représentations de dimension 512, une projection 2D, 15 voisins et MinDist = 0.1. Les couleurs correspondent aux classes.

![Projection UMAP de l'encodeur aléatoire](projector_random.png)

Les classes sont largement mélangées, ce qui correspond au k-NN de 39.01 %.

![Projection UMAP du SimCLR entraîné pendant 30 époques](projector_simclr.png)

Des régions de même couleur apparaissent. Les véhicules semblent mieux regroupés, mais des animaux restent mélangés (k-NN : 78.40 %).

![Projection UMAP du SimCLR Teacher-500](projector_teacher.png)

Les voisinages semblent plus homogènes, même si certaines catégories animales restent mélangées (87.53 %).

![Projection UMAP de l'encodeur supervisé](projector_sup.png)

La séparation des classes est visuellement plus nette (92.71 %).

Les projections montrent où les classes se mélangent, contrairement aux scores globaux. La superposition des vignettes ne permet pas d’identifier précisément toutes les classes mélangées.

### 2. Projections CUB

Les deux projections utilisent 1 165 images de 20 espèces, avec des embeddings de dimension 128 et les mêmes paramètres UMAP.

![Projection UMAP des embeddings Triplet](projector_triplet.png)

![Projection UMAP des embeddings ArcFace](projector_arcface.png)

On observe des groupes isolés et des espèces mélangées dans les deux projections. On ne juge pas les amas par leur taille. ArcFace donne de meilleurs voisinages selon le Recall@1 : 49.54 % contre 46.59 %.

### 3. Analyse des échecs

Les cadres bleus représentent les requêtes, les verts les voisins corrects et les rouges les voisins incorrects.

![Cas d'échec du modèle Triplet](failures_triplet.png)


![Cas d'échec du modèle ArcFace](failures_arcface.png)


Triplet donne 3 171 échecs et ArcFace 2 997 sur 5 924 requêtes, soit 174 échecs de moins. On observe par exemple les confusions Rock Wren / Winter Wren avec Triplet et Caspian Tern / Forsters Tern avec ArcFace. Les Recall@1 recalculés par visualize.py (46.47 % et 49.41 %) diffèrent légèrement du CSV ; la cause exacte n’a pas été vérifiée. On conserve les résultats CSV pour la comparaison principale.

| Catégorie | Hypothèse | Amélioration possible |
|---|---|---|
| Pose ou cadrage | Deux images d'une même espèce peuvent présenter des orientations très différentes | Augmentations de cadrage et apprentissage d'invariances |
| Arrière-plan dominant | Le modèle peut utiliser le décor plutôt que l'apparence de l'oiseau | Détection, segmentation ou recadrage autour de l'oiseau |
| Différences mâle/femelle | Une même espèce peut présenter plusieurs apparences | Davantage d'exemples représentatifs de la variabilité intra-classe |
| Occultation | Certaines caractéristiques discriminantes peuvent être cachées | Augmentations d'occultation et apprentissage de caractéristiques locales |
| Espèces différentes mais apparence similaire | Le modèle peut privilégier des caractéristiques visuelles trop générales | Apprentissage de détails fins et négatifs difficiles |

Ces catégories sont des hypothèses et des pistes d’amélioration, pas des causes confirmées pour chaque image. Les grilles doivent être inspectées pour associer précisément les erreurs à la pose, au décor, au sexe ou à l’occultation.

### 4. Limites de t-SNE et UMAP

Ces méthodes réduisent la dimension et déforment certaines distances. La taille, la densité et l'éloignement des amas ne reflètent pas forcément l'espace original. Les projections dépendent aussi des paramètres et de l'initialisation. Il faut donc les compléter avec k-NN, la sonde et Recall@k.

## Synthèse des résultats

On reprend les quatre CSV avec `summarize.py`.

## results_simclr.csv
| tag | epochs | batch | accum | tau | aug | seed | loss_init | loss_final | knn | align | uniform | epoch_s | total_min | peak_gb |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| e30 | 30 | 512 | 1 | 0.2 | full | 0 | 6.8997 | 3.0822 | 0.7839 | 0.2981 | -3.7678 | 16.0 | 9.8 | 2.64 |
| abl-ref | 10 | 256 | 1 | 0.2 | full | 0 | 6.217 | 2.6971 | 0.7019 | 0.3566 | -3.6965 | 21.1 | 3.8 | 1.42 |
| abl-tau005 | 10 | 256 | 1 | 0.05 | full | 0 | 8.1834 | 0.713 | 0.6763 | 0.3767 | -3.4433 | 16.7 | 3.0 | 1.42 |
| abl-tau05 | 10 | 256 | 1 | 0.5 | full | 0 | 6.1509 | 4.6796 | 0.6697 | 0.2796 | -3.2921 | 14.1 | 2.6 | 1.42 |
| abl-tau1 | 10 | 256 | 1 | 1.0 | full | 0 | 6.1792 | 5.4327 | 0.6225 | 0.2391 | -2.7925 | 19.8 | 3.7 | 1.42 |
| abl-nocolor | 10 | 256 | 1 | 0.2 | no-color | 0 | 5.505 | 2.0166 | 0.459 | 0.1596 | -3.843 | 9.8 | 1.7 | 1.42 |
| abl-nocrop | 10 | 256 | 1 | 0.2 | no-crop | 0 | 6.0211 | 1.6042 | 0.4332 | 0.0202 | -3.9248 | 11.4 | 2.4 | 1.42 |
| abl-b64 | 10 | 64 | 1 | 0.2 | full | 0 | 4.8386 | 1.4962 | 0.6974 | 0.3501 | -3.6699 | 22.9 | 3.7 | 0.82 |
| abl-b64-acc4 | 10 | 64 | 4 | 0.2 | full | 0 | 4.8386 | 1.5188 | 0.694 | 0.3523 | -3.6556 | 17.7 | 3.5 | 0.87 |

## results_sup.csv

| tag | epochs | label_frac | seed | test_acc | total_min |
|---|---:|---:|---:|---:|---:|
| e30 | 30 | 1.0 | 0 | 0.926 | 3.7 |
| e30-frac10 | 30 | 0.1 | 0 | 0.6456 | 0.7 |

## results_eval.csv

| tag | kind | ckpt_epoch | space | label_frac | knn | probe |
|---|---|---:|---|---:|---:|---:|
| random | random | — | h | 1.0 | 0.3901 | 0.4264 |
| random | random | — | h | 0.1 | 0.3227 | 0.3774 |
| random | random | — | h | 0.01 | 0.2489 | 0.2645 |
| teacher-ep10 | simclr | 10 | h | 1.0 | 0.6687 | 0.7315 |
| teacher-ep25 | simclr | 25 | h | 1.0 | 0.7034 | 0.7593 |
| teacher-ep50 | simclr | 50 | h | 1.0 | 0.7264 | 0.77 |
| teacher-ep100 | simclr | 100 | h | 1.0 | 0.714 | 0.7751 |
| teacher-ep200 | simclr | 200 | h | 1.0 | 0.7503 | 0.7957 |
| teacher-ep500 | simclr | 500 | h | 1.0 | 0.8753 | 0.8887 |
| teacher-ep500 | simclr | 500 | h | 0.1 | 0.8576 | 0.8733 |
| teacher-ep500 | simclr | 500 | h | 0.01 | 0.8088 | 0.807 |
| teacher-ep500 | simclr | 500 | z | 0.1 | 0.8581 | 0.8638 |
| teacher-ep500 | simclr | 500 | z | 0.01 | 0.8109 | 0.7957 |
| sup-e30 | sup | 30 | h | 1.0 | 0.9271 | 0.927 |
| sup-e30-frac10 | sup | 30 | h | 0.1 | 0.6382 | 0.6526 |
| e30 | simclr | 30 | h | 1.0 | 0.784 | 0.8096 |
| e30 | simclr | 30 | h | 0.1 | 0.7416 | 0.7772 |
| e30 | simclr | 30 | h | 0.01 | 0.6868 | 0.681 |
| e30 | simclr | 30 | z | 1.0 | 0.7703 | 0.7649 |
| e30 | simclr | 30 | z | 0.1 | 0.7386 | 0.7439 |
| e30 | simclr | 30 | z | 0.01 | 0.6887 | 0.6547 |

### Coût du pré-entraînement des encodeurs évalués

| Encodeur | Durée du pré-entraînement |
|---|---:|
| Aléatoire | Aucun pré-entraînement |
| SimCLR (30 époques) | 9.8 min |
| Teacher-10 à Teacher-500 | Checkpoints d'un même entraînement de 51 min |
| Supervisé avec 100 % des données | 3.7 min |
| Supervisé avec 10 % des données | 0.7 min |

Les durées individuelles correspondant aux checkpoints intermédiaires de l'enseignant ne sont pas fournies.

Les temps propres aux évaluations k-NN et aux sondes linéaires ne sont pas enregistrés individuellement dans `results_eval.csv`.

## results_cub.csv

| tag | loss | epochs | best_epoch | seed | margin | arc_s | arc_m | R1_val | R@1 | R@2 | R@4 | R@8 | R1_train_classes | total_min |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| imagenet | none | 0 | 0 | 0 | 0.2 | 30.0 | 0.3 | 0.8641 | 0.4784 | 0.6055 | 0.7326 | 0.8385 | 0.6098 | 0.3 |
| triplet | triplet | 15 | 10 | 0 | 0.2 | 30.0 | 0.3 | 0.8607 | 0.4659 | 0.5908 | 0.711 | 0.8194 | 0.8048 | 1.6 |
| arcface | arcface | 15 | 5 | 0 | 0.2 | 30.0 | 0.3 | 0.8691 | 0.4954 | 0.6193 | 0.7301 | 0.8309 | 0.8771 | 1.6 |
| triplet-s1 | triplet | 15 | 5 | 1 | 0.2 | 30.0 | 0.3 | 0.8708 | 0.4683 | 0.5955 | 0.7223 | 0.8133 | 0.7429 | 1.5 |
| arcface-s1 | arcface | 15 | 3 | 1 | 0.2 | 30.0 | 0.3 | 0.875 | 0.4831 | 0.6067 | 0.7232 | 0.8207 | 0.8046 | 1.5 |
| arcface-m05 | arcface | 15 | 3 | 0 | 0.2 | 30.0 | 0.5 | 0.8607 | 0.4728 | 0.6004 | 0.7215 | 0.8209 | 0.8029 | 1.5 |
| triplet-lr3e5 | triplet | 15 | 10 | 0 | 0.2 | 30.0 | 0.3 | 0.8624 | 0.4772 | 0.608 | 0.7338 | 0.8366 | 0.7436 | 1.7 |
| arcface-lr3e5 | arcface | 15 | 15 | 0 | 0.2 | 30.0 | 0.3 | 0.8758 | 0.5039 | 0.6364 | 0.7473 | 0.8418 | 0.8735 | 1.6 |

---

## Recommandation industrielle

Pour une entreprise avec un million d'images non annotées et 5 000 annotées, on recommande SimCLR si les images sont représentatives du domaine et si le budget GPU le permet. Teacher-500 atteint 80.70 % avec seulement 1 % des étiquettes, contre 64.56 % pour la tête supervisée avec 10 %. On compare d'abord un encodeur pré-entraîné existant, puis on utilise les 5 000 annotations pour une sonde ou un fine-tuning. SimCLR demande davantage de calcul, notamment à cause des deux vues par image et du nombre d'époques.

Pour la recherche de produits similaires, on testerait ArcFace si les identifiants de produits sont disponibles. Dans notre TP, ArcFace avec un learning rate de 0.00003 atteint 50.39 % en Recall@1 en 1.6 min, contre 47.72 % en 1.7 min pour Triplet au même learning rate. ArcFace nécessite toutefois un prototype par classe, tandis que Triplet demande une bonne sélection des positifs et négatifs. On compare aussi avec ImageNet sans fine-tuning. Les temps CUB ne peuvent pas être extrapolés directement à un catalogue industriel.

