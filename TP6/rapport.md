# TP6 : Accélérer un ResNet

## Exercice 0 : Mise en place

### 1. Environnement

Sortie de `check_env.py`  :

![check_env.py](check_env.png)

### 2. Chargement des images

Avec 4 CPU, le décodage et la préparation des images risquent de ralentir le GPU. Trois workers permettent de préparer les batchs en parallèle. Dans mon cas, les 95 321 Mio de mémoire suggèrent un H100 entier plutôt que le MIG prévu dans le sujet.

## Exercice 1 : Mesure de référence

### 1. Débit, mémoire et temps par époque

| Configuration | Débit (img/s) | Pic mémoire (Go) | Temps par époque (s) |
|---------------|--------------:|-----------------:|---------------------:|
| ref-synth     |         740,4 |             5,95 |                   \- |
| ref-raw       |         732,5 |             5,95 |                 21,0 |

### 2. Estimation du pic mémoire

Avec AdamW, les poids, gradients et états occupent 23,5 × 16 = 376 Mo. Les activations occupent 64 × 84 = 5 376 Mo.

Total estimé : 5,752 Go, contre 5,95 Go mesurés. L'écart de 0,20 Go (3,4 %) peut venir des tenseurs temporaires et des approximations du calcul.

### 3. Mesure asynchrone

L'appel Python dure 19,3 ms, mais le pas complet dure 86,0 ms. Sans `torch.cuda.synchronize()`, le chronomètre s'arrête avant la fin des calculs GPU.

### 4. Batch maximal FP32

J'obtiens 1 128 au lieu d'environ 120 dans le cours. Cet écart est cohérent avec la mémoire disponible, beaucoup plus grande que celle d'un MIG de 12 Go.

### 5. Données réelles et synthétiques

732,5 / 740,4 = 98,9 %. Avec trois workers, le chargement suit presque le GPU en FP32. Le calcul semble donc être la principale limitation.

## Exercice 2 : Chargement des données et profilage

### 1. Débits mesurés

| Configuration | Débit (img/s) |
|---------------|--------------:|
| raw-w0        |         190,6 |
| raw-w1        |         256,9 |
| raw-w2        |         627,4 |
| raw-w3        |         732,8 |
| raw-w3-nopin  |         638,3 |
| small-w0      |         281,8 |
| small-w3      |         712,8 |

### 2. Nombre de workers

Le débit passe de 190,6 à 732,8 img/s entre 0 et 3 workers (× 3,84). Avec 4 CPU, trois workers laissent un CPU au processus principal. En ajouter risque de créer de la concurrence.

### 3. Effet de pin_memory

Sans `pin_memory`, le débit baisse de 12,9 %. Cette option utilise de la mémoire CPU verrouillée pour faciliter les transferts asynchrones vers le GPU.

### 4. Images redimensionnées

Les images small sont plus petites, donc plus rapides à décoder et à préparer. Avec 0 worker, le débit passe de 190,6 à 281,8 img/s. Les images sources et les classes sont les mêmes, mais les pixels et recadrages peuvent différer. Avec 3 workers, small n'est pas plus rapide dans mes mesures.

### 5. Temps de décodage

J'utilise la formule du sujet : `td ≈ 1 / Dw0 - 1 / Dsynth`, avec Dsynth = 740,4 img/s.

| Données | Temps estimé par image (ms) | Débit estimé d'un worker (img/s) | Débit estimé de 3 workers (img/s) |
|---------|----------------------------:|---------------------------------:|----------------------------------:|
| raw     |                        3,90 |                              257 |                               770 |
| small   |                        2,20 |                              455 |                             1 365 |

Au-delà d'environ 770 img/s (raw) ou 1 365 img/s (small), trois workers ne suffiraient plus selon cette estimation. Elle suppose une répartition idéale du travail et inclut la préparation des images.

### 6. Traces Perfetto

**Trace raw-w3**


![Trace raw-w3](raw.png)

Le stream CUDA 7 est presque toujours occupé et les noyaux `implicit_gemm` sont visibles. Un appel du DataLoader observé dure 92,64 µs. Le profil semble surtout limité par le calcul.

**Trace small-w3**



![Trace small-w3](small.png)

Le stream CUDA est également presque toujours occupé. Le profil semble aussi limité par le calcul. Les copies `Memcpy HtoD` n'ont pas été précisément identifiées dans mes captures.

### 7. Fraction du débit synthétique

La meilleure configuration est raw-w3 : 732,8 / 740,4 × 100 = 98,97 %, soit environ 99 %.

## Exercice 3 : Précision mixte, channels_last et torch.compile

### 1. Mesures

| Configuration             | Données   | Débit (img/s) | Pic mémoire (Go) | Compilation (s) |
|---------------------------|-----------|--------------:|-----------------:|----------------:|
| fp32-synthetic            | synthetic |         739,3 |             5,95 |              \- |
| tf32-synthetic            | synthetic |       1 684,6 |             5,93 |              \- |
| bf16-synthetic            | synthetic |       2 000,3 |             3,29 |              \- |
| bf16-cl-synthetic         | synthetic |       2 566,0 |             3,29 |              \- |
| bf16-cl-compile-synthetic | synthetic |       4 332,0 |             3,07 |            47,9 |
| bf16-cl-raw-w1            | raw       |         209,9 |             3,29 |              \- |
| bf16-cl-compile-raw-w1    | raw       |         275,9 |             3,07 |             5,8 |
| bf16-cl-raw-w3            | raw       |       1 680,5 |             3,29 |              \- |
| bf16-cl-compile-raw-w3    | raw       |       3 367,3 |             3,07 |             3,7 |
| bf16-cl-small-w1          | small     |         336,0 |             3,29 |              \- |
| bf16-cl-compile-small-w1  | small     |         364,0 |             3,07 |             5,8 |
| bf16-cl-small-w3          | small     |       1 504,8 |             3,29 |              \- |
| bf16-cl-compile-small-w3  | small     |       2 185,7 |             3,07 |             5,3 |

### 2. Comparaison FP32

Écart relatif : (740,4 − 739,3) / 740,4 × 100 = 0,15 %. Les deux mesures synthétiques sont très proches. Cela ne garantit pas la même stabilité avec les images réelles.

### 3. Gains des optimisations

| Optimisation  | Gain par rapport à l'étape précédente | Explication                                          |
|---------------|--------------------------------------:|------------------------------------------------------|
| TF32          |                                  2,28 | Utilisation des Tensor Cores                         |
| BF16          |                                  1,19 | Tensor Cores et trafic mémoire réduit                |
| channels_last |                                  1,28 | Format mémoire adapté aux convolutions               |
| torch.compile |                                  1,69 | Fusion d'opérations et moins de lancements de noyaux |

Le gain total en synthétique est de 4 332 / 739,3 = 5,86.

### 4. Influence du chargement

| Configuration       | Synthétique | Raw w1 | Raw w3 | Small w1 | Small w3 |
|---------------------|------------:|-------:|-------:|---------:|---------:|
| BF16 + CL           |      2566,0 |  209,9 | 1680,5 |    336,0 |   1504,8 |
| BF16 + CL + compile |      4332,0 |  275,9 | 3367,3 |    364,0 |   2185,7 |

Avec 1 worker, le chargement limite fortement le débit. Avec 3 workers, le débit augmente mais reste inférieur au synthétique. L'estimation de l'exercice 2 prévoyait ce goulot, même si les débits réels dépassent parfois les seuils estimés.

Avec 1 worker, compile apporte seulement × 1,31 sur raw et × 1,08 sur small : selon la loi d'Amdahl, accélérer le calcul ne supprime pas l'attente des données.

| Configuration (1 worker) | Débit min (img/s) | Débit max (img/s) |
|--------------------------|------------------:|------------------:|
| bf16-cl-raw-w1           |             186,3 |             249,1 |
| bf16-cl-compile-raw-w1   |             257,9 |             319,1 |
| bf16-cl-small-w1         |             331,6 |             502,1 |
| bf16-cl-compile-small-w1 |             361,6 |             540,7 |

Les écarts min/max montrent que les mesures à 1 worker sont variables, possiblement à cause du partage des CPU.

### 5. Extrapolation à un H100 entier

Si les 4 332 img/s avaient été mesurés sur un MIG, le débit estimé d'un H100 entier serait de 7 × 4 332 = 30 324 img/s. Il faudrait environ 118 workers raw ou 67 small : 30 cœurs ne suffiraient pas.

Mon GPU semble déjà être entier. Pour son débit mesuré, l'estimation est plutôt de 17 workers raw ou 10 small. Ces nombres sont théoriques.

### 6. Amortissement de la compilation

Les temps de premier appel sont 47,9 ; 5,8 ; 3,7 ; 5,8 et 5,3 s. La baisse suggère une réutilisation du cache de compilation.

En synthétique, le gain par pas est 64 / 2566 − 64 / 4332 ≈ 10,17 ms. Sans cache, il faut environ 4 710 pas pour amortir 47,9 s. Avec les temps suivants, il faut environ 364 à 570 pas, à gain identique.

Deux époques font 402 pas : ce n'est pas rentable à froid. Avec le cache, cela dépend du temps de compilation. Pour raw-w3, le gain estimé est de 19,08 ms par pas : environ 194 pas avec les 3,7 s mesurées, contre 2 511 pas si le coût initial était de 47,9 s.

### 7. Batch maximal BF16

Le batch passe de 1 128 à 2 200, soit × 1,95. C'est proche de deux car les activations BF16 occupent deux fois moins de mémoire. Les poids et états de l'optimiseur restent notamment en FP32.

### 8. Entraînement sur deux époques

| Époque       | Temps (s) | Débit (img/s) | Top-1 validation |
|--------------|----------:|--------------:|-----------------:|
| 1 (indice 0) |      54,7 |         235,1 |           98,6 % |
| 2 (indice 1) |      16,5 |         781,4 |           99,4 % |

J'ai utilisé BF16, channels_last, compile, raw et 3 workers. La première époque est plus lente notamment à cause de la compilation et du démarrage du chargement. La deuxième époque est 21 / 16,5 = 1,27 fois plus rapide que ref-raw.

## Exercice 4 : Entraînement multi-GPU avec DDP sous SLURM

### 1. Transport NCCL

NCCL utilise TCP/IP (`NET/Socket`), sans InfiniBand. L'all-reduce de 102 Mo dure 879,9 ms. Les débits algorithmique et par lien sont de 0,12 Go/s, soit 0,96 Gbit/s. C'est compatible avec un lien de l'ordre de 1 Gbit/s, sans confirmer sa capacité nominale.

### 2. Résultats des six mesures

| Configuration         | Temps par pas (ms) | Débit global (img/s) | Accélération S | Efficacité E |
|-----------------------|-------------------:|---------------------:|---------------:|-------------:|
| All-reduce seul       |              879,9 |                   \- |             \- |           \- |
| l4-x1                 |              136,7 |                468,1 |              1 |           \- |
| l4-x2                 |              865,8 |                147,8 |          0,316 |       15,8 % |
| l4-x2-bf16hook        |              463,2 |                276,3 |          0,590 |       29,5 % |
| l4-x1-accum8          |            1 037,0 |                493,8 |              1 |           \- |
| l4-x2-accum8-bf16hook |            1 358,9 |                753,5 |          1,526 |       76,3 % |

S = D2 / D1 à accumulation identique, et E = S / 2 pour deux GPU.

### 3. Communication et recouvrement

- Gradients FP32 : 23,5 × 4 = 94 Mo.
- tc ≈ 879,9 × 94 / 102 = 810,9 ms.
- Sans recouvrement : 136,7 + 810,9 = 947,6 ms.
- Recouvrement parfait : max(136,7 ; 810,9) = 810,9 ms.

Le temps mesuré (865,8 ms) est entre les deux. Le recouvrement estimé vaut 947,6 − 865,8 = 81,8 ms.

### 4. Compression BF16

La compression BF16 divise environ par deux le volume de gradients transférés. Le temps par pas passe de 865,8 à 463,2 ms et le débit de 147,8 à 276,3 img/s (× 1,87). Les arrondis peuvent cependant affecter la convergence.

### 5. Modèle avec accumulation

La loi d'Amdahl classique ne prend pas en compte le coût de communication ajouté par DDP. En supposant un temps de communication divisé par deux et le même recouvrement :

T2 ≈ 8 × 136,7 + 810,9 / 2 − 81,8 ≈ 1 417,3 ms.

La mesure est de 1 358,9 ms, soit environ 4,3 % d'écart. C'est une estimation rétrospective, pas une prédiction réalisée avant le test.

### 6. Rentabilité du DDP

Le DDP est rentable si D2 \> D1, donc si T2 \< 2 × T1 à accumulation identique. La compression réduit les échanges mais perd en précision numérique. L'accumulation réduit leur fréquence mais augmente le batch effectif et réduit le nombre de mises à jour par époque.

### 7. Taux d'apprentissage

| Batch effectif | Facteur LR AdamW | Facteur LR SGD |
|----------------|-----------------:|---------------:|
| 64             |                1 |              1 |
| 128            |             1,41 |              2 |
| 1024           |                4 |             16 |

Pour AdamW, on peut appliquer la racine carrée du facteur de batch ; pour SGD, une règle linéaire avec warm-up. Ce sont des règles empiriques à valider.

### 8. Graines et synchronisation

La même graine donne une initialisation identique. Les données diffèrent pour que chaque GPU contribue au gradient global. Sans `sampler.set_epoch(epoch)`, l'ordre des données reste identique entre époques. Sans `model.no_sync()`, les gradients seraient synchronisés à chaque backward, soit 8 fois au lieu d'une par pas avec accumulation 8.

## Exercice 5 : Quantification INT8 sur CPU

### 1. Résultats avec 200 images de calibration

| Variante     | Taille (Mo) | Latence (ms) | Premier appel (s) |  Top-1 |
|--------------|------------:|-------------:|------------------:|-------:|
| FP32 eager   |        94,3 |        52,69 |               0,1 |   99 % |
| FP32 compilé |        94,3 |        21,24 |              28,8 |   99 % |
| BF16 compilé |        47,2 |        24,15 |               5,4 |   99 % |
| INT8 compilé |        23,9 |         7,63 |               3,0 | 98,8 % |

### 2. Taille du modèle

94,3 / 23,9 = 3,95, proche de 4. Certains tenseurs restent en précision supérieure et il faut stocker les paramètres de quantification. `weights_mb` ne compte que les tenseurs utilisés par le graphe, contrairement au `state_dict` qui peut garder des poids FP32 inutilisés.

### 3. Latences

Le FP32 compilé est 2,48 fois plus rapide que le FP32 eager. L'INT8 est 21,24 / 7,63 = 2,78 fois plus rapide que le FP32 compilé. Cette comparaison isole mieux le gain de quantification. Le BF16 compilé est ici plus lent que le FP32 compilé. Le gain INT8 est cohérent avec VNNI, détecté à l'exercice 0, contrairement à AMX.

### 4. Précision et calibration

| Calibration INT8 |  Top-1 | Accord FP32 | Écart des logits |
|------------------|-------:|------------:|-----------------:|
| 200              | 98,8 % |      99,8 % |           0,0985 |
| 10               | 98,8 % |      99,8 % |           0,1065 |

La perte de top-1 est de 0,2 point par rapport au FP32 (une image sur 500). Le top-1 seul ne montre pas les différences de prédictions ou de logits. La calibration estime les plages des activations. Avec 200 images, les logits sont plus proches du FP32, même si le top-1 ne change pas.

### 5. Nombre de threads

| Variante     | Latence 1 thread (ms) | Latence 4 threads (ms) | Accélération |
|--------------|----------------------:|-----------------------:|-------------:|
| FP32 compilé |                 72,60 |                  21,24 |         3,42 |
| INT8 compilé |                 21,52 |                   7,63 |         2,82 |

Le gain est inférieur à 4 à cause des limites de la parallélisation. Quatre threads réduisent la latence ; moins de threads peuvent permettre de traiter plusieurs requêtes en parallèle. Les top-1 ne sont pas directement comparables (100 images contre 500).

### 6. Quantification dynamique

La quantification dynamique classique vise surtout les couches linéaires et récurrentes. ResNet-50 est principalement composé de convolutions : la quantification statique est donc plus adaptée.

## Conclusion 

### 1. Comparaison des configurations

Les tableaux suivants reprennent les cinq CSV. 

#### results_bench.csv

| tag                       | materiel        | arch     | precision | channels_last | compile | donnees   | workers | pin_memory | batch | img_s  | img_s_min | img_s_max | pic_memoire_go | compilation_s | epoque_s |
|---------------------------|-----------------|----------|-----------|---------------|---------|-----------|---------|------------|-------|--------|-----------|-----------|----------------|---------------|----------|
| ref-synth                 | NVIDIA H100 NVL | resnet50 | fp32      | False         | False   | synthetic |         |            | 64    | 740.4  | 737.7     | 740.4     | 5.95           | nan           | nan      |
| ref-raw                   | NVIDIA H100 NVL | resnet50 | fp32      | False         | False   | raw       | 3       | True       | 64    | 732.5  | 732.1     | 732.6     | 5.95           | nan           | 21.0     |
| raw-w0                    | NVIDIA H100 NVL | resnet50 | fp32      | False         | False   | raw       | 0       | True       | 64    | 190.6  | 188.5     | 192.7     | 5.95           | nan           | nan      |
| raw-w1                    | NVIDIA H100 NVL | resnet50 | fp32      | False         | False   | raw       | 1       | True       | 64    | 256.9  | 254.8     | 259.1     | 5.95           | nan           | nan      |
| raw-w2                    | NVIDIA H100 NVL | resnet50 | fp32      | False         | False   | raw       | 2       | True       | 64    | 627.4  | 522.7     | 732.1     | 5.95           | nan           | nan      |
| raw-w3                    | NVIDIA H100 NVL | resnet50 | fp32      | False         | False   | raw       | 3       | True       | 64    | 732.8  | 732.1     | 733.6     | 5.95           | nan           | nan      |
| raw-w3-nopin              | NVIDIA H100 NVL | resnet50 | fp32      | False         | False   | raw       | 3       | False      | 64    | 638.3  | 630.6     | 646.0     | 5.95           | nan           | nan      |
| small-w0                  | NVIDIA H100 NVL | resnet50 | fp32      | False         | False   | small     | 0       | True       | 64    | 281.8  | 281.1     | 282.4     | 5.95           | nan           | nan      |
| small-w3                  | NVIDIA H100 NVL | resnet50 | fp32      | False         | False   | small     | 3       | True       | 64    | 712.8  | 708.2     | 717.4     | 5.95           | nan           | nan      |
| fp32-synthetic            | NVIDIA H100 NVL | resnet50 | fp32      | False         | False   | synthetic |         |            | 64    | 739.3  | 738.2     | 740.3     | 5.95           | nan           | nan      |
| tf32-synthetic            | NVIDIA H100 NVL | resnet50 | tf32      | False         | False   | synthetic |         |            | 64    | 1684.6 | 1680.2    | 1712.0    | 5.93           | nan           | nan      |
| bf16-synthetic            | NVIDIA H100 NVL | resnet50 | bf16      | False         | False   | synthetic |         |            | 64    | 2000.3 | 2000.0    | 2000.4    | 3.29           | nan           | nan      |
| bf16-cl-synthetic         | NVIDIA H100 NVL | resnet50 | bf16      | True          | False   | synthetic |         |            | 64    | 2566.0 | 2559.3    | 2578.2    | 3.29           | nan           | nan      |
| bf16-cl-compile-synthetic | NVIDIA H100 NVL | resnet50 | bf16      | True          | True    | synthetic |         |            | 64    | 4332.0 | 4301.3    | 4391.6    | 3.07           | 47.9          | nan      |
| bf16-cl-raw-w1            | NVIDIA H100 NVL | resnet50 | bf16      | True          | False   | raw       | 1       | True       | 64    | 209.9  | 186.3     | 249.1     | 3.29           | nan           | nan      |
| bf16-cl-compile-raw-w1    | NVIDIA H100 NVL | resnet50 | bf16      | True          | True    | raw       | 1       | True       | 64    | 275.9  | 257.9     | 319.1     | 3.07           | 5.8           | nan      |
| bf16-cl-raw-w3            | NVIDIA H100 NVL | resnet50 | bf16      | True          | False   | raw       | 3       | True       | 64    | 1680.5 | 649.7     | 1830.3    | 3.29           | nan           | nan      |
| bf16-cl-compile-raw-w3    | NVIDIA H100 NVL | resnet50 | bf16      | True          | True    | raw       | 3       | True       | 64    | 3367.3 | 1847.7    | 4086.9    | 3.07           | 3.7           | nan      |
| bf16-cl-small-w1          | NVIDIA H100 NVL | resnet50 | bf16      | True          | False   | small     | 1       | True       | 64    | 336.0  | 331.6     | 502.1     | 3.29           | nan           | nan      |
| bf16-cl-compile-small-w1  | NVIDIA H100 NVL | resnet50 | bf16      | True          | True    | small     | 1       | True       | 64    | 364.0  | 361.6     | 540.7     | 3.07           | 5.8           | nan      |
| bf16-cl-small-w3          | NVIDIA H100 NVL | resnet50 | bf16      | True          | False   | small     | 3       | True       | 64    | 1504.8 | 1457.5    | 1546.9    | 3.29           | nan           | nan      |
| bf16-cl-compile-small-w3  | NVIDIA H100 NVL | resnet50 | bf16      | True          | True    | small     | 3       | True       | 64    | 2185.7 | 1186.7    | 4285.2    | 3.07           | 5.3           | nan      |

#### results_ddp.csv

| tag                   | materiel  | processus | noeuds | backend | precision | bf16_hook | donnees   | accumulation | batch_par_processus | batch_effectif | pas_ms | img_s |
|-----------------------|-----------|-----------|--------|---------|-----------|-----------|-----------|--------------|---------------------|----------------|--------|-------|
| l4-x1                 | NVIDIA L4 | 1         | 1      | nccl    | bf16      | False     | synthetic | 1            | 64                  | 64             | 136.7  | 468.1 |
| l4-x2                 | NVIDIA L4 | 2         | 2      | nccl    | bf16      | False     | synthetic | 1            | 64                  | 128            | 865.8  | 147.8 |
| l4-x2-bf16hook        | NVIDIA L4 | 2         | 2      | nccl    | bf16      | True      | synthetic | 1            | 64                  | 128            | 463.2  | 276.3 |
| l4-x1-accum8          | NVIDIA L4 | 1         | 1      | nccl    | bf16      | False     | synthetic | 8            | 64                  | 512            | 1037.0 | 493.8 |
| l4-x2-accum8-bf16hook | NVIDIA L4 | 2         | 2      | nccl    | bf16      | True      | synthetic | 8            | 64                  | 1024           | 1358.9 | 753.5 |

#### results_maxbatch.csv

| tag           | materiel        | precision | channels_last | batch_max |
|---------------|-----------------|-----------|---------------|-----------|
| ref-maxbatch  | NVIDIA H100 NVL | fp32      | False         | 1128      |
| maxbatch-bf16 | NVIDIA H100 NVL | bf16      | True          | 2200      |

#### results_quant.csv

| tag      | variante   | threads | calibration | taille_mo | latence_ms | premier_appel_s | top1_val | accord_fp32 | ecart_logits | n_val |
|----------|------------|---------|-------------|-----------|------------|-----------------|----------|-------------|--------------|-------|
| calib200 | fp32-eager | 4       |             | 94.3      | 52.69      | 0.1             | 0.99     | 1.0         | 0.0          | 500   |
| calib200 | fp32       | 4       |             | 94.3      | 21.24      | 28.8            | 0.99     | 1.0         | 0.0          | 500   |
| calib200 | bf16       | 4       |             | 47.2      | 24.15      | 5.4             | 0.99     | 1.0         | 0.0242       | 500   |
| calib200 | int8       | 4       | 200         | 23.9      | 7.63       | 3.0             | 0.988    | 0.998       | 0.0985       | 500   |
| calib10  | int8       | 4       | 10          | 23.9      | 9.21       | 8.5             | 0.988    | 0.998       | 0.1065       | 500   |
| threads1 | fp32       | 1       |             | 94.3      | 72.6       | 10.3            | 0.98     | 1.0         | 0.0          | 100   |
| threads1 | int8       | 1       | 200         | 23.9      | 21.52      | 8.2             | 0.97     | 0.99        | 0.1129       | 100   |

#### results_train.csv

| tag  | materiel        | epoque | precision | channels_last | compile | donnees | workers | epoque_s | img_s | top1_val |
|------|-----------------|--------|-----------|---------------|---------|---------|---------|----------|-------|----------|
| best | NVIDIA H100 NVL | 0      | bf16      | True          | True    | raw     | 3       | 54.7     | 235.1 | 0.986    |
| best | NVIDIA H100 NVL | 1      | bf16      | True          | True    | raw     | 3       | 16.5     | 781.4 | 0.994    |

Les pics mémoire et temps d'époque ne sont pas mesurés en DDP ni en inférence. Pour `train.py`, le pic mémoire n'a pas été mesuré. En inférence, la taille des poids n'est pas le pic mémoire. Le matériel est le CPU d'arcadia-slurm-node-3 et les données de validation sont small. Le débit estimé à batch 1 vaut 1000 / latence_ms (pas une mesure directe).

| Configuration | Threads | Calibration | Débit estimé (img/s) |
|---------------|--------:|------------:|---------------------:|
| fp32-eager    |       4 |          \- |                 19.0 |
| fp32          |       4 |          \- |                 47.1 |
| bf16          |       4 |          \- |                 41.4 |
| int8          |       4 |         200 |                131.1 |
| int8          |       4 |          10 |                108.6 |
| fp32          |       1 |          \- |                 13.8 |
| int8          |       1 |         200 |                 46.5 |

### 2. Écart à l'accélération idéale en DDP

Sans optimisation, S = 0,316 au lieu de 2. La communication domine : 879,9 ms pour l'all-reduce contre 136,7 ms par pas sur une L4. Le chargement n'intervient pas ici car les données sont synthétiques. Le rang le plus lent impose le rythme, mais le coût de synchronisation ne peut pas être isolé avec ces mesures. Avec compression et accumulation, S atteint 1,53 (76,3 % d'efficacité).

### 3. Recommandations

Pour l'entraînement, je choisirais un H100 NVL, BF16, channels_last, raw, 3 workers et pin_memory, avec torch.compile si l'entraînement est assez long. Le benchmark atteint 3 367,3 img/s pour 3,07 Go et la deuxième époque dure 16,5 s contre 21 s en FP32. Les deux L4 sont fortement limitées par le réseau.

Pour l'inférence, je choisirais l'INT8 compilé avec 200 images de calibration et 4 threads : 3,95 fois plus léger et 2,78 fois plus rapide que le FP32 compilé, avec seulement 0,2 point de perte de top-1.
