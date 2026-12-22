# GCNC Vision pour Windows

Le mode expérimental `vision` privilégie la taille sur les jeux GameCube contenant des vidéos THP. Pour la lecture directe, utiliser `archive` si la latence est prioritaire. Vision garde le chemin Archive sur les images 3DS. Sur chaque flux vidéo éligible, le modèle est utilisé uniquement si sa sortie est plus courte. Le logiciel est utilisable sans GPU.

## Résultats sur le corpus mixte inchangé

Onze images sont réparties en neuf archives. Les trois régions de Cubic Ninja sont regroupées dans le même ordre que lors des essais précédents. Les tailles en octets comprennent les index et les métadonnées des archives. Elles excluent le logiciel.

| Jeu | Source | Archive | Vision | Gain supplémentaire | Réduction totale |
|---|---:|---:|---:|---:|---:|
| Cubic Ninja | 402 653 184 | 46 174 689 | 46 174 689 | 0 | 88,53 % |
| DK2 | 327 593 532 | 188 598 478 | 188 598 478 | 0 | 42,43 % |
| Dog School | 134 217 728 | 44 596 542 | 44 596 542 | 0 | 66,77 % |
| Luxor | 134 217 728 | 47 845 907 | 47 845 907 | 0 | 64,35 % |
| Shifting World | 134 217 728 | 39 287 476 | 39 287 476 | 0 | 70,73 % |
| Zelda | 485 347 160 | 303 457 371 | 283 367 415 | 20 089 956 | 41,62 % |
| DKJB | 693 242 720 | 638 229 539 | 590 166 559 | 48 062 980 | 14,87 % |
| MK | 607 514 176 | 353 059 985 | 346 174 715 | 6 885 270 | 43,02 % |
| MP4 | 607 344 632 | 436 497 542 | 436 497 542 | 0 | 28,13 % |
| Total | 3 526 348 588 | 2 097 747 529 | 2 022 709 323 | 75 038 206 | 42,64 % |

DK2 désigne Donkey Konga 2, DKJB Donkey Kong Jungle Beat, MK Mario Kart Double Dash, MP4 Mario Party 4 et Zelda Four Swords. Les SHA-256 des fichiers restaurés ont été comparés aux originaux. Les essais sur Donkey Kong Jungle Beat incluent des données d’entraînement. Les jeux Zelda et Mario Kart étaient réservés à l’évaluation de ces modèles vidéo.

## Comparaisons séparées

- Les neuf images 3DS de Cubic Ninja, Puzzler Mind Gym et Puzzler World 2012 et 2013 totalisent 1 207 959 552 octets. Quatre archives par titre occupent ensemble 224 768 484 octets, soit 81,39 % de réduction par rapport aux images brutes et 35,44 % par rapport aux ZIP. Les archives séparées occupent 324 433 419 octets. Les neuf extractions Windows x86 ont été comparées aux images sources après compression x64. Le mode Archive obtenait déjà ces tailles dans le même ordre. Le classement régional change légèrement la taille de Cubic Ninja entre les deux séries.
- Deux ISO de Mario Kart totalisant 1 215 017 872 octets passent de 355 877 181 à 348 991 911 octets, soit 71,28 % de réduction totale. Les deux originaux ont été restaurés et vérifiés.
- Ces essais recouvrent une partie du corpus mixte. Leurs gains ne se cumulent pas.

## Débit et sûreté

Avec la DLL x64, six passages de 160 lectures de 64 Kio ciblant les vidéos ont donné 42,03 Mio/s sur Zelda et 44,78 Mio/s sur la première image de la paire Mario Kart. Le mode Archive atteint 171,76 Mio/s sur les mêmes positions de Mario Kart. Chaque passage ouvre un nouveau lecteur. Les caches du système peuvent intervenir. Les données lues ont été comparées aux images source. Deux travailleurs supplémentaires au maximum traitent les blocs indépendants d’une même demande. La consommation CPU augmente.

Le fichier mesures.json contient les tailles et les temps bruts. Les champs seconds et extract sont les durées de compression et de restauration en secondes, y compris les écritures. La charge externe très variable rend les comparaisons de temps isolées incertaines. Dans reads, chaque couple indique le temps réel et le temps CPU en secondes pour 10 Mio de lecture. Cvision désigne le modèle à deux tables livré ici.

Windows x64 et x86 ont produit exactement la même archive Zelda. Le test vidéo synthétique a aussi été reproduit sous Linux ARM64 émulé. Les lecteurs x86 et x64 ont rejeté chacun six altérations du test synthétique. Les tests Rust comptent 64 succès et un export de trace GPU ignoré. Aucun essai Android physique de cette version.

## Utilisation

Employer des chemins de sortie libres. Pour relire une archive GCA7 sur un autre ordinateur, conserver cette version ou une version compatible. Les anciens lecteurs Archive ne savent pas décoder les nouveaux blocs. Toujours vérifier l’empreinte après restauration et garder une sauvegarde indépendante. La détection de corruption ne répare pas les données.

```powershell
.\Test-Vision.ps1 -Architecture x64
.\x64\gcnc.exe vision jeu.gcnc 8 jeu.iso
.\x64\gcnc.exe extract jeu.gcnc retour.iso 0 8
Get-FileHash -LiteralPath jeu.iso,retour.iso
```

Pour regrouper plusieurs éditions, ajouter leurs chemins à la commande de compression. Les indices d’extraction commencent à 0. Le script de comparaison nécessite Python 3.11 ou plus récent.

```powershell
python source/tools/compare_expert.py x64/gcnc.exe jeu.iso --vision --runs 3
```

## Détails techniques

Deux classifieurs à deux couches cachées ReLU de 64 neurones ont été entraînés sur RTX 4070 SUPER, avec 454 082 154 et 220 621 348 symboles. Ils apprennent la distribution des symboles de Huffman selon la composante, la bande de fréquence, les tailles précédentes et la densité du bloc précédent. Les sorties pour les 272 contextes sont quantifiées sur une somme de 4 096 et intégrées au lecteur. Les amplitudes et la fin du flux sont conservées exactement. Le modèle sélectionné et les tables figées sont liés à la version GCA7. Le calcul du codec est entier, le réentraînement GPU ne garantit pas les mêmes poids.

Les sources et les tables nécessaires à la compilation sont fournies. Depuis source, utiliser `cargo build --release --locked`. Les binaires fournis emploient CARGO_PROFILE_RELEASE_LTO=false et CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8. Les scripts d’entraînement sont réservés au développement et demandent des données locales. Le numéro de version Cargo est hérité du projet initial.
