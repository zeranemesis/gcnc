# GCNC Motion pour Windows • 0.18.0-motion.1

## Résultats sur 11 images

Les 5 ISO GameCube et les 6 images 3DS ont été restaurées et comparées à leurs originaux par SHA-256. Les trois régions de Cubic Ninja partagent une archive. Les tailles incluent index et métadonnées, hors logiciel. Un Mo vaut un million d’octets. La réduction porte sur les images brutes, le supplément sur Vision.

| Jeu | Brut Mo | Vision Mo | Motion Mo | Supplément Mo | Réduction | Compression s | Extraction s | Extraction Mio/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Donkey Konga 2 | 327,59 | 188,60 | 188,60 | 0,00 | 42,43 % | 9,18 | 2,45 | 127,6 |
| Zelda Four Swords | 485,35 | 283,37 | 258,88 | 24,49 | 46,66 % | 14,44 | 4,03 | 115,0 |
| Donkey Kong Jungle Beat | 693,24 | 590,17 | 545,86 | 44,30 | 21,26 % | 20,46 | 4,23 | 156,5 |
| Mario Kart Double Dash | 607,51 | 346,17 | 346,04 | 0,13 | 43,04 % | 35,70 | 5,78 | 100,2 |
| Mario Party 4 | 607,34 | 436,50 | 400,14 | 36,36 | 34,12 % | 17,84 | 4,07 | 142,2 |
| GameCube | 2721,04 | 1844,80 | 1739,53 | 105,28 | 36,07 % | 97,63 | 20,55 | 126,2 |
| Cubic Ninja | 402,65 | 46,17 | 46,17 | 0,00 | 88,53 % | 11,28 | 8,28 | 46,4 |
| Dog School | 134,22 | 44,60 | 44,60 | 0,00 | 66,77 % | 2,46 | 1,24 | 103,5 |
| Luxor | 134,22 | 47,85 | 47,85 | 0,00 | 64,35 % | 2,03 | 1,42 | 90,1 |
| Shifting World | 134,22 | 39,29 | 39,29 | 0,00 | 70,73 % | 3,23 | 1,49 | 85,7 |
| 3DS | 805,31 | 177,90 | 177,90 | 0,00 | 77,91 % | 19,00 | 12,43 | 61,8 |
| Ensemble | 3526,35 | 2022,71 | 1917,43 | 105,28 | 45,63 % | 116,62 | 32,98 | 102,0 |

Mesures ponctuelles sur un PC Windows sous charge variable. Encodage x64 avec 8 fils, extraction GameCube x64 avec 8 fils et 3DS x86 avec 4 fils. Les durées de Cubic Ninja cumulent les trois extractions. Le débit global divise les octets bruts par le temps cumulé. Jungle Beat a fourni des données d’entraînement au modèle vidéo. Zelda et Mario Kart ont servi à l'évaluation. Ce corpus ne représente pas tous les jeux.

## Lectures ciblées depuis la DLL x64

Chaque série comporte six ouvertures avec 160 lectures de 64 Kio par ouverture, réparties sur les blocs vidéo admissibles, avec aussi des blocs de type 0 sur Mario Party 4. Chaque lecture est comparée aux octets originaux. Les chiffres donnent 10 Mio divisés par la durée médiane des lectures, hors ouverture. Le cache système reste actif. Des compilations ont concurrencé les mesures. Aucun essai en émulateur ne garantit la fluidité en jeu.

| Jeu | Série 1 Mio/s | Série 2 Mio/s | Série 3 Mio/s |
|---|---:|---:|---:|
| Zelda Four Swords | 9,36 | 14,93 | 14,27 |
| Donkey Kong Jungle Beat | 21,56 | 24,02 | 26,35 |
| Mario Kart Double Dash | 24,58 | 31,05 | 27,34 |
| Mario Party 4 | 25,81 | 48,80 | 43,97 |

## Fonctionnement et limites

Motion conserve les prédicteurs neuronaux de Vision. Une étape supplémentaire recherche des suites de bits identiques dans les deux blocs vidéo précédents du lot de blocs uniques. La programmation dynamique minimise les octets parmi les choix testés. Un bloc temporel ne dépend que d’une base indépendante, sans chaîne. Cela limite le travail supplémentaire lors d’une lecture isolée. Le décodage utilise des opérations entières sur CPU. Cette étape de copie est algorithmique. Les six images 3DS donnent les mêmes archives que le mode Archive.

GCA8 exige le nouveau lecteur si des références temporelles sont émises. Les échantillons Expert et Vision restent lisibles. Conserver le lecteur avec les archives. Pour privilégier la lecture directe, comparer aussi le mode archive sur la machine cible.

L’objectif de 80 % autorise au plus 705 269 717 octets pour ce corpus. Motion en occupe 1 917 430 786. Même supprimer fictivement toute la vidéo de type 15 ne suffirait pas. Les données déjà comprimées offrent peu de répétitions exactes. Une technique sans perte ne peut garantir un taux fixe sur toute entrée.

## Utilisation dans PowerShell depuis le dossier décompressé

Choisir un nom de sortie libre et conserver l’original ainsi qu’une sauvegarde indépendante. Comparer les deux empreintes avant tout archivage définitif.

```powershell
.\Test-Motion.ps1 -Architecture x64
.\x64\gcnc.exe motion jeu.gcnc 8 jeu.iso
.\x64\gcnc.exe extract jeu.gcnc retour.iso 0 8
Get-FileHash -LiteralPath jeu.iso,retour.iso -Algorithm SHA256
python source/tools/compare_expert.py x64/gcnc.exe jeu.iso --motion --runs 3
```

La dernière commande est facultative et demande Python. L’index 0 sélectionne le premier fichier. Le dossier x86 contient la version 32 bits de la ligne de commande. Le fichier mesures.json fournit les temps en secondes et les empreintes des archives. Chaque paire des séries de lecture contient le temps écoulé et le temps processeur.

## Vérifications

66 tests Rust réussis, un ignoré. Le test synthétique Motion rejette six altérations sur chacune des deux versions Windows. Les versions x86 et x64 produisent une archive identique sur Zelda et sur le test synthétique. Les six images 3DS encodées en x64 ont été restaurées en x86. Le test ARM64 Linux sous QEMU porte sur l’échantillon synthétique. Aucune validation sur téléphone Android ni sur un second PC physique. Les contrôles détectent des erreurs et ne réparent aucune donnée. Le manifeste SHA256.txt permet de contrôler le contenu du paquet à partir d’une copie de confiance.
