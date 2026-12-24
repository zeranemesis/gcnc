# Native Neuro 0.26.0 — Notes de version

**GCNC s'appelle maintenant Native Neuro.** Le programme devient `native-neuro.exe`. Les archives gardent l'extension `.gcnc`, et les
fonctions de la bibliothèque C gardent leur nom `gcnc_…`. Les anciennes archives restent lisibles.

**Compresseur neuronal sans perte (`GC14` / NCM v5 révisé)**

Les versions 0.24 et 0.25 étaient des essais. Voir aussi les [nouveautés de la 0.24](RELEASE-NOTES-0.24.0.md), toutes conservées.

## Économie moyenne sur une bibliothèque

Tirage régulier dans des listes triées par nom (un jeu sur six pour la N64, un sur quatre-vingts pour la DS), sans choisir les jeux.
Moyenne simple, avec la 0.26 :

| Console | Jeux | Économie moyenne | Meilleur | Moins bon |
|---|---:|---:|---:|---:|
| Nintendo 64 | 54 | **39.1 %** | 78 % | 7 % |
| Nintendo DS | 48 | **59.9 %** | 97 % | 17 % |

Les archives de ce tirage ont été relues par le programme à la création, mais les jeux n'ont pas été extraits un par un.
Dans les jeux les moins réduits, ce sont surtout des vidéos (Bink, VX, MODS) et du son déjà compressés avec perte.

## Nouveau depuis la 0.25 : tri des données déballées

Les fichiers déballés d'un jeu (3DS, GameCube, Nintendo 64, DS) étaient compressés dans l'ordre du disque. Ils sont maintenant triés
(`src/kinds.rs`) :

1. Les morceaux qui se répètent forment des familles et restent ensemble.
2. Les familles de même nature (images, modèles, textes, programmes…) se suivent, d'après de simples statistiques entières.
3. Un bloc fait 2 Mio. Il continue jusqu'à 7 Mio seulement si la suite répète ce qu'il contient déjà.

Le tri se fait par tranches de 64 Mio, pour que la lecture n'ait besoin que d'une ou deux tranches à la fois. En lecture directe
(`latency`, comme un émulateur), les blocs communs sont décodés à plusieurs et gardés en mémoire, jusqu'à 96 Mio.

Une mesure par jeu et par version, à la suite sur le même Intel N100. Les jeux du tableau sont restitués à l'octet près par les deux versions.

| Jeu | Original (Mo) | Avant (Mo) | **Maintenant (Mo)** | Compression | Extraction |
|---|---:|---:|---:|---:|---:|
| Mario Party - Island Tour (3DS) | 536.9 | 183.7 | **170.8** | 219.9 → 225.0 s | 84.4 → 83.9 s |
| Mario Party 4 (GameCube) | 607.3 | 229.1 | **223.0** | 300.9 → 296.3 s | 115.4 → 111.0 s |
| Kirby Air Ride (GameCube) | 676.3 | 510.9 | **510.9** | 469.3 → 456.9 s | 187.8 → 187.5 s |
| Perfect Dark (N64) | 33.6 | 24.9 | **24.3** | 40.3 → 41.6 s | 16.6 → 16.9 s |
| Bug's Life, A (N64) | 12.6 | 8.8 | **8.5** | 20.2 → 22.5 s | 8.4 → 8.9 s |
| Iggy's Reckin' Balls (N64) | 8.4 | 3.2 | **3.0** | 7.1 → 7.8 s | 2.7 → 3.3 s |
| NBA Live 2000 (N64) | 16.8 | 11.19 | **11.23** | 18.3 → 19.6 s | 8.0 → 7.8 s |

Inazuma Eleven GO - Wildfire (3DS, 4 295 Mo) passe de 2 178.4 à 2 116.0 Mo. Son archive a été relue par le programme à la création, mais
le jeu n'a pas été extrait à part, et les temps des deux versions ne sont pas comparables.

Sur dix jeux N64 tirés à intervalle régulier, six ne changent pas, trois gagnent de 2.7 à 5.2 % et un perd 0.4 %. Les jeux DS essayés
ne changent presque pas : ils ont peu de données compressées. Trier aussi les données qui n'étaient pas compressées n'a rien apporté
sur sept jeux GameCube.

## Nouveau depuis la 0.25 : jeux Mario & Luigi et programmes 3DS

1. **Archives `BG4`** (Mario & Luigi sur 3DS) : leurs fichiers compressés sont déballés puis reconstruits à l'octet près (`src/blz.rs`).
   Le programme d'origine est rejoué : aucune erreur sur les 2,7 millions de choix contrôlés, et les 2 492 fichiers des deux extraits
   ci-dessous sont reproduits sans correction.
2. **Programme principal des jeux 3DS** (`.code`) : il est compressé dans 17 des 20 jeux examinés. Les 11 essayés sont reproduits avec
   moins de 10 octets de réglage chacun.

| Données | Original (Mo) | Avant (Mo) | **Maintenant (Mo)** | Compression | Extraction |
|---|---:|---:|---:|---:|---:|
| Mario & Luigi - Superstar Saga, extrait de 100 Mio | 104.9 | 65.0 | **43.7** | 92.0 → 96.9 s | 46.7 → 39.6 s |
| Mario & Luigi - Paper Jam, extrait de 100 Mio | 104.9 | 75.6 | **60.8** | 62.8 → 58.1 s | 29.6 → 24.1 s |
| Mario & Luigi - Paper Jam, jeu entier | 536.9 | 348.9 | **281.4** | 395.4 → 404.8 s | 180.6 → non mesurée |

Les extraits et le jeu entier sont restitués à l'octet près. L'extraction du jeu entier a pris 437 s, mais le PC manquait alors de mémoire
et faisait d'autres travaux : ce temps n'est pas comparable et reste à refaire. « Superstar Saga » et « Dream Team » n'ont pas été
mesurés en entier.

## Nouveau depuis la 0.25 : Nintendo 3DS

1. **Archives des studios** (`src/studio_lz.rs`), déballées puis reconstruites à l'octet près : Level-5 (Inazuma Eleven), Good-Feel
   (Kirby's Extra Epic Yarn) et CRI `CRILAYLA` (Mario & Sonic). Le programme d'origine est rejoué : aucune correction n'a été
   nécessaire sur 8,4 millions de choix Level-5 et 3,5 millions de choix Good-Feel ; environ un choix sur 500 pour CRI.
2. **Yaz0 et LZ11** : trois autres programmes d'origine sont reconnus (Mario Kart 7, Zelda A Link Between Worlds, Kirby Planet Robobot).
3. **Blocs communs** : les fichiers déballés d'un jeu partagent de grands blocs, au lieu d'un petit bloc chacun.
4. **Son** : les flux DSP et IMA qui ont un en-tête (3DS, Wii, DS) sont suivis par leur décodeur exact et trois neurones linéaires.

Quatre jeux entiers, une mesure par jeu et par version, à la suite sur un Intel N100 (4 cœurs), lecture sur le disque réseau. « Avant »
est la 0.26 sans ces changements. Les jeux sont restitués à l'octet près par les deux versions. La taille d'origine compte le
remplissage vide de la cartouche. La mesure « Avant » de Mario Party vient d'une série prise plus tôt le même jour.

| Jeu | Original (Mo) | Avant (Mo) | **Maintenant (Mo)** | Économie | Compression | Extraction |
|---|---:|---:|---:|---:|---:|---:|
| Zelda - A Link Between Worlds | 1073.7 | 474.1 | **397.1** | 63.0 % | 803.7 → 598.8 s | 273.5 → 276.9 s |
| Mario & Sonic - Rio 2016 | 1073.7 | 681.2 | **569.6** | 46.9 % | 645.9 → 563.9 s | 265.2 → 251.4 s |
| Mario Party - The Top 100 | 536.9 | 264.6 | **256.5** | 52.2 % | 347.5 → 290.4 s | 144.3 → 127.9 s |
| Kirby Battle Royale | 536.9 | 250.3 | **238.2** | 55.6 % | 128.4 → 113.4 s | 49.0 → 51.3 s |

## Nouveau depuis la 0.25 : bibliothèques de petits jeux

`native-neuro folder` met les petits jeux (NES, SNES, Game Boy, Mega Drive…, 4 Mio au plus) dans une seule archive, les jeux semblables
côte à côte dans de longs blocs. Les jeux dans un `.zip` sont acceptés : l'archive garde le jeu, pas le zip. Les sous-dossiers sont lus.
`native-neuro extract-all <archive> <dossier>` rend tous les jeux.

| Dossier | Jeux | Taille des jeux (Mo) | Fichiers sources (Mo) | **Archive (Mo)** | Économie sur les jeux | Économie sur les fichiers |
|---|---:|---:|---:|---:|---:|---:|
| NES (`.nes`) | 3 537 | 723.9 | 723.9 | **124.6** | 82.8 % | 82.8 % |
| SNES (`.zip`) | 954 | 1 547.6 | 909.4 | **695.8** | 55.0 % | 23.5 % |

Les 3 537 jeux NES ont été extraits et comparés aux originaux : tous identiques. Ce dossier contient beaucoup de versions d'un même jeu
(régions, traductions, modifications), d'où ce résultat. Sur la SNES, la plupart des jeux
n'ont qu'une version, et beaucoup de cartouches sont déjà compressées. Six jeux trop gros ou sans extension ont leur propre archive.
À quatre fils, la création avec contrôle a pris 4 min 44 pour la NES et 20 min 54 pour la SNES.

Ce qui sert dans ces bibliothèques :

1. **Regroupement** : les jeux qui ont le plus en commun forment des familles, qui restent entières autant que possible dans
   un bloc de 8 Mio. C'est le plus gros gain sur la NES (137.2 → 124.7 Mo).
2. **Images** : une entrée du mélangeur neuronal voit les pixels voisins dans les plans de bits des tuiles (8×8) de la NES et de la Super Nintendo,
   au lieu des seuls octets précédents.
3. **Son BRR** de la Super Nintendo : le décodeur exact est suivi, comme pour les sons DSP et IMA.
4. **RNC** : les flux sont déballés aussi dans les bibliothèques. Ils sont dans 95 des 948 jeux SNES examinés.

Sans ces quatre points, les mêmes dossiers donnaient 139.0 et 751.7 Mo, en 4 min 46 et 20 minutes environ.

## Nouveau depuis la 0.25 : flux RNC

Les flux **RNC ProPack** (méthodes 1 et 2), courants sur Nintendo 64, sont déballés puis reconstruits à l'octet près
(`src/rnc.rs`). Le programme d'origine est rejoué, d'après l'étude publiée dans
[rnc_propack_source](https://github.com/lab313ru/rnc_propack_source). Sur huit cartouches, les 31 176 flux trouvés sont tous
reproduits avec un seul octet de réglage chacun. RNC occupe plus de 5 % de l'image dans 29 des 324 images N64 examinées.

Une mesure par jeu, Intel N100, 4 cœurs, lecture sur le disque réseau. Les 8 jeux sont restitués à l'octet près. Ils sont
choisis parmi ceux qui contiennent du RNC : ce n'est pas une moyenne de bibliothèque.

| Jeu | Original (Mo) | 0.25 (Mo) | **0.26 (Mo)** | Compression 0.25 → 0.26 | Extraction 0.25 → 0.26 |
|---|---:|---:|---:|---:|---:|
| Duke Nukem 64 (USA) | 8.4 | 7.0 | **5.9** | 13.2 → 15.4 s | 5.8 → 6.8 s |
| Iggy's Reckin' Balls (USA) | 8.4 | 3.7 | **3.1** | 3.2 → 5.7 s | 1.6 → 2.7 s |
| Armorines - Project S.W.A.R.M. (USA) | 16.8 | 12.6 | **11.1** | 16.5 → 18.0 s | 7.0 → 8.3 s |
| Bug's Life, A (USA) | 12.6 | 10.4 | **8.8** | 14.2 → 18.7 s | 6.2 → 8.6 s |
| Turok - Dinosaur Hunter (U) (V1.2) [!] | 8.4 | 7.1 | **6.2** | 11.8 → 10.8 s | 4.9 → 5.1 s |
| Tom Clancy's Rainbow Six (USA) | 16.8 | 12.9 | **10.9** | 14.3 → 22.2 s | 6.7 → 9.7 s |
| WWF - War Zone (USA) | 12.6 | 10.7 | **9.4** | 14.5 → 22.6 s | 6.1 → 10.4 s |
| Knockout Kings 2000 (USA) | 16.8 | 11.8 | **10.6** | 14.7 → 17.4 s | 7.2 → 8.2 s |

La plupart de ces jeux prennent plus de temps : une fois déballées, leurs données sont jusqu'à trois fois plus grosses.

## Nouveau depuis la 0.25 : flux RefPack

Les flux **RefPack** (`10 FB`) des jeux Electronic Arts sont aussi déballés puis reconstruits à l'octet près (`src/refpack.rs`).
Sur huit cartouches, 9 542 flux ont été essayés et tous sont reproduits, plus de 98 % sans aucune correction. RefPack occupe
25 à 57 % de l'image dans 11 des 324 images N64 examinées. Aucun flux n'a été trouvé dans 53 disques GameCube ni dans 152 jeux DS.

| Jeu | Original (Mo) | 0.25 (Mo) | **0.26 (Mo)** | Compression 0.25 → 0.26 | Extraction 0.25 → 0.26 |
|---|---:|---:|---:|---:|---:|
| Supercross 2000 (USA) | 16.8 | 13.4 | **12.1** | 15.3 → 20.3 s | 6.6 → 10.2 s |
| NHL 99 (USA) | 12.6 | 11.1 | **10.5** | 14.2 → 11.1 s | 5.8 → 5.2 s |
| NBA Live 2000 (USA) | 16.8 | 11.5 | **11.2** | 17.9 → 17.1 s | 7.4 → 8.4 s |
| World Cup 98 (USA) | 12.6 | 10.6 | **9.5** | 10.5 → 13.0 s | 5.1 → 6.2 s |
| FIFA 99 (USA) | 16.8 | 12.9 | **12.7** | 11.6 → 12.7 s | 5.6 → 6.2 s |
| WCW Mayhem (USA) | 16.8 | 12.1 | **11.5** | 17.8 → 19.3 s | 7.5 → 8.4 s |

## Nouveautés de la 0.25

1. **Son** : des neurones linéaires, entraînés à chaque échantillon, suivent maintenant le décodeur de chaque format :
   - ADX (CRI), en mono et en stéréo ;
   - flux de disque DTK (`.adp`) ;
   - trames de 8 octets (DSP) et de 9 octets (N64, JAudio) ;
   - échantillons PCM 8 et 16 bits, dans les deux ordres d'octets, en mono et en stéréo.
2. **Formats LZ des disques GameCube**, sans signature, déballés puis reconstruits à l'octet près (`src/disc_lz.rs`) :
   - LZSS d'Okumura (F-Zero GX, Super Monkey Ball) ;
   - archives de Mario Party ;
   - PRS (Sonic Adventure 2 Battle, Sonic Heroes).
   L'encodeur d'origine est rejoué. Sur les disques essayés, LZSS et Mario Party ne demandent aucune correction.
3. **Modèle général** : colonnes de deux octets, 24 tailles d'enregistrement reconnues au lieu de 16.

## Compatibilité

- Les archives `GC12` et antérieures restent lisibles.
- **Les archives `GC13`, produites par la version d'essai 0.24, sont refusées** avec un message clair. Extrayez-les avec la 0.24.
- Les versions antérieures à la 0.25 ne lisent pas `GC14`. La 0.25 ne lit pas les archives 0.26 qui utilisent les nouveautés ci-dessus.

## Mesures de la 0.25

Sept jeux entiers lus directement sur le disque réseau, sur un Intel N100 (4 cœurs), une seule mesure par jeu. Chaque jeu a
été restauré et comparé octet par octet à l'original : 7 sur 7 identiques. Les six premiers temps de la 0.24 viennent
d'une série précédente ; ceux de Super Monkey Ball ont été pris à la suite.

| Jeu | Original (Mo) | 0.24 (Mo) | **0.25 (Mo)** | Compression 0.24 → 0.25 | Extraction 0.24 → 0.25 |
|---|---:|---:|---:|---:|---:|
| Donkey Konga | 263.0 | 208.8 | **204.2** | 295.0 → 311.7 s | 124.2 → 126.1 s |
| Crazy Taxi | 159.2 | 70.0 | **66.5** | 101.2 → 102.2 s | 50.8 → 49.1 s |
| WARIO WORLD | 271.1 | 166.5 | **160.7** | 258.9 → 252.7 s | 105.4 → 105.3 s |
| Animal Kororo (Europe) (En,Fr,De,Es,It) | 33.6 | 9.0 | **8.9** | 14.5 → 17.6 s | 6.6 → 6.7 s |
| Shrek le Troisieme (France) | 33.6 | 17.6 | **17.5** | 19.3 → 20.4 s | 8.4 → 8.5 s |
| Gauntlet Legends (USA) | 16.8 | 11.8 | **11.7** | 20.5 → 22.2 s | 8.9 → 9.1 s |
| Super Monkey Ball | 583.4 | 259.4 | **223.8** | 425.8 → 424.3 s | 204.5 → 185.7 s |

Sur 96 Mo de blocs tirés de 29 autres jeux, après déballage, l'économie moyenne passe de 40,3 % à 41,7 %. Le temps processeur
change de +2 % à la compression et de −3 % à l'extraction. Sur les mêmes blocs mis bout à bout par jeu, `xz -9e` économise 38,2 %
et `brotli -q 11` 38,6 %.

Repérage des flux LZ sur des disques entiers : F-Zero GX, 586 flux et 207 Mo ; Sonic Adventure 2 Battle, 1 770 et 177 Mo ;
Mario Party 4, 9 110 et 195 Mo ; Sonic Heroes, 12 209 et 148 Mo ; Super Monkey Ball, 300 et 24 Mo. Une fois déballés, ils donnent environ deux
fois plus de données à traiter.

Quatre grands disques entiers, une mesure par jeu et par version, prises à la suite sur le même PC. Les 4 jeux sont restitués à
l'octet près par les deux versions.

| Jeu | Original (Mo) | 0.24 (Mo) | **0.26 (Mo)** | Économie | Compression 0.24 → 0.26 | Extraction 0.24 → 0.26 |
|---|---:|---:|---:|---:|---:|---:|
| Mario Party 4 | 607.3 | 292.6 | **240.7** | 60.4 % | 260.3 → 263.3 s | 118.3 → 98.7 s |
| Sonic Heroes | 1348.7 | 896.1 | **822.2** | 39.0 % | 1236.3 → 1189.1 s | 509.0 → 496.5 s |
| Sonic Adventure 2 Battle | 1451.3 | 1006.4 | **912.0** | 37.2 % | 1375.6 → 1287.4 s | 577.6 → 547.4 s |
| F-Zero GX | 1542.2 | 1205.3 | **1096.5** | 28.9 % | 1705.2 → 1601.8 s | 687.5 → 646.1 s |

## Limites

- Metroid Prime 2 (LZO), Viewtiful Joe et Sonic Riders gardent leurs données compressées telles quelles.
- GitHub exécute les 135 tests sous Windows x64, Linux x64 et macOS ARM64, avec et sans instructions SIMD. Les versions WebAssembly, Android
  et 32 bits sont compilées, mais pas exécutées.
- Les autres limites de la 0.24 restent valables.
