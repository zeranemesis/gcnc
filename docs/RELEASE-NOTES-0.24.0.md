# GCNC 0.24.0 — Notes de version

**Compresseur neuronal sans perte (`GC13` / NCM v5)**

## Nouveautés

1. **Moteur NCM v5 (`src/ncm5.rs`)** : toujours un réseau logistique en entiers, appris en ligne,
   sans LZ77 et sans poids embarqués. Six contextes hachés, deux contextes directs et un mélangeur
   à 16 voies. Le même code sert à compresser et à décompresser.
2. **Son ADPCM** : les blocs IMA (DS) suivent le pas du décodeur et une prédiction linéaire apprise
   en ligne. Les blocs DSP (GameCube) suivent l'échelle de leur trame.
3. **Flux compressés des cartouches**, déballés puis reconstruits à l'octet près :
   - N64 : `MIO0`, `Yay0`, `Yaz0`, gzip, zlib et DEFLATE sans en-tête, dans les trois ordres d'octets ;
   - DS et GBA : `LZ10`, `LZ11`, et les programmes DS compressés à l'envers (`BLZ`).
   - toutes les autres images : DEFLATE (zlib, gzip ou sans en-tête), cherché avant tout découpage.
4. **Entrées `.zip`, `.gcz` et `.rvz` (GameCube)** : le jeu contenu est lu directement. L'archive contient le jeu, **pas
   l'enveloppe** : la restauration rend l'image du disque ou de la cartouche à l'octet près, sans refaire
   le fichier `.zip`, `.gcz` ou `.rvz`.
5. **`gcnc folder <jeux> <archives> [threads]`** : compresse tout un dossier, regroupe les jeux qui se
   ressemblent et reprend où il s'était arrêté. Le dossier des jeux est seulement lu.

## Compatibilité

- Les archives `GC12` et antérieures restent lisibles.
- **La version 0.23 ne lit pas `GC13`.** Gardez un lecteur 0.24 avec vos archives.

## Mesures

23 jeux entiers, copiés en local le temps de la mesure, sur un Intel N100 (4 cœurs). Chaque jeu a été restauré et comparé
par SHA-256 : 23 sur 23 identiques. Le temps de compression comprend la relecture de contrôle. Une seule mesure par jeu.
Les 12 jeux DS viennent d'un tirage régulier dans la liste des zips ; les 3 GameCube ont été choisis à la main.
Moyenne simple des 23 jeux : 41,3 % économisés avec la 0.23, 48,2 % avec la 0.24. Au total, compression en 1 076 s au
lieu de 1 353 s, extraction en 470 s au lieu de 591 s. Banjo-Tooie et Gauntlet Legends sont plus lents : leurs flux DEFLATE
sont maintenant déballés, ce qui donne environ deux fois plus de données à traiter.

| Jeu | Original (Mo) | 0.23 (Mo) | **0.24 (Mo)** | Économisé | Compression 0.23 → 0.24 | Extraction 0.23 → 0.24 |
|---|---:|---:|---:|---:|---:|---:|
| Animal Kororo (Europe) (En,Fr,De,Es,It) | 33.6 | 10.2 | **9.0** | 73.3 % | 20.9 → 14.6 s | 10.3 → 7.4 s |
| Catz 2 (Europe) (En,Fr,De,Es,It,Nl,Sv,No,Da) | 16.8 | 8.3 | **6.6** | 60.8 % | 17.2 → 10.5 s | 7.8 → 4.5 s |
| Dorabase - Doraemon Super Baseball Gaiden - Dramatic Stadium (Japan) | 33.6 | 19.5 | **19.1** | 43.1 % | 15.9 → 11.3 s | 7.9 → 5.3 s |
| Games Around the World (USA) (En,Fr) | 8.4 | 3.2 | **2.8** | 66.4 % | 9.9 → 7.6 s | 5.0 → 3.7 s |
| Insecticide (USA) | 67.1 | 50.2 | **48.0** | 28.5 % | 41.1 → 43.0 s | 16.3 → 19.2 s |
| Kururin Doughnut - Okashi na Recipe (Japan) | 33.6 | 8.6 | **7.6** | 77.2 % | 16.5 → 12.1 s | 8.1 → 6.2 s |
| Mezase! Shoujo Manga Ka!! Ciao Manga School (Japan) | 16.8 | 3.6 | **3.1** | 81.5 % | 8.9 → 6.6 s | 4.6 → 3.4 s |
| Nintama Rantarou - Nintama no Tame no Ninjutsu Training (Japan) | 67.1 | 13.2 | **11.0** | 83.6 % | 24.0 → 17.8 s | 11.5 → 8.4 s |
| Pro Evolution Soccer 2008 (Europe) (En,Fr,De,Es,It) | 134.2 | 35.4 | **33.4** | 75.1 % | 84.7 → 58.1 s | 41.6 → 28.3 s |
| Shrek le Troisieme (France) | 33.6 | 19.1 | **17.6** | 47.6 % | 31.6 → 19.2 s | 12.7 → 8.7 s |
| Tecmo Bowl - Kickoff (USA) [b] | 134.2 | 9.9 | **9.1** | 93.2 % | 24.3 → 17.3 s | 11.8 → 8.6 s |
| Wickie und die Starken Maenner (Europe) (En,Fr,De) | 16.8 | 12.8 | **10.8** | 35.5 % | 29.1 → 16.3 s | 12.1 → 7.7 s |
| Banjo-Tooie (USA) | 33.6 | 32.9 | **24.2** | 27.8 % | 19.0 → 47.5 s | 7.2 → 20.2 s |
| Cruis'n World (USA) | 12.6 | 11.3 | **10.7** | 15.0 % | 15.6 → 13.4 s | 5.8 → 5.7 s |
| Gauntlet Legends (USA) | 16.8 | 14.6 | **11.8** | 29.8 % | 10.5 → 20.7 s | 4.6 → 9.0 s |
| Looney Tunes - Duck Dodgers (E) [!] | 16.8 | 13.0 | **10.6** | 36.6 % | 24.6 → 21.8 s | 11.2 → 9.0 s |
| NBA In the Zone 2000 (USA) | 16.8 | 14.1 | **12.8** | 23.9 % | 29.1 → 21.0 s | 13.1 → 9.0 s |
| Power Rangers - Lightspeed Rescue (USA) | 12.6 | 9.4 | **8.3** | 33.9 % | 20.5 → 13.3 s | 9.0 → 6.6 s |
| Spider-Man (USA) | 33.6 | 28.6 | **26.7** | 20.5 % | 53.7 → 39.5 s | 20.5 → 15.1 s |
| Virtual Chess 64 (USA) | 4.2 | 2.7 | **2.6** | 39.2 % | 6.2 → 4.8 s | 3.1 → 2.5 s |
| Crazy Taxi | 159.2 | 74.4 | **70.0** | 56.0 % | 145.8 → 102.3 s | 71.6 → 50.0 s |
| WARIO WORLD | 271.1 | 187.8 | **166.5** | 38.6 % | 275.9 → 262.2 s | 121.9 → 107.2 s |
| Donkey Konga | 263.0 | 230.9 | **208.8** | 20.6 % | 428.4 → 295.0 s | 173.3 → 124.2 s |

Hors tableau, faute de mesure avec la 0.23 : `Mario Golf - Toadstool Tour (USA).gcz`, 1 406 Mo → 798 Mo, compression en
587 s, extraction de l'image de 1 460 Mo en 246 s. `Mario-Party-5-Europe-En-Fr-De-Es-It.rvz`, 833 Mo → 507 Mo, compression en 478 s,
extraction en 199 s. Ses 16 390 secteurs de bourrage reconstruits suivent tous la formule de Nintendo.

## Limites

- Les données déjà compressées avec perte (son ADPCM, vidéos Bink et VX) contiennent peu de redondance.
  Sur les 23 jeux, les blocs qui rétrécissent de moins de 20 % pèsent à eux seuls environ 23 % de la taille
  d'origine, en moyenne. Même si tout le reste tombait à zéro, l'économie moyenne plafonnerait vers 77 %.
- Les `.rvz` de Wii sont archivés tels quels, sans être déballés.
- Les chemins ARM NEON et WebAssembly du moteur v5 n'ont pas été exécutés pour cette version.
