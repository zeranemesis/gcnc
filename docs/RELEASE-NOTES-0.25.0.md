# GCNC 0.25.0 — Notes de version

**Compresseur neuronal sans perte (`GC14` / NCM v5 révisé)**

La 0.24 était une version d'essai. Voir aussi ses [nouveautés](RELEASE-NOTES-0.24.0.md), toutes conservées.

## Nouveautés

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
- Les versions précédentes ne lisent pas `GC14`.

## Mesures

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
Mario Party 4, 9 110 et 195 Mo ; Sonic Heroes, 12 209 et 148 Mo ; Super Monkey Ball, 300 et 24 Mo. Ces flux donnent environ deux
fois plus de données à traiter, donc plus de temps sur ces parties. Hors Super Monkey Ball, ces jeux n'ont pas encore été mesurés entiers.

## Limites

- Metroid Prime 2 (LZO), Viewtiful Joe et Sonic Riders gardent leurs données compressées telles quelles.
- Les chemins ARM NEON et WebAssembly du moteur v5 n'ont pas été exécutés pour cette version.
- Les autres limites de la 0.24 restent valables.
