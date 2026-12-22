# GCNC Archive pour Windows

Utiliser `archive` pour essayer la déduplication des vidéos GameCube. Sur 3DS, `expert` reste conseillé pour la vitesse. Les deux modes conservent les octets originaux. Les résultats dépendent du jeu. Le mode Archive peut produire un fichier plus gros sur des vidéos sans répétitions.

## Utilisation

Dans PowerShell depuis le dossier décompressé, avec des chemins de sortie libres

```powershell
.\x64\gcnc.exe archive jeu.gcnc 8 jeu.iso
.\x64\gcnc.exe extract jeu.gcnc retour.iso 0 8
Get-FileHash -LiteralPath jeu.iso,retour.iso
```

Conserver une sauvegarde et les empreintes des originaux séparément. Toujours vérifier la restauration avant de retirer une copie. Les empreintes détectent les erreurs sans les réparer. Pour changer de PC, transférer l’archive et le lecteur x64 ou x86. Aucun GPU ni modèle externe requis. Le format reste celui d’Expert, jusqu’à GCA6. L’aide liste la nouvelle commande archive malgré le numéro de version hérité.

## Mesures

| Ensemble | Sources | Expert | Archive | Réduction sur les sources |
|---|---:|---:|---:|---:|
| 8 images initiales | 1 618 247 060 | 799 069 736 | 669 960 463 | 58,60 % |
| 11 images au total | 3 526 348 588 | 2 311 061 839 | 2 097 747 529 | 40,51 % |

Toutes les tailles sont en octets, index inclus. Les trois régions de Cubic Ninja partagent une archive. Les autres jeux sont archivés séparément.

| Jeu | Octets économisés par rapport à Expert |
|---|---:|
| Zelda Four Swords | 129 103 074 |
| Mario Party 4 | 34 066 913 |
| Mario Kart Double Dash | 29 558 344 |
| Donkey Kong Jungle Beat | 20 579 780 |
| Donkey Konga 2 | 0 |
| Shifting World | 2 722 |
| Luxor | 2 039 |
| Dog School | 932 |
| Cubic Ninja | 506 |

Sur GameCube, l’encodeur repère les images des séquences THP, sépare leurs en-têtes et leur contenu et réutilise les blocs identiques par l’index SHA-256 existant. Les données intermédiaires, le son et les octets de remplissage sont conservés. Les images sont préservées sans réencodage JPEG. Aucune nouvelle dépendance au décodage.

Sur 3DS, le réseau existant essaie six distances de prédiction sur les blocs structurés éligibles. Seule une amélioration stricte est retenue. Les quatre archives 3DS économisent 6 199 octets. Sur les blocs initialement bruts, 83,65 Mo sur 88,67 Mo se trouvent dans des partitions secondaires. Un sondage par tranches de 64 octets alignées sur les débuts de blocs n’a trouvé que 26 816 octets répétés dans les quatre archives. Il ne couvre pas tous les décalages possibles.

## Vitesse et validation

Pour Zelda, six passages alternés par la DLL x64 sur les mêmes 160 plages de 64 Kio dans la zone vidéo donnent 200,13 Mio/s en médiane avec l’ancienne archive Neural identique à Expert et 199,19 Mio/s avec Archive. Chaque plage a été comparée à la source. Le cache système peut intervenir. Le fichier lectures.txt contient la durée et le débit de chaque passage.

Les temps complets varient fortement sous charge. Sur Zelda, Archive a pris 11,71 puis 29,79 s à la compression et 3,23 puis 13,65 s à l’extraction. Expert a pris 12,15 et 3,42 s dans la dernière comparaison. Sur Shifting World, la comparaison donne 1,29 contre 1,45 s à la compression et 0,53 s dans les deux cas à l’extraction. Aucune garantie de vitesse sur un autre ordinateur.

Les 11 images ont retrouvé le SHA-256 d’origine. Les archives de Zelda et des six images 3DS ont été reproduites à l’identique sous Windows x86 et x64, sur le même PC. Les trois essais supplémentaires ont utilisé l’ancien lecteur Expert x86 pour l’extraction. Aucun essai Android ou ARM de cette version. Les tests Rust ont donné 63 succès et un test d’export GPU ignoré.

Dans mesures.json, les durées sont en secondes. Les trois jeux supplémentaires utilisent les clés t et dt pour la compression et l’extraction. Les autres utilisent seconds et restore. Les couples paired_seconds représentent un second essai compression puis extraction. Le test synthétique Test-Expert.ps1 vérifie le lecteur GCA6. Pour comparer les deux profils sur ses propres images avec Python 3.11 ou ultérieur

```powershell
python source/tools/compare_expert.py x64/gcnc.exe jeu.iso --archive --runs 3
```

Depuis source, compiler avec `cargo build --locked --release`. Les binaires fournis utilisent CARGO_PROFILE_RELEASE_LTO=false et CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8.

