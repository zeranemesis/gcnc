# GCNC Expert pour Windows

Le mode expérimental `expert` complète `neural` sur les blocs à en-têtes périodiques de type DSP. Le mode `neural` reste conseillé pour partager avec les anciens lecteurs. Les archives GCA6 nécessitent le nouveau lecteur. Le programme conserve les anciens formats quand le nouveau codage ne gagne aucun bloc. Le numéro affiché par la commande d'aide reste celui de la base Neural. Utiliser Test-Expert.ps1 pour identifier un lecteur compatible.

## Essai sous PowerShell

Depuis le dossier décompressé, avec un fichier local et deux chemins de sortie libres, utiliser par exemple

```powershell
.\Test-Expert.ps1 -Architecture x64
.\x64\gcnc.exe expert jeu.gcnc 8 jeu.3ds
.\x64\gcnc.exe extract jeu.gcnc retour.3ds 0 8
Get-FileHash -LiteralPath jeu.3ds,retour.3ds
```

Le test fourni décode puis réencode un signal synthétique avec un et quatre threads. Il vérifie les empreintes des données et de l’archive. Sur un autre PC, copier l’archive et le lecteur adapté, puis vérifier le SHA-256 du résultat avec celui de l’original conservé séparément. Garder une sauvegarde indépendante. La détection d’erreurs ne répare pas une archive et ne protège pas contre une modification intentionnelle accompagnée du remplacement des empreintes.

## Résultats sur huit images, six archives

| Jeu | Neural en octets | Expert en octets | Économie | Blocs Expert |
|---|---:|---:|---:|---:|
| Cubic Ninja, trois régions | 46 200 963 | 46 175 195 | 25 768 | 133 |
| Dog School | 44 599 113 | 44 597 474 | 1 639 | 10 |
| Luxor | 47 848 035 | 47 847 946 | 89 | 6 |
| Shifting World | 39 290 198 | 39 290 198 | 0 | 0 |
| Donkey Konga 2 | 188 755 435 | 188 598 478 | 156 957 | 1 317 |
| Zelda Four Swords | 432 560 445 | 432 560 445 | 0 | 0 |
| Total | 799 254 189 | 799 069 736 | 184 453 | 1 466 |

Les images sources totalisent 1 618 247 060 octets. L’amélioration spécifique du nouveau réseau atteint 0,0231 % par rapport à Neural. L’exécutable x64 actuel occupe 150 528 octets de plus que celui du paquet Neural précédent. Les six archives avec un seul exécutable x64 économisent donc 33 925 octets. Embarquer en plus le lecteur x86 annule ce gain sur cet échantillon.

Les blocs stockés tels quels dans Neural représentent 389 328 652 octets sur Zelda et 38 892 238 sur Luxor. L’expert intervient uniquement là où le prédicteur DSP existant gagne déjà. Il ne modifie donc pas ces blocs. Le prochain axe est de caractériser ces données et leurs répétitions à longue distance, en évaluant le coût des références et les conséquences sur les lectures aléatoires.

## Lecture et reproductibilité

Les valeurs ci-dessous sont les médianes de six passages alternés par la DLL x64 sur les 48 premiers blocs Expert de la première image de chaque jeu. Chaque lecture couvre au plus 64 Kio et est comparée aux octets originaux. Les deux modes lisent les mêmes plages.

| Débit en Mio/s | Neural | Expert |
|---|---:|---:|
| Cubic Ninja | 6,58 | 10,85 |
| Donkey Konga 2 | 3,69 | 8,15 |

La charge externe a fortement varié. Ces valeurs ne prédisent ni le débit global ni les performances en émulation. Voir mesures.json pour les temps bruts en secondes sur huit threads, y compris les valeurs extrêmes. Les champs baseline et encode correspondent au premier passage Neural et Expert. Dans restore et readSpeed, .old désigne Neural et .b désigne Expert. Les temps d’extraction incluent l’écriture sur disque et excluent la comparaison SHA-256 externe.

Temps médians en secondes sur trois passages supplémentaires, en alternant l’ordre des profils, avec contrôle du SHA-256 à chaque passage

| Jeu | Compression Neural | Compression Expert | Extraction Neural | Extraction Expert |
|---|---:|---:|---:|---:|
| Cubic Ninja | 5,48 | 5,33 | 11,29 | 3,60 |
| Donkey Konga 2 | 7,37 | 7,68 | 2,93 | 2,39 |

Sur Cubic Ninja, l’extraction Neural varie de 3,88 à 26,13 secondes, contre 2,11 à 3,62 pour Expert. La première série séparée donnait 2,35 et 2,27 secondes. L’écart entre les médianes ne permet donc pas de conclure à une accélération de ce facteur. Sur Donkey Konga 2, les trois extractions Expert se situent entre 2,38 et 2,45 secondes contre 2,87 à 2,98 pour Neural.

Les huit images ont retrouvé leur SHA-256 sur Windows x64. Le lecteur x86 a reproduit les archives et restauré les images de Cubic Ninja, Dog School et Donkey Konga 2. Linux ARM64 sous QEMU a fait de même sur Dog School. Ces essais utilisent un seul PC physique. Aucun test de cette version sur téléphone. Sur Windows, sept altérations du signal de référence ont été rejetées par chacun des deux lecteurs. La DLL a aussi validé 517 lectures ciblées ou réparties sur les huit images. Les tests Rust ont donné 60 succès et un test d’export GPU ignoré.

Pour refaire une comparaison sur vos propres images avec Python 3.11 ou ultérieur

```powershell
python source/tools/compare_expert.py x64/gcnc.exe jeu.3ds --threads 8 --runs 3
```

## Modèle et format

Deux réseaux à deux couches cachées ReLU de largeur 32 et 96 ont été entraînés sur RTX 4070 SUPER à partir de 186 689 272 valeurs de quatre bits échantillonnées sur 16 images distinctes des jeux de mesure. La perte pondérée sur les données d’entraînement atteint respectivement 3,6562 et 3,6477 bits. Seul le réseau de largeur 96 a été retenu pour les essais sur les jeux. Il utilise la position, la valeur précédente, le pic déjà observé dans le paquet et un indicateur sur l’en-tête. Le classement des 16 valeurs et la classe de distribution sont précalculés pour 4 096 contextes.

Le type 13 conserve en clair les extrémités incomplètes et encode les en-têtes par codage arithmétique. Le flux rANS des rangs utilise soit les distributions intégrées, soit des tables locales de 240 octets si elles gagnent suffisamment. Le premier prototype à tables locales seules économisait 32 054 octets sur ces six archives. Chaque bloc reste dans son ancien mode si le nouveau résultat est aussi grand ou plus grand.

Les tables figées sont embarquées dans le programme. Seuls des calculs entiers interviennent dans le codec. L’empreinte de l’index GCA6 inclut les identifiants des deux modèles. Ne pas remplacer les tables d’une version publiée. Réentraîner sur GPU ne garantit pas les mêmes poids. Aucun GPU ni Python nécessaire pour utiliser le logiciel.

Les sources Rust et les scripts d’entraînement sont inclus. Depuis source, compiler avec `cargo build --release --locked`. Les binaires fournis utilisent CARGO_PROFILE_RELEASE_LTO=false et CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8.

