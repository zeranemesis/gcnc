# GCNC Smart • Windows x64 • 0.15.0+smart

Version expérimentale en ligne de commande. Les commandes de GCNC Best restent disponibles. Aucun GPU, modèle externe ni Python nécessaire pour utiliser le moteur.

## Archiver et restaurer

Décompressez le paquet. Dans PowerShell, depuis le dossier contenant gcnc.exe, adaptez les chemins aux images locales. Utilisez des noms de sortie libres.

```powershell
.\gcnc.exe smart jeu.gcnc 8 "D:\Images\Jeu.iso"
.\gcnc.exe smart jeux.gcnc 8 "D:\Images\A.3ds" "D:\Images\B.3ds"
.\gcnc.exe list jeux.gcnc
.\gcnc.exe verify jeux.gcnc
.\gcnc.exe extract jeux.gcnc image.3ds 0 8
.\gcnc.exe protect jeux.gcnc jeux.gcr
```

Le nombre 8 règle les threads. L’identifiant 0 désigne la première image. Conservez l’empreinte SHA-256 de l’archive à part et passez-la après le nom de fichier à `verify` pour contrôler aussi l’archive complète. Gardez une sauvegarde indépendante des originaux.

## Choisir une méthode

- `smart` privilégie la vitesse. Il échantillonne chaque image à 32 positions de 2 Kio et choisit un seul découpage avec un petit réseau de neurones. Une bibliothèque peut nécessiter une passe de préparation supplémentaire. L’encodage inclut la restauration de contrôle comparée octet par octet aux fichiers sources avant publication. Le résultat peut dépasser la taille de Best.
- `best` privilégie la taille en comparant deux archives jusqu’à 512 Mio par image et 1 Gio pour le lot sur x64. Au-delà il conserve le mode standard. Il ne teste pas le nouveau filtre piloté par Smart.
- `compact` limite la mémoire sur les petites configurations. Les réglages de traitement par lots de cette version peuvent consommer davantage de RAM sur PC 64 bits. Pour les jeux actifs, comparez les latences avec la commande `latency` ou conservez l’image décompressée.

## Détails de la version

Les deux réseaux à douze neurones cachés utilisent des poids entiers. Le premier prédit le découpage à partir de la fréquence des zéros, des répétitions et de la diversité des octets. Il a appris sur 15 comparaisons antérieures, avec plusieurs collections apparentées et une limite de fusion de 512 Kio pendant ces comparaisons. Smart utilise une limite de fusion de 64 Kio pour les fragments ordinaires. La capacité de généralisation reste à vérifier.

Le second réseau a appris sur 5 320 blocs de 16 Kio provenant d’images 3DS déchiffrées. Il propose éventuellement une transposition avec différences modulo 256 à distance de deux ou quatre octets. Le moteur mesure la taille réelle de la proposition avant de la retenir. Ces différences sont internes au bloc. Le lecteur ne dépend ni d’un autre jeu ni des réseaux de sélection. Les archives utilisent les filtres existants du format GCA4.

Au-delà de 512 Mio par image, Smart encode sur x64 par fenêtres de 64 Mio. Les empreintes des blocs déjà codés restent disponibles. Pour les grandes collections, l’apprentissage des voisins est local à chaque fenêtre. L’index et les tampons des codecs restent en mémoire, la taille d’une fenêtre ne représente donc pas le plafond de RAM.

La restauration regroupe davantage de blocs par lot, estime le travail du décodeur LzRange avec la taille compressée et accélère la copie des répétitions périodiques. Les contrôles des blocs compressés et restaurés, la synchronisation disque et la relecture SHA-256 de sortie sont conservés.

## Sources et entraînement

Depuis `source`, utilisez Rust stable et MSVC x64 avec `cargo build --release --locked --bin gcnc` et `cargo test --locked`. Les fichiers numériques dans `training` permettent de réentraîner les sélecteurs avec NumPy via `python tools/train_selection.py`. Cette commande remplace `src/weights.rs`. Les fichiers contiennent des statistiques et tailles mesurées, sans blocs de jeu. Les résultats d’entraînement peuvent varier selon les bibliothèques numériques. Les poids livrés sont figés pour l’exécution. Le collecteur de blocs est fourni dans `tools/collect_delta.rs`.

