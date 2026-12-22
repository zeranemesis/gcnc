# GCNC Neural • Windows x64 et x86 • version expérimentale 0.16.0-neural.1

Décompressez le ZIP. Les programmes fonctionnent sans réseau, sans GPU et sans poids externes. Le nom de version du paquet Cargo reste celui de la base 0.15. Le programme en ligne de commande indique la variante Neural. Gardez cette version du lecteur avec vos archives et conservez les originaux séparément.

## Tester le déterminisme sur un PC

Dans PowerShell depuis ce dossier, lancez le test avec l’architecture du lecteur choisi.

```powershell
.\Test-Neural.ps1 -Architecture x64
.\Test-Neural.ps1 -Architecture x86
```

Le script décompresse le signal synthétique de référence, compare son SHA-256, le réencode avec un puis quatre threads et vérifie l’empreinte des deux archives. Une seule des commandes suffit sur un PC 32 bits, utilisez x86. Cette vérification ne requiert aucun jeu. Le script ne modifie pas vos archives et supprime ses propres fichiers temporaires.

## Créer et restaurer ses archives

Adaptez les noms de fichiers et choisissez des chemins de sortie libres. Le nombre 4 règle les threads. Le numéro 0 désigne la première image.

```powershell
.\x64\gcnc.exe neural jeux.gcnc 4 "D:\Images\A.3ds" "D:\Images\B.3ds"
.\x64\gcnc.exe list jeux.gcnc
.\x86\gcnc.exe verify jeux.gcnc
.\x86\gcnc.exe extract jeux.gcnc retour.3ds 0 4
.\x64\gcnc.exe protect-strong jeux.gcnc jeux.gcr
```

La commande affiche les nombres de blocs directs et différentiels retenus par le CNN, les octets bruts concernés, l’économie additionnelle et la taille de ces blocs. Le compresseur vérifie la restitution de chaque image avant de publier le résultat. Conservez l’empreinte de l’archive séparément. La commande verify accepte cette empreinte comme dernier argument. Une protection de récupération ne remplace pas une copie indépendante.

Pour transférer un jeu, copiez l’archive entière. Les références aux autres images restent à l’intérieur. Une bibliothèque multijeu contient aussi les données nécessaires aux images individuelles. Utilisez Verifier-PC.ps1 et le guide PORTABLE-FR.md pour produire un manifeste à partir des originaux puis contrôler les images sur un autre PC.

## Compatibilité

Le mode neural utilise les paramètres du profil portable et compare les candidats par taille réelle. Si au moins un nouveau bloc est retenu, le format devient GCA5 et les anciens lecteurs le refusent. Si aucun n’est retenu, l’archive reste au format antérieur. Pour conserver la lecture avec GCNC 0.15, utilisez la commande portable. Le lecteur Neural décode aussi les formats précédents.

À version, octets, noms et ordre des images identiques, le moteur vise la même archive sur toutes les machines. Les noms de fichiers font partie du répertoire. Une différence de casse ou de normalisation Unicode peut donc changer son empreinte. Les résultats d’entraînement ne sont pas un contrat de reproductibilité. Les tables de la version 1 sont figées dans les exécutables et leur empreinte participe au contrôle du répertoire GCA5. Une révision future doit garder le décodeur original ou introduire un format distinct.

## Architecture et limites

Le réseau causal possède trois entrées catégorielles calculées sur les trois octets précédents de la même série. Elles représentent le demi-octet haut de la valeur précédente et deux classes de différences successives. La première couche linéaire partagée équivaut à une convolution à trois positions sur ces catégories. Deux couches de 64 neurones ReLU précèdent la sortie à 256 scores. Le réseau prédit la distribution de la différence suivante modulo 256, ce qui détermine directement une distribution sur les 256 octets possibles. Les positions manquantes sont initialisées à zéro.

Pour chaque contexte, les 256 différences ont été classées hors ligne par score décroissant. À l’encodage, le rang du véritable octet est le résidu. Sa fréquence est mesurée par bloc puis normalisée sur 4 096 unités. Quatre états rANS entrelacés codent les rangs. Le lecteur retrouve la valeur en consultant la table du contexte, puis ajoute la précédente modulo 256. Chaque ligne est une permutation, y compris pour un octet très improbable. Le pas est choisi parmi 1, 2, 4, 8, 16 et 32 sur des extraits de bloc, puis stocké. Les calculs de restitution n’utilisent aucun flottant.

Le type 11 code les rangs directement. Le type 12 représente la différence octet par octet avec un bloc antérieur indépendant de même longueur, codée par le même modèle. La recherche CPU indexe jusqu’à 32 Mio de blocs, vérifie des extrémités et sonde les octets communs. Aucune chaîne de références différentielles. Le contenu de base et le résultat reconstruit sont contrôlés par SHA-256. Les références peuvent concerner une même image ou des images différentes. La recherche est limitée et ne couvre pas toutes les similarités.

Le CNN est en concurrence avec les méthodes existantes. Les blocs déjà très compacts, trop courts, vidéo ou gérés par certaines recettes sont exclus du test direct. Le GPU a servi à l’entraînement. Le cœur d’archivage, la recherche de similarités et le décodage de cette commande fonctionnent sur CPU. Les fenêtres restent de 128 Mio au maximum, sans constituer un plafond de RAM totale.

## Sources

Depuis source, utilisez Rust stable et la chaîne MSVC. Les binaires fournis ont été compilés avec CARGO_PROFILE_RELEASE_LTO=false et CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8. Les commandes de base sont cargo test --locked et cargo build --release --locked --bin gcnc --lib.

Les poids du CNN sont dans training/cnn1.npz. Les tables figées sont training/bins1.bin et training/rank1.bin. Le script tools/train_cnn.py utilise NumPy, avec CuPy et CUDA pour le GPU ou --cpu pour un essai CPU. Utilisez un répertoire de sortie neuf hors de training. Remplacer les tables de la version 1 casserait la compatibilité des archives. Les mesures de test ne font pas partie des données d’entraînement du nouveau CNN. Les titres déjà utilisés pour les anciens sélecteurs ne constituent pas tous un corpus indépendant pour ces sélecteurs.

