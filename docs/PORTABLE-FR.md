# Native Neuro Portable • version expérimentale pour Windows

Les commandes historiques restent disponibles. La restitution exacte des octets est le critère de succès. Le programme ne teste ni le démarrage du jeu dans un émulateur ni la validité de l’image source. Il ne rend pas les données chiffrées plus compressibles. Une image peu compressible peut grossir à cause de l’index.

## Utilisation

Dans PowerShell depuis le dossier décompressé, choisissez le binaire x64 ou x86 correspondant au PC. Le dernier exemple restaure la première image.

```powershell
.\x64\native-neuro.exe groups "D:\Images\A.3ds" "D:\Images\B.3ds" "D:\Images\C.iso"
.\x64\native-neuro.exe portable jeux.gcnc 4 "D:\Images\A.3ds" "D:\Images\B.3ds"
.\x64\native-neuro.exe list jeux.gcnc
.\x64\native-neuro.exe verify jeux.gcnc
.\x64\native-neuro.exe extract jeux.gcnc retour.3ds 0 4
```

- `groups` signale automatiquement les paires ayant au moins 16 empreintes communes et un recouvrement de 5 % du plus petit ensemble échantillonné. L’analyse retient jusqu’à environ 65 536 empreintes distinctes par fichier. Le pourcentage indique une ressemblance. Seule la compression mesure les octets réellement économisés. Le choix final des fichiers à réunir appartient à l’utilisateur.
- `portable` fixe les paramètres de traitement quelle que soit la largeur du processeur. Les fenêtres de lecture font au plus 128 Mio. Le réseau choisit le découpage. Une préparation commune peut s’appliquer aux lots jusqu’à 512 Mio lorsque chaque fichier tient en 128 Mio. Elle cherche aussi des débuts et fins de 384 octets identiques entre fragments différents. Cette subdivision peut ajouter des métadonnées. Les références dupliquées restent internes à l’archive. Les empreintes de groupement ne servent jamais à restaurer les octets.
- Le sélecteur neuronal différentiel compare des transformations réversibles internes à un bloc. L’index partage les parties exactement identiques entre images. Cette version ne code pas de différence neuronale entre deux jeux. Le lecteur GCA4 conserve ainsi sa compatibilité.
- Pour comparer les empreintes des archives encodées sur deux PC, gardez la même version, des fichiers identiques, les mêmes noms et le même ordre. Le nombre de threads peut varier. Les fenêtres limitent les données lues à la fois, sans plafonner la mémoire totale. En cas de manque de RAM, réduisez les threads ou utilisez le mode compact pour une seule image.
- Les contrôles incluent la comparaison aux originaux pendant l’encodage et la relecture du fichier restauré. Les sorties existantes sont refusées. Conservez les empreintes SHA-256 hors du support et une sauvegarde indépendante.

## Protection de récupération

```powershell
.\x64\native-neuro.exe protect-strong jeux.gcnc jeux.gcr
.\x86\native-neuro.exe repair copie-endommagee.gcnc jeux.gcr retabli.gcnc
```

La commande classique `protect` continue de créer des fichiers GCR1. La nouvelle commande crée un fichier séparé GCR2 qui exige le nouveau lecteur pour la réparation. Elle répartit les données sur davantage de lignes de parité. Pour une tranche pleine de 16 Mio, la protection GCR2 couvre 32 lignes avec deux secteurs récupérables par ligne. Trois erreurs concentrées dans la même ligne dépassent sa capacité. Les dernières tranches plus courtes ont moins de lignes. La réparation vérifie le SHA-256 de l’archive entière. Le fichier de protection doit rester intact et être conservé séparément.

## Reconstruction

Depuis le dossier source avec Rust stable et la chaîne MSVC, utilisez `cargo build --release --locked --bin native-neuro` et `cargo test --locked`. Les fichiers training contiennent des statistiques de blocs sans les images originales. Le réentraînement est facultatif. Les poids entiers utilisés à l’exécution sont inclus dans les sources.

## Contrôle de vos fichiers sur deux ordinateurs Windows

Sur le PC source, indiquez les originaux dans l’ordre exact utilisé à la création. Le script contrôle les images restaurées et crée un manifeste jeux.gcnc.json si tous les contrôles réussissent.

```powershell
.\Verifier-PC.ps1 -Archive jeux.gcnc -Originaux "D:\Images\A.3ds","D:\Images\B.3ds" -Lecteur x64
```

Transférez le dossier du logiciel et l’archive sur l’autre PC. Conservez une copie de confiance du manifeste séparément et placez le manifeste à côté de l’archive pour cette commande.

```powershell
.\Verifier-PC.ps1 -Archive jeux.gcnc -Lecteur x86
```

Le script compare les SHA-256 de l’archive et des images extraites, une à la fois, puis supprime les sorties temporaires. Prévoyez l’espace libre pour la plus grande image dans le dossier temporaire Windows. Le script ne transmet aucune donnée. Il faut une installation de PowerShell autorisant l’exécution du script. Le manifeste ne contient pas les images. Il ne remplace pas une copie de sauvegarde.

