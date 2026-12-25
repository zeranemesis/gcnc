# Native Neuro 0.26.0 • guide de transfert

> **Nouveautés 0.15.0 (moteur générique universel, vitesse & multiplateforme)** : nouveau cœur universel pur entier **`LzRange` (Record 10)** de classe LZMA (12 états, 4 distances répétées, `short-rep`, littéraux contextuels, early-bailout `< 1 ms` sur blocs chiffrés) avec **pré-filtres multi-architectures** (PPC, ARM32, **ARM64 `BL`**, **x86/x64 BCJ**, Stride 2/4/8) et **fusion de super-blocs 2–4 Mio préservant 100 % de la déduplication interne** (`512 Kio` en compact/32-bit/Android) — valable sur **n'importe quel jeu** (PC, Switch, PS1/PS2/PSP, 3DS, GC, Wii, NDS, Android). S'ajoutent dans `GCA4` : LFG GameCube 475:1 (Record 7), déduplication globale Yaz0 `.szs` + LZ11/`CPRS` VRAM-safe avec garde-fou anti-régression (Record 9), THP GOP 16, DSP-ADPCM GameCube (Record 6), runs uniformes 1 Mio, cache LRU en restauration, SIMD **ARM NEON** & **WASM SIMD128**, C ABI étendue (`include/gcnc.h`), `list --json`, et Android 15/16 (16 Kio). **+527,19 Mo gagnés vs 0.14 sur 16 jeux réels (15,48 Go, 16/16 positifs, +14,48 % sur 3DS/CIA/GC/NDS), décompression 37 % plus rapide au total et bibliothèques 3DS jusqu'à 3,06× plus rapides.** Rétrocompatibilité totale `GCA1`/`GCA2`/`GCA3`/`GCA4`/`GCI9`/`GCR1`.

## Choisir le format avant de transférer une archive

Les modes Auto, Compact et Regrouper utilisent deux nouveaux prédicteurs neuronaux pour les images 3DS reconnues. Le premier apprend séparément les en-têtes et les groupes de quatre bits de certains blocs audio. Le deuxième exploite les corrélations entre octets distants de huit positions. Les calculs sont entiers et la restitution est sans perte. Les gains dépendent du jeu. Les mesures détaillées figurent dans RESULTATS.html.

Quand au moins un bloc utilise ces prédicteurs, l’archive porte la signature GCA3. Installez GCNC 0.14 ou plus récent sur la machine de destination. Conservez une copie du lecteur avec vos sauvegardes. Pour un lecteur 0.13, choisissez Hybride (GCA1). Le lecteur 0.14 sait également restaurer les anciennes archives.

Pour gagner de la place sur une ancienne archive, restaurez le jeu, vérifiez son empreinte et créez une nouvelle archive sous un autre nom. Comparez les tailles et contrôlez le jeu restauré avant de choisir la copie à conserver. Chaque nouvelle archive exige une nouvelle protection .gcr. Une ancienne protection reste associée à son archive d’origine.

## Réparer après un dommage

1. Sur une archive saine, vérifiez l’empreinte de confiance puis choisissez **Protéger**. Gardez le fichier .gcr sur un autre support. Il est facultatif pour lire le jeu. Vous pouvez protéger une ancienne archive compatible sans la recompresser.
2. En cas de dommage, sélectionnez le .gcnc abîmé puis **Réparer**. Sur Android, choisissez **Réparer avec un .gcr**. Sélectionnez le .gcr associé et enregistrez sous un nouveau nom. Ne remplacez aucun original.
3. Comparez le SHA-256 du résultat à la référence conservée avant le dommage. Le programme contrôle déjà le SHA-256 contenu dans la protection et décode l’archive intégralement. Une référence indépendante protège aussi contre une substitution des deux fichiers.

Chaque tranche de 16 Mio est répartie en groupes entrelacés de 64 secteurs au maximum. Deux secteurs de 16 Kio par groupe peuvent être reconstruits, y compris si la fin est tronquée. Trois secteurs du même groupe dépassent la limite, même si un seul octet manque dans chacun. La protection occupe environ 3,32 % sur les grandes archives, davantage sur les petites. Le .gcr doit être intact. Ce mécanisme ne répare pas les décalages après insertion ou suppression au milieu du fichier et ne remplace pas une sauvegarde indépendante.

## Préserver ses jeux

1. Décompressez le ZIP du logiciel. Lancez Test-PC.cmd pour contrôler le lecteur avec une petite archive synthétique. Le test ordinaire et le test sans AVX2 doivent réussir. Ce test ne certifie pas tous les jeux.
2. Ouvrez NativeNeuro-Windows.exe, choisissez le jeu et cliquez sur Compresser. Pour une bibliothèque, utilisez Regrouper. Le logiciel vérifie une restauration complète contre les octets du ou des originaux avant de publier le résultat.
3. Conservez l’original, ou une sauvegarde indépendante validée. Gardez aussi l’empreinte SHA-256 de référence ailleurs. Une archive et son empreinte sur le même disque peuvent disparaître ensemble.
4. Copiez le fichier .gcnc et son fichier .gcnc.sha256 sur l’autre machine. La référence externe est créée par l’interface Windows. En ligne de commande et sur Android, conservez séparément le SHA-256 du fichier comme indiqué ci-dessous.
5. Avec le lecteur 0.14, ouvrez l’archive et choisissez Vérifier. La commande décode toutes les images sans créer de seconde image complète. La comparaison avec la référence externe exige le fichier compagnon, ou une empreinte fournie en argument. Comparez l’empreinte de chaque jeu avec celle de l’original obtenue sur le premier PC.
6. Restaurez vers un nouveau fichier. Si un contrôle échoue, conservez la source et refaites le transfert depuis la copie saine. N’effacez jamais votre seule sauvegarde après un test sur un échantillon.

Les contrôles détectent une altération accidentelle. Ils ne réparent pas les données et ne prouvent pas l’identité de l’auteur. Utilisez des archives de confiance. La perte d’un bloc commun peut affecter plusieurs jeux. Les caches disque et la relecture immédiate ne permettent pas de prédire une panne de stockage.

## Exemple dans PowerShell

Pour la ligne de commande, ouvrez le sous-dossier x64, x86 ou arm64 qui correspond au processeur du PC. L’interface principale et Test-PC.cmd sélectionnent automatiquement le binaire.

```powershell
(Get-FileHash -LiteralPath ".\jeu.iso" -Algorithm SHA256).Hash
.\native-neuro.exe auto ".\jeu.iso" ".\jeu.gcnc"
(Get-FileHash -LiteralPath ".\jeu.gcnc" -Algorithm SHA256).Hash
.\native-neuro.exe verify ".\jeu.gcnc"
.\native-neuro.exe decompress ".\jeu.gcnc" ".\restaure.iso"
(Get-FileHash -LiteralPath ".\restaure.iso" -Algorithm SHA256).Hash
```

Pour exiger l’empreinte du premier PC sur le deuxième, remplacez les 64 caractères de l’exemple par la valeur de l’archive.

```powershell
.\native-neuro.exe verify ".\jeu.gcnc" "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
```

## Les modes

| Mode | Fonction |
|---|---|
| ncm | Mode par défaut, 100 % neuronal (GC14, lecteur 0.26 ou plus récent). Accepte aussi un jeu dans un .zip ou un disque GameCube .gcz ou .rvz : l’archive garde le jeu, pas son enveloppe. |
| folder | Tout un dossier, sous-dossiers compris : `native-neuro folder <jeux> <archives> [threads]`. Regroupe les jeux proches, reprend après une interruption, ne modifie pas la source. Les petits jeux (NES, SNES, Game Boy, Mega Drive…), même en .zip, vont ensemble dans une seule archive. |
| extract-all | Tous les jeux d’une archive : `native-neuro extract-all <archive> <dossier> [threads]`. Ne remplace jamais un fichier existant. |
| auto | Sélection par bloc entre réseau logistique à entrées éparses, prédiction d’octets, modèle contextuel dense et stockage brut. Fenêtre de 8 Mio si le fichier dépasse 1 536 Mio ou si le programme est 32 bits. |
| compact | Même décodeur, fenêtres de 8 Mio. Choix conseillé sur PC à faible mémoire et utilisé pour la création sur Android. La segmentation peut limiter la reconnaissance des vidéos. |
| library | Bibliothèque autonome. Partage de blocs entre jeux, découpage selon le contenu et index par jeu. |
| hybrid, play, compress | Modes précédents maintenus. Les archives Dense volumineuses peuvent dépasser la mémoire disponible sur téléphone ou sur Windows 32 bits. |
| cuda | Option expérimentale sur Windows x64, dans le terminal uniquement. Le programme utilise gcnc-pilot.exe pour apprendre et évaluer un prédicteur sur des échantillons. Le codage final et le décodage sont sur CPU. Le GPU n’est jamais nécessaire pour ouvrir une archive. |

Les archives GCA2 exigent le lecteur 0.11 ou plus récent. Les formats précédents GCA1, GCI9 et GCNC v8 gardent leurs lecteurs. Les anciens formats conservent leurs contrôles d’origine. Pour les archives anciennes en FNV-1a, comparez aussi une référence SHA-256 indépendante. Les fichiers contiennent leurs propres paramètres. La lecture ne dépend ni du GPU, ni d’un modèle externe, ni d’une connexion. Des modes ou noms de fichiers différents peuvent produire des archives différentes du même jeu.

## Bibliothèque et lancement Windows

```powershell
.\native-neuro.exe library "collection.gcnc" 8 "jeu.iso" "autre.3ds"
.\native-neuro.exe list "collection.gcnc"
.\native-neuro.exe extract "collection.gcnc" "autre-restaure.3ds" 1
.\native-neuro.exe read "collection.gcnc" "extrait.bin" 1048576 65536 8 1
.\native-neuro.exe latency "collection.gcnc" 1
```

La numérotation commence à zéro. Transférez toute la bibliothèque. Les noms de base sont conservés sans leurs dossiers.

L’interface Windows utilise .NET Framework 4.5 ou supérieur. La ligne de commande est autonome. Lancer crée une copie vérifiée dans %LOCALAPPDATA%\GCNC\Active, la réutilise et renouvelle son délai de 14 jours. Au prochain démarrage, le gestionnaire expire uniquement ses copies de cache dont l’empreinte est intacte. Aucune suppression des archives ou des jeux sources. Il faut assez de place libre pour la copie du jeu. Le lanceur appelle Dolphin avec -e ou transmet le chemin au programme 3DS choisi. L’émulateur doit accepter un fichier en argument. Le lecteur direct pour intégration native est fourni dans gcnc_core.dll avec gcnc.h. Windows ne monte pas de disque virtuel.

## Android 8 ou plus récent

L’APK est signé localement. Il embarque les bibliothèques arm64-v8a, armeabi-v7a, x86 et x86_64. Utilisez des fichiers locaux accessibles en lecture aléatoire. La création ne porte que sur une image à la fois. Pour une bibliothèque provenant du PC, entrez le numéro obtenu avec list. La commande Restaurer commence par reconstruire une copie temporaire avant le choix de la destination. Prévoyez de la place pour cette copie et le fichier final. Gardez l’application au premier plan. La sortie finale est relue et comparée en SHA-256 à la copie temporaire. Une copie interrompue chez un fournisseur de documents peut laisser une sortie partielle.

Ouvrir avec un émulateur partage en lecture seule un fichier virtuel pour Auto, Compact, Hybride et les bibliothèques GCA. L’application choisie doit prendre en charge les URI de contenu et la lecture aléatoire. En cas d’incompatibilité, utilisez Restaurer. Aucun émulateur ni jeu n’est inclus.

## Portée des tests

Les essais locaux couvrent Windows x64, l’exécutable x86 exécuté sur Windows x64 et un émulateur Android 16 x86_64. Les autres architectures sont compilées. Les modes Compact sur Windows x86 (un thread), Windows x64 (huit threads) et Android ont donné le même fichier pour le test Okiraku Bowling identifié par le même nom interne. La lecture de jeux dans un véritable émulateur de console et un second PC physique reste à valider. Les tests de portabilité ne constituent pas une garantie universelle.

