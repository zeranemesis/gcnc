# GCNC 0.15.0+best pour Windows x64

Cette version de test ajoute la commande `best` pour archiver des jeux peu utilisés. Elle conserve le format et les prédicteurs de GCNC 0.15. Les lecteurs 0.15 peuvent restaurer les fichiers. Le changement concerne le découpage et la mise en commun de fragments. Aucun réseau supplémentaire à télécharger.

## Utilisation dans PowerShell

Décompressez le ZIP puis ouvrez PowerShell dans le dossier contenant gcnc.exe. Adaptez les noms des fichiers. Choisissez des chemins de sortie libres.

```powershell
.\gcnc.exe best jeu.gcnc 8 "D:\Images\Jeu.iso"
.\gcnc.exe best collection.gcnc 8 "D:\Images\A.3ds" "D:\Images\B.3ds"
.\gcnc.exe list collection.gcnc
.\gcnc.exe verify collection.gcnc
.\gcnc.exe extract collection.gcnc retour.3ds 0 8
.\gcnc.exe protect collection.gcnc collection.gcr
```

Le nombre 8 règle les threads de compression ou d’extraction. L’identifiant 0 désigne la première image. Conservez l’empreinte affichée après `selected SHA256` séparément. La commande `verify` accepte cette empreinte comme dernier argument. Les lignes SHA256 précédentes peuvent concerner les essais intermédiaires. Conservez les originaux et une sauvegarde indépendante.

## Choix du mode

- `best` compare le mode standard au découpage fin et conserve le plus petit résultat, avec priorité au standard en cas d’égalité. Chaque compression est vérifiée et la sélection est à nouveau comparée aux images avant enregistrement. L’opération nécessite de la place pour deux archives temporaires et davantage de RAM.
- Sur 64 bits, le deuxième essai s’active jusqu’à 512 Mio par image et 1 Gio pour le lot. Pour une ou deux images, seuil minimal de 128 octets pour le découpage ordinaire. Pour trois ou plus, 256 octets. Les fragments sont regroupés jusqu’à 64 Kio quand leurs voisins sont sans ambiguïté. Certains blocs spéciaux ou déjà longs dépassent ce seuil.
- Hors limites, seule la méthode standard est utilisée. En cas d’erreur de traitement, la commande s’arrête sans publier d’archive incomplète. Les sorties existantes sont refusées.
- La sélection minimise la taille. Pour privilégier la rapidité de création, gardez `auto` pour un fichier ou `library` pour plusieurs. Sur PC à mémoire limitée, utilisez `compact`.

Les sources se trouvent dans le dossier source. Pour reconstruire dans ce dossier avec Rust et MSVC x64, lancez `cargo build --release --locked --bin gcnc`. Les tests se lancent avec `cargo test --release --locked`.

