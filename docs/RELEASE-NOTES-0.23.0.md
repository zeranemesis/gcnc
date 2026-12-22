# GCNC 0.23.0 — Notes de version

**Compresseur 100 % neuronal pur sans perte (`GC12` / NCM v4) · Windows (x64/x86/ARM64) & Android (16 KiB)**

## Nouveautés majeures

1. **Moteur 100 % neuronal pur en entiers (`GC12` / NCM v4)** :
   - Zéro LZ77, zéro table de poids statique (`0` octet embarqué), déterministe au bit près en AVX2, ARM NEON, WASM SIMD128 et mode scalaire (`GCNC_SCALAR=1`).
   - **Mémoire associative plein horizon 4 MiB** (`h4` 1M slots + `h8` 1M slots + `h6` 262K + `h3` 131K) + indexation creuse pendant les rafales `64B -> 16B -> 4B -> 1B`.
   - **Porte neurale `resume_gate` 1 bit** (re-synchronisation instantanée après édition ponctuelle de 1 octet).
   - **Tête neurale Auto-Stride 2D/pixels en ligne** (verrouille automatiquement sur `2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 128` octets) + **mixeur SIMD à 2 étages** + **`StateMap` pré-étiré**.
   - **Encodage parallèle en 2 vagues (`pairs -> impairs`)** offrant automatiquement un horizon glissant continu de 4 MiB via `Record 20`.

2. **Extraction bijective et re-compression neurale 100 % automatiques** :
   - Détecte et déballe automatiquement les flux embarqués **`Yaz0`**, **`LZ11`/`CPRS`**, **`LZ10`** (`0x10`), **`zlib`/`DEFLATE`** (validé par `Adler-32`), **GameCube `LFG`** (`475:1`) et **`.thp` MJPEG** (recodage neuronal sans perte), puis déduplique globalement et compresse le tout en 100 % neuronal — reconstruction garantie bit-à-bit identique (même SHA-256).

3. **Automatisé par défaut sur PC & Android** :
   - **CLI 1-clic / glisser-déposer** : `gcnc monjeu.3ds` (ou plusieurs jeux) compresse automatiquement en `GC12` 100 % neuronal avec contrôle SHA-256.
   - **Launcher Windows (`GCNC-Windows.exe`)** : mode par défaut **« Neuronal 100% • auto »**.
   - **APK Android (`GCNC-0.23.0-Android.apk`)** : bouton **Compresser** connecté directement à `GC12` (4 ABIs, alignement 16 KiB ELF + `zipalign -P 16 4`, signature v2/v3).

4. **Rétrocompatibilité & cache de restauration** :
   - 100 % rétrocompatible avec `GCA1..GCA9`, `GC10`, `GC11`, `GCI9`, `GCNC v8/v9` et `GCR1`.
   - Restauration optimisée par lectures triées par offset disque et éviction exacte (Belady).

## Benchmarks vérifiés (100 % SHA-256 bit-à-bit)

| Jeu / Groupe | Brut | `Shared` (`GC11`) | **`NCM v4` (`GC12`)** | Gain vs `Shared` | Éco stockage |
|---|---:|---:|---:|---:|---:|
| Crazy Taxi (GameCube) | 159,25 Mo | 77,05 Mo | **73,68 Mo** | **+3,37 Mo (+4,38 %)** | 53,73 % |
| 3DS Family Tennis (3 éd.) | 220,84 Mo | 33,09 Mo | **31,78 Mo** | **+1,31 Mo (+3,95 %)** | **85,61 %** |
| Okiraku Bowling (3DS) | 28,30 Mo | 15,39 Mo | **14,81 Mo** | **+0,58 Mo (+3,78 %)** | 47,67 % |
| Mario Kart DS (NDS) | 33,55 Mo | 17,62 Mo | **16,99 Mo** | **+0,63 Mo (+3,55 %)** | 49,36 % |
| ARC STYLE Soccer (3DS) | 52,36 Mo | 9,02 Mo | **8,72 Mo** | **+0,30 Mo (+3,33 %)** | **83,35 %** |
| 3DS Okiraku/Family Kart (3 éd.) | 227,98 Mo | 26,22 Mo | **25,58 Mo** | **+0,64 Mo (+2,43 %)** | **88,78 %** |
| **TOTAL (6 benchmarks)** | **722,28 Mo** | **178,39 Mo** | **171,56 Mo** | **+6,83 Mo (+3,83 %)** | **76,25 %** |
