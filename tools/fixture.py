"""Create a public synthetic transfer fixture with no game bytes."""
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

exe = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()
out.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory() as tmp:
    sample = Path(tmp) / 'image'
    data = b'GCNC PORTABILITY 11\0' + bytes(range(256))*512
    data += b''.join(hashlib.sha256(i.to_bytes(4, 'little')).digest() for i in range(3300))
    data += bytes((i//21+3*i)%256 for i in range(250000))
    sample.write_bytes(data)
    packed = out / 'test.gcnc'
    subprocess.run([exe, 'compact', sample, packed, '2'], check=True)
    checksum = hashlib.sha256(packed.read_bytes()).hexdigest()
    raw = hashlib.sha256(data).hexdigest()
    (out / 'test.gcnc.sha256').write_text(checksum+'\n', encoding='ascii')
    (out / 'Test-PC.cmd').write_text(f'''@echo off
setlocal
cd /d "%~dp0"
echo Test GCNC normal
native-neuro.exe verify test.gcnc {checksum} | findstr /C:"{raw}" >nul
if errorlevel 1 goto failed
set GCNC_SCALAR=1
echo Test sans AVX2
native-neuro.exe verify test.gcnc {checksum} | findstr /C:"{raw}" >nul
if errorlevel 1 goto failed
echo Test reussi. Le fichier temoin est identique.
if /i not "%~1"=="quiet" pause
exit /b 0
:failed
echo Echec de verification. Conservez les fichiers originaux.
if /i not "%~1"=="quiet" pause
exit /b 1
''', encoding='ascii')

