@echo off
setlocal
cd /d "%~dp0"
set "cpu=x86"
if /I "%PROCESSOR_ARCHITECTURE%"=="AMD64" set "cpu=x64"
if /I "%PROCESSOR_ARCHITEW6432%"=="AMD64" set "cpu=x64"
if /I "%PROCESSOR_ARCHITECTURE%"=="ARM64" set "cpu=arm64"
if /I "%PROCESSOR_ARCHITEW6432%"=="ARM64" set "cpu=arm64"
echo GCNC 0.23.0 - %cpu%
set "hash=cb919f57e1fb1b82de744f7ddc4eb4b6abefbe97820c38b1a3b8d50962231e82"
set "expected=57a7a22d49f3ca534f6888cee824996ea0bd888be06ec7516e8d30fa3e984114"
"%cpu%\gcnc.exe" verify test.gcnc %hash% | findstr /C:"%expected%" >nul
if errorlevel 1 goto failed
set GCNC_SCALAR=1
"%cpu%\gcnc.exe" verify test.gcnc %hash% | findstr /C:"%expected%" >nul
if errorlevel 1 goto failed
echo Test reussi avec et sans acceleration AVX2 disponible.
if /i not "%~1"=="quiet" pause
exit /b 0
:failed
echo Echec. Conservez vos originaux.
if /i not "%~1"=="quiet" pause
exit /b 1
