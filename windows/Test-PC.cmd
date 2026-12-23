@echo off
setlocal
cd /d "%~dp0"
set "cpu=x86"
if /I "%PROCESSOR_ARCHITECTURE%"=="AMD64" set "cpu=x64"
if /I "%PROCESSOR_ARCHITEW6432%"=="AMD64" set "cpu=x64"
if /I "%PROCESSOR_ARCHITECTURE%"=="ARM64" set "cpu=x64"
if /I "%PROCESSOR_ARCHITECTURE%"=="ARM64" if exist arm64\native-neuro.exe set "cpu=arm64"
set "exe=%cpu%\native-neuro.exe"
set "tmpdir=%TEMP%\native-neuro-test-%RANDOM%%RANDOM%"
echo Native Neuro 0.26.0 - %cpu%
mkdir "%tmpdir%" || goto failed
rem The program compresses itself with and without AVX2: same archive, exact copies.
set GCNC_SCALAR=
"%exe%" ncm "%tmpdir%\a.gcnc" 2 "%exe%" >nul 2>&1 || goto failed
"%exe%" extract "%tmpdir%\a.gcnc" "%tmpdir%\a.bin" 0 >nul 2>&1 || goto failed
fc /b "%exe%" "%tmpdir%\a.bin" >nul || goto failed
set GCNC_SCALAR=1
"%exe%" ncm "%tmpdir%\b.gcnc" 1 "%exe%" >nul 2>&1 || goto failed
fc /b "%tmpdir%\a.gcnc" "%tmpdir%\b.gcnc" >nul || goto failed
"%exe%" extract "%tmpdir%\a.gcnc" "%tmpdir%\b.bin" 0 >nul 2>&1 || goto failed
fc /b "%exe%" "%tmpdir%\b.bin" >nul || goto failed
call :clean
echo Test reussi avec et sans acceleration AVX2 disponible.
if /i not "%~1"=="quiet" pause
exit /b 0
:failed
call :clean
echo Echec. Conservez vos originaux.
if /i not "%~1"=="quiet" pause
exit /b 1
:clean
if not exist "%tmpdir%" exit /b 0
del /q "%tmpdir%\a.gcnc" "%tmpdir%\b.gcnc" "%tmpdir%\a.bin" "%tmpdir%\b.bin" 2>nul
rmdir "%tmpdir%"
exit /b 0
