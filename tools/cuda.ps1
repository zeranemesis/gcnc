$cc=(Get-ChildItem 'C:/Program Files/Microsoft Visual Studio/18/Insiders/VC/Tools/MSVC' -Directory| Sort-Object Name -Descending |Select-Object -First 1).FullName
nvcc -O3 -arch=sm_89 -allow-unsupported-compiler -ccbin "$cc/bin/Hostx64/x64" tools/pilot.cu -o target/release/gcnc-pilot.exe
