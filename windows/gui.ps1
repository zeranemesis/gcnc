& "$env:SystemRoot/Microsoft.NET/Framework64/v4.0.30319/csc.exe" /nologo /target:winexe /platform:anycpu /codepage:65001 /optimize+ /out:target\NativeNeuro-Windows.exe windows\Launcher.cs
if(!$LASTEXITCODE){$p=Start-Process -FilePath "$pwd/target/NativeNeuro-Windows.exe" -ArgumentList '--smoke' -WindowStyle Hidden -PassThru -Wait; $p.ExitCode}
