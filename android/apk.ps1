param([switch]$TestBuild,[string]$Sdk="$env:LOCALAPPDATA/Android/Sdk")
$ErrorActionPreference='Stop'
$bt="$Sdk/build-tools/35.0.0"
$api="$Sdk/platforms/android-35/android.jar"
$mode=if($TestBuild){'qa'}else{'release'}
$root="$pwd/target/android-$mode"
$classes="$root/classes"
New-Item -ItemType Directory -Force -Path $classes | Out-Null
$manifest=Get-Content android/AndroidManifest.xml -Raw
$sources=@('android/App.java','android/Disc.java')
if($TestBuild){
 $sources+='android/Check.java'
 $manifest=$manifest.Replace('<application ','<application android:debuggable="true" ').Replace('</manifest>','<instrumentation android:name=".Check" android:targetPackage="org.gcnc"/></manifest>')
}
[System.IO.File]::WriteAllText("$root/AndroidManifest.xml", $manifest, (New-Object System.Text.UTF8Encoding($false)))
javac -encoding UTF-8 -source 8 -target 8 -bootclasspath "$api;$bt/core-lambda-stubs.jar" -d $classes @sources
if($LASTEXITCODE){throw 'javac'}
$files=(Get-ChildItem "$classes/org/gcnc" -Filter '*.class').FullName
& "$bt/d8.bat" --min-api 26 --lib $api --output $root @files
if($LASTEXITCODE){throw 'dex'}
& "$bt/aapt2.exe" link -I $api --manifest "$root/AndroidManifest.xml" -o "$root/base.apk"
if($LASTEXITCODE){throw 'manifest'}
jar uf "$root/base.apk" -C $root classes.dex
if($LASTEXITCODE){throw 'jar dex'}
jar uf0 "$root/base.apk" -C target/apk lib
if($LASTEXITCODE){throw 'jar lib'}
& "$bt/zipalign.exe" -f -P 16 4 "$root/base.apk" "$root/aligned.apk"
if($LASTEXITCODE){throw 'align'}
& "$bt/zipalign.exe" -c -P 16 4 "$root/aligned.apk"
if($LASTEXITCODE){throw 'align check'}
$keydir=New-Item -ItemType Directory -Force -Path "$env:LOCALAPPDATA/GCNC/signing"
$ks="$keydir/android.p12"
$pwfile="$keydir/android.xml"
if(!(Test-Path $ks)){
 $pwdkey=ConvertTo-SecureString (([guid]::NewGuid().ToString('N'))+([guid]::NewGuid().ToString('N'))) -AsPlainText -Force
 $pwdkey | Export-Clixml -LiteralPath $pwfile
 $env:GCNC_STORE=([System.Net.NetworkCredential]::new('', $pwdkey)).Password
 keytool -genkeypair -alias gcnc -storetype PKCS12 -keyalg RSA -keysize 3072 -validity 10000 -dname "CN=GCNC local" -keystore $ks -storepass:env GCNC_STORE
 if($LASTEXITCODE){throw 'keystore'}
}
try{
 $env:GCNC_STORE=([System.Net.NetworkCredential]::new('',(Import-Clixml -LiteralPath $pwfile))).Password
 & "$bt/apksigner.bat" sign --ks $ks --ks-pass env:GCNC_STORE --out "$root/gcnc.apk" "$root/aligned.apk"
 if($LASTEXITCODE){throw 'signature'}
 & "$bt/apksigner.bat" verify --verbose "$root/gcnc.apk"
 if($LASTEXITCODE){throw 'verification'}
}finally{Remove-Item Env:GCNC_STORE -ErrorAction SilentlyContinue}

