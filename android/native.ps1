param([string]$Sdk="$env:LOCALAPPDATA/Android/Sdk")
$ErrorActionPreference="Stop"
$ndk=Get-ChildItem "$Sdk/ndk" -Directory | Sort-Object Name -Descending | Select-Object -First 1
$bin="$($ndk.FullName)/toolchains/llvm/prebuilt/windows-x86_64/bin"
$prevRustflags=$env:RUSTFLAGS
try {
    foreach($row in @("x86_64-linux-android x86_64 x86_64-linux-android","aarch64-linux-android arm64-v8a aarch64-linux-android","armv7-linux-androideabi armeabi-v7a armv7a-linux-androideabi","i686-linux-android x86 i686-linux-android")){
        $target,$abi,$prefix=$row.Split(' ')
        $key="CARGO_TARGET_"+$target.ToUpper().Replace('-','_')+"_LINKER"
        Set-Item "env:$key" "$bin/${prefix}26-clang.cmd"
        # Enforce 16 KiB ELF segment alignment for Android 15/16+ page-size compliance.
        $env:RUSTFLAGS="-C link-arg=-Wl,-z,max-page-size=16384"
        cargo build --locked --release --lib --target $target
        if($LASTEXITCODE){throw "cargo $abi"}
        New-Item -ItemType Directory -Force -Path "target/apk/lib/$abi" | Out-Null
        Copy-Item -LiteralPath "target/$target/release/libgcnc_core.so" -Destination "target/apk/lib/$abi/libgcnc_core.so"
    }
} finally {
    if ($null -eq $prevRustflags) { Remove-Item Env:RUSTFLAGS -ErrorAction SilentlyContinue } else { $env:RUSTFLAGS=$prevRustflags }
}