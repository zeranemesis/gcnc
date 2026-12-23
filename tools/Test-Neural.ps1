param([ValidateSet("x86","x64")][string]$Architecture="x86")
$ErrorActionPreference='Stop'
$reader=Join-Path $PSScriptRoot "$Architecture/native-neuro.exe"
$fixture=Join-Path $PSScriptRoot 'reference.gcnc'
$archiveHash='ab5161b8d9cf961662595ccaa7a6abc8f1e4257e4e7b137c6e4460fa9b8d34ce'
$dataHash='566ca73d446cc0c52115e2a84240634672f2f3d47ace8bb4c804d9b886440696'
function Assert-GcncBytes([string]$Path,[string]$Hash) {
    if ((Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -ne $Hash) {throw "Mismatch $Path"}
}
Assert-GcncBytes $fixture $archiveHash
$d=Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $d | Out-Null
$out=Join-Path $d 'signal.bin'
$back=Join-Path $d 'again.gcnc'
try {
    & $reader extract $fixture $out 0 2
    if ($LASTEXITCODE -ne 0) {throw 'Decode failed'}
    Assert-GcncBytes $out $dataHash
    foreach($threads in 1,4) {
        & $reader neural $back $threads $out
        if ($LASTEXITCODE -ne 0) {throw 'Encode failed'}
        Assert-GcncBytes $back $archiveHash
        Remove-Item -LiteralPath $back
    }
    Write-Output "OK $Architecture SHA256 $archiveHash"
} finally {
    if(Test-Path -LiteralPath $out){Remove-Item -LiteralPath $out}
    if(Test-Path -LiteralPath $back){Remove-Item -LiteralPath $back}
    [IO.Directory]::Delete($d)
}
