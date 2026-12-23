param([Parameter(Mandatory=$true)][string]$Archive, [string]$Manifeste, [string[]]$Originaux, [ValidateSet('x64','x86')][string]$Lecteur='x86')
$ErrorActionPreference='Stop'
$readerPath=Join-Path $PSScriptRoot "$Lecteur/native-neuro.exe"
$archivePath=(Resolve-Path -LiteralPath $Archive).Path
if (!$Manifeste) { $Manifeste="$archivePath.json" }
function Get-GcncProofHash([string]$p) {
    (Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash
}
if ($Originaux -and (Test-Path -LiteralPath $Manifeste)) { throw 'Manifest already exists' }
    $list = @(& $readerPath list --json $archivePath)
    if ($LASTEXITCODE -ne 0) {throw 'Cannot read archive index'}
    $index = ($list -join '') | ConvertFrom-Json
if ($Originaux) {
    if ($index.games.Count -ne $Originaux.Count) {throw 'Wrong number of originals'}
    $proof = [pscustomobject]@{
        archive=Get-GcncProofHash $archivePath
        images=@(foreach($p in $Originaux){ Get-GcncProofHash $p })
    }
} else {
    $proof=Get-Content -LiteralPath $Manifeste -Raw -Encoding UTF8|ConvertFrom-Json
    if ((Get-GcncProofHash $archivePath) -ne $proof.archive) { throw 'Archive hash mismatch' }
}
if ($proof.images.Count -ne $index.games.Count -or $proof.images.Count -lt 1) {throw 'Empty manifest'}
$dir=Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $dir | Out-Null
$out=Join-Path $dir 'image.bin'
try {
    for ($i=0; $i -lt $proof.images.Count; $i++) {
        & $readerPath extract $archivePath $out $i 4
        if ($LASTEXITCODE -ne 0) {throw 'Extraction failed'}
        if ((Get-GcncProofHash $out) -ne $proof.images[$i]) { throw "Image $i mismatch" }
        Remove-Item -LiteralPath $out
    }
    if ($Originaux) {
        $json=$proof|ConvertTo-Json
        New-Item -ItemType File -Path $Manifeste -Value $json -ErrorAction Stop | Out-Null
    }
    Write-Output "OK $($proof.images.Count) images. Archive SHA256 $($proof.archive)"
} finally {
    if (Test-Path -LiteralPath $out) {Remove-Item -LiteralPath $out}
    [IO.Directory]::Delete($dir)
}
