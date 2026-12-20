# Install for the current Windows user. No system or policy changes.
[CmdletBinding()]
param(
    [string]$Source = 'https://github.com/EntasisLabs/shashi-one/releases/download/v0.1.0-preview.1',
    [switch]$Start
)
$ErrorActionPreference = 'Stop'
if (-not [Environment]::Is64BitOperatingSystem -or !$env:LOCALAPPDATA) {throw 'This build needs Windows x64.'}
$ParentDir = Join-Path $env:LOCALAPPDATA 'ShashiOne'
$Dest = Join-Path $ParentDir 'v11-preview1'
$Exe = Join-Path $Dest 'shashi.exe'
$Model = 'shashi-one-v11.shashi'
$ExeHash = '386cd4e1e4c4b0e322ce04aeb335ca934f63644c05058baba4492706423d8fec'
$ModelHash = '603b1eadb0c33833812cf5b1871aa9fc7262ee544f268c9eacef313574813240'
function Test-ShashiFile($FilePath,$Expected) {
    if ((Get-FileHash -LiteralPath $FilePath -Algorithm SHA256).Hash -ne $Expected) {
        throw "Unexpected SHA-256 for $FilePath. Installation stopped."
    }
}
function Get-ShashiFile($Name,$Digest) {
    $Out = Join-Path $TempDir $Name
    if ($Source -match '^https://') {
        & curl.exe --proto '=https' --proto-redir '=https' -fL --retry 2 -o $Out "$($Source.TrimEnd('/'))/$Name"
        if ($LASTEXITCODE) {throw "Could not download $Name"}
    } else {
        Copy-Item -LiteralPath (Join-Path $Source $Name) -Destination $Out
    }
    Test-ShashiFile $Out $Digest
    return $Out
}
function Confirm-Shashi($Folder) {
    $Binary = Join-Path $Folder 'shashi.exe'
    $Weights = Join-Path $Folder $Model
    Test-ShashiFile $Binary $ExeHash
    Test-ShashiFile $Weights $ModelHash
    & $Binary --model $Weights verify
    if ($LASTEXITCODE) {throw 'Model verification failed.'}
}
if (Test-Path -LiteralPath $Dest) {
    Confirm-Shashi $Dest
} else {
    New-Item -ItemType Directory -Force -Path $ParentDir | Out-Null
    $TempDir = Join-Path $ParentDir ([guid]::NewGuid().ToString())
    New-Item -ItemType Directory -Path $TempDir | Out-Null
    try {
        $Archive = Get-ShashiFile 'shashi-v11-windows-x86_64-cuda.zip' '0f7a93ab9efbe9b64edf1c030774a221c35e70da1ea5abf9a4af0bf036456cf9'
        Expand-Archive -LiteralPath $Archive -DestinationPath $TempDir
        Remove-Item -LiteralPath $Archive
        $First = Get-ShashiFile "$Model.part1" 'c57860dea5625f468ac175c866a7acbd82d5d7e8081c3c75c18acfaea1e07f04'
        $Second = Get-ShashiFile "$Model.part2" 'f9d3b6e4bdc829e3544ec21001c088d63fb717d6eb7f2626e3ec1eace050ad5f'
        $WriteStream = [IO.File]::OpenWrite($First)
        try {
            $WriteStream.Position = $WriteStream.Length
            $ReadStream = [IO.File]::OpenRead($Second)
            try { $ReadStream.CopyTo($WriteStream) } finally { $ReadStream.Dispose() }
        } finally { $WriteStream.Dispose() }
        Remove-Item -LiteralPath $Second
        Rename-Item -LiteralPath $First -NewName $Model
        Confirm-Shashi $TempDir
        [IO.Directory]::Move($TempDir,$Dest)
    } finally {
        if (Test-Path -LiteralPath $TempDir) { Remove-Item -LiteralPath $TempDir -Recurse -Force }
    }
}
Write-Host "Start local chat with & '$Exe' serve"
Write-Host 'Open http://127.0.0.1:8787 after startup.'
if ($Start) { & $Exe --model (Join-Path $Dest $Model) serve }
