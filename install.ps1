$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

if (-not [Environment]::Is64BitOperatingSystem) {
  throw "tela requires 64-bit Windows (x86_64)."
}
$Arch = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
if ($Arch -ne "AMD64") {
  throw "tela requires Windows x86_64 (detected $Arch)."
}

$Repo = "sfumato-ai/tela"
$Asset = "tela-windows-x86_64.zip"
$Version = if ($env:TELA_VERSION) { $env:TELA_VERSION } else { "latest" }
$InstallDir = if ($env:TELA_INSTALL_DIR) { $env:TELA_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA "tela" }

if ($Version -eq "latest") {
  $Url = "https://github.com/$Repo/releases/latest/download/$Asset"
} else {
  $Tag = if ($Version.StartsWith("v")) { $Version } else { "v$Version" }
  $Url = "https://github.com/$Repo/releases/download/$Tag/$Asset"
}

$Tmp = Join-Path ([IO.Path]::GetTempPath()) ("tela-install-" + [Guid]::NewGuid().ToString("N"))
$Archive = Join-Path $Tmp $Asset
$PrevProgress = $ProgressPreference

try {
  New-Item -ItemType Directory -Force -Path $Tmp | Out-Null
  $ProgressPreference = "SilentlyContinue"
  Write-Host "Downloading $Asset ($Version)..."
  Invoke-WebRequest -Uri $Url -OutFile $Archive -UseBasicParsing
  Add-Type -AssemblyName System.IO.Compression.FileSystem
  $Zip = [IO.Compression.ZipFile]::OpenRead($Archive)
  try {
    $HasBin = [bool]($Zip.Entries | Where-Object { $_.FullName -eq "bin/tela.exe" })
  } finally {
    $Zip.Dispose()
  }
  if (-not $HasBin) {
    throw "Archive missing bin/tela.exe"
  }
  New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
  Expand-Archive -Path $Archive -DestinationPath $InstallDir -Force
} finally {
  $ProgressPreference = $PrevProgress
  Remove-Item -Recurse -Force $Tmp -ErrorAction SilentlyContinue
}

$BinDir = Join-Path $InstallDir "bin"
$NormBin = $BinDir.TrimEnd("\")
$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
$Entries = @()
if ($UserPath) { $Entries = @($UserPath -split ";" | Where-Object { $_ -ne "" }) }
$HasUserPath = [bool]($Entries | Where-Object { $_.TrimEnd("\") -ieq $NormBin })
if (-not $HasUserPath) {
  [Environment]::SetEnvironmentVariable("Path", (($Entries + $BinDir) -join ";"), "User")
}

$SessionEntries = @($env:Path -split ";" | Where-Object { $_ -ne "" })
if (-not ($SessionEntries | Where-Object { $_.TrimEnd("\") -ieq $NormBin })) {
  $env:Path = "$BinDir;$env:Path"
}

$TelaExe = Join-Path $BinDir "tela.exe"
$ErrorActionPreference = "Continue"
& $TelaExe --help *> $null
if ($LASTEXITCODE -ne 0) {
  throw "$TelaExe failed --help check."
}

Write-Host "Installed tela to $TelaExe"
& $TelaExe doctor
if (-not $HasUserPath) {
  Write-Host "`nAdded $BinDir to User PATH (restart open terminals to pick it up)."
}
