# SPDX-License-Identifier: MPL-2.0
# Reproducible Windows x64 C-ABI SDK packager for Project Laminar (PowerShell 5.1 compatible).
[CmdletBinding()]
param(
    [string]$BuildDir = "build",
    [string]$OutputDir = "dist",
    [string]$Configuration = "Release",
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$BuildPath = if ([System.IO.Path]::IsPathRooted($BuildDir)) { $BuildDir } else { Join-Path $RepoRoot $BuildDir }
$OutPath = if ([System.IO.Path]::IsPathRooted($OutputDir)) { $OutputDir } else { Join-Path $RepoRoot $OutputDir }

# Read exact version from CMakeLists.txt so package naming never drifts.
$CMakeText = Get-Content -Path (Join-Path $RepoRoot "CMakeLists.txt") -Raw
if ($CMakeText -notmatch 'project\(Laminar\s+VERSION\s+([0-9]+\.[0-9]+\.[0-9]+)') {
    throw "Could not parse Laminar VERSION from CMakeLists.txt"
}
$Version = $Matches[1]
$PkgName = "laminar-sdk-v$Version-win64"
$StageRoot = Join-Path $OutPath "stage"
$StageDir = Join-Path $StageRoot $PkgName
$ZipPath = Join-Path $OutPath "$PkgName.zip"

function Invoke-VsDevCmd {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) {
        throw "vswhere.exe not found. Install Visual Studio 2022 with C++ Desktop workload."
    }
    $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vsPath) {
        throw "Visual Studio x64 C++ tools not found."
    }
    $vsDevCmd = Join-Path $vsPath "Common7\Tools\VsDevCmd.bat"
    $envLines = cmd /c "`"$vsDevCmd`" -arch=x64 -host_arch=x64 >nul && set"
    if ($LASTEXITCODE -ne 0) {
        throw "VsDevCmd.bat failed with exit code $LASTEXITCODE"
    }
    foreach ($line in $envLines) {
        if ($line -match '^([^=]+)=(.*)$') {
            [System.Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], "Process")
        }
    }
}

if (-not (Get-Command cmake -ErrorAction SilentlyContinue) -or -not (Get-Command cl -ErrorAction SilentlyContinue)) {
    Write-Host "Loading Visual Studio x64 developer environment..."
    Invoke-VsDevCmd
}

$Generator = if (Get-Command ninja -ErrorAction SilentlyContinue) { "Ninja" } else { "Visual Studio 17 2022" }
Write-Host "Configuring Laminar v$Version ($Configuration, $Generator)..."
if ($Generator -eq "Ninja") {
    & cmake -S $RepoRoot -B $BuildPath -G Ninja "-DCMAKE_BUILD_TYPE=$Configuration"
} else {
    & cmake -S $RepoRoot -B $BuildPath -G $Generator -A x64
}
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed ($LASTEXITCODE)" }

Write-Host "Building laminar_shared, laminar_cli, laminar_tests..."
& cmake --build $BuildPath --config $Configuration --target laminar_shared laminar_cli laminar_tests
if ($LASTEXITCODE -ne 0) { throw "CMake build failed ($LASTEXITCODE)" }

if (-not $SkipTests) {
    $TestExe = Join-Path $BuildPath "bin\laminar_tests.exe"
    Write-Host "Running GPU verification tests: $TestExe"
    & $TestExe
    if ($LASTEXITCODE -ne 0) { throw "laminar_tests.exe failed ($LASTEXITCODE)" }
}

if (Test-Path $StageRoot) {
    Remove-Item -Path $StageRoot -Recurse -Force
}
New-Item -ItemType Directory -Path $OutPath -Force | Out-Null

Write-Host "Installing SDK component to $StageDir..."
& cmake --install $BuildPath --config $Configuration --component sdk --prefix $StageDir
if ($LASTEXITCODE -ne 0) { throw "CMake install failed ($LASTEXITCODE)" }

# Create deterministic ZIP with POSIX forward-slash entry names (no Compress-Archive quirks).
if (Test-Path $ZipPath) {
    Remove-Item -Path $ZipPath -Force
}
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
$fs = [System.IO.File]::Open($ZipPath, [System.IO.FileMode]::CreateNew)
try {
    $zip = New-Object System.IO.Compression.ZipArchive($fs, [System.IO.Compression.ZipArchiveMode]::Create, $false)
    try {
        $files = Get-ChildItem -Path $StageDir -File -Recurse | Sort-Object FullName
        foreach ($f in $files) {
            $rel = $f.FullName.Substring($StageDir.Length + 1).Replace('\', '/')
            $entryName = "$PkgName/$rel"
            [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $f.FullName, $entryName, [System.IO.Compression.CompressionLevel]::Optimal) | Out-Null
        }
    } finally {
        $zip.Dispose()
    }
} finally {
    $fs.Dispose()
}

# Clean up temporary staging directory.
Remove-Item -Path $StageRoot -Recurse -Force

# Generate SHA256SUMS.txt (LF-terminated lowercase hex, compatible with sha256sum -c).
$checksumTargets = @()
$existingBaseZip = Join-Path $OutPath "Laminar-v$Version-win-x64.zip"
if (Test-Path $existingBaseZip) {
    $checksumTargets += $existingBaseZip
}
$checksumTargets += $ZipPath

$sumLines = @()
foreach ($t in $checksumTargets) {
    $hash = (Get-FileHash -Algorithm SHA256 -Path $t).Hash.ToLowerInvariant()
    $name = [System.IO.Path]::GetFileName($t)
    $sumLines += "$hash  $name"
}
$sumsPath = Join-Path $OutPath "SHA256SUMS.txt"
[System.IO.File]::WriteAllText($sumsPath, ($sumLines -join "`n") + "`n", [System.Text.UTF8Encoding]::new($false))

Write-Host ""
Write-Host "SDK packaged successfully:"
Write-Host "  ZIP:  $ZipPath ($((Get-Item $ZipPath).Length) bytes)"
Write-Host "  SUMS: $sumsPath"
Get-Content $sumsPath
