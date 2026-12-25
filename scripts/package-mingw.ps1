# Windows x64, source-ggml, -DBUILD_SHARED_LIBS=OFF. Uses the build's compiler.
param(
    [string]$Build = "$PSScriptRoot/../tmp/builds/build-source",
    [string]$OutDir = "$PSScriptRoot/../tmp/win-x64-cpu"
)
$ErrorActionPreference = 'Stop'
$cache = Get-Content -LiteralPath (Join-Path $Build 'CMakeCache.txt')
if ($cache -match '^(STEREO_USE_PREBUILT_GGML|STEREO_GGML_CUDA|STEREO_BUILD_SHARED|BUILD_SHARED_LIBS):BOOL=ON$') {
    throw 'Expected a static source-ggml CPU build.'
}
$compiler = ($cache -match '^CMAKE_CXX_COMPILER:[^=]+=')[0] -replace '^[^=]+=',''
$bin = Split-Path -Parent $compiler
$exe = Join-Path $Build 'examples/cli/stereo-cli.exe'
if (!(Test-Path -LiteralPath $exe) -or !(Test-Path -LiteralPath (Join-Path $bin 'g++.exe'))) {
    throw 'Build stereo-cli with MinGW first.'
}
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
Copy-Item -LiteralPath $exe -Destination $OutDir -Force
foreach ($name in 'libgcc_s_seh-1.dll','libstdc++-6.dll','libwinpthread-1.dll','libgomp-1.dll','libdl.dll') {
    $dll = Join-Path $bin $name
    if (Test-Path -LiteralPath $dll) {
        Copy-Item -LiteralPath $dll -Destination $OutDir -Force
    }
}
$savedPath = $env:Path
Push-Location -LiteralPath $OutDir
try {
    $env:Path = "$env:SystemRoot\System32;$env:SystemRoot"
    & .\stereo-cli.exe --version
    if ($LASTEXITCODE -ne 0) { throw "Isolated launch failed ($LASTEXITCODE). Check runtime DLLs." }
} finally {
    $env:Path = $savedPath
    Pop-Location
}
