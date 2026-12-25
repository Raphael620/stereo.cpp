[CmdletBinding()]
param(
    [ValidateSet('Ninja', 'Visual Studio 17 2022')]
    [string] $Generator = 'Ninja',
    [string] $BuildDir = 'tmp/builds/build',
    [switch] $SourceGgml,
    [switch] $Tests
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$args = @('-S', $root, '-B', (Join-Path $root $BuildDir), '-G', $Generator)
if ($SourceGgml) { $args += '-DSTEREO_USE_PREBUILT_GGML=OFF' }
if ($Tests) { $args += '-DSTEREO_BUILD_TESTS=ON' }

cmake @args
cmake --build (Join-Path $root $BuildDir) --parallel

if ($Tests) {
    ctest --test-dir (Join-Path $root $BuildDir) --output-on-failure
}

Write-Host "Built stereo.cpp in $(Join-Path $root $BuildDir)"
