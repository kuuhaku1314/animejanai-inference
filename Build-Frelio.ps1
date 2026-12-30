#Requires -Version 7.0
# Frelio CUDA-only runtime, one build for RTX 30, 40 and 50.
[CmdletBinding()]
param(
    [string]$Toolkit = $env:CUDA_PATH,
    [string]$Destination = "$PSScriptRoot/build/frelio",
    [ValidateRange(1,32)][int]$Jobs = 7
)
$ErrorActionPreference = 'Stop'
$base = '916b7418cb597270e8c296794f75208210c3330e'
& git -C $PSScriptRoot merge-base --is-ancestor $base HEAD
if ($LASTEXITCODE) { throw 'Check the inference baseline and fetch the full repository history.' }
$Toolkit = (Resolve-Path -LiteralPath $Toolkit).Path
$nvcc = Join-Path $Toolkit 'bin/nvcc.exe'
if (!(Test-Path -LiteralPath $nvcc)) { throw 'Specify a CUDA toolkit using -Toolkit.' }
$vswhere = Join-Path ([Environment]::GetFolderPath('ProgramFilesX86')) 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vs) { throw 'Install Visual Studio 2022 C++ x64 tools.' }
$dest = (New-Item -ItemType Directory -Force -Path $Destination).FullName
$oldEnv = [Environment]::GetEnvironmentVariables()
try {
    & "$vs/Common7/Tools/Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation | Out-Null
    $env:CUDA_PATH = $Toolkit
    $env:PATH = "$env:CUDA_PATH\bin;$env:PATH"
    $env:CUDACXX = $nvcc
    $env:_LINK_ = '/PDBALTPATH:%_PDB%'
    $cc = (Get-Command cl.exe).Source
    $arch = '80-real;86-real;89-real;120-real;80-virtual'
    $flags = @(
        "-DCMAKE_C_COMPILER=$cc", "-DCMAKE_CXX_COMPILER=$cc", "-DCMAKE_CUDA_HOST_COMPILER=$cc",
        "-DCUDAToolkit_ROOT=$Toolkit", "-DCMAKE_CUDA_COMPILER=$nvcc", '-DCMAKE_BUILD_TYPE=Release',
        '-DCMAKE_CUDA_ARCHITECTURES=75-real;80-real;86-real;89-real;90-real;100-real;120-real;120-virtual',
        "-DAJI_NATIVE_CUDA_ARCHITECTURES=$arch", '-DCMAKE_CUDA_FLAGS=--threads 5', '-DAJI_NVINFER=nvinfer_11'
    )
    & cmake -G Ninja -S $PSScriptRoot -B "$dest/build" @flags
    if ($LASTEXITCODE) { throw 'CMake configure failed.' }
    & cmake --build "$dest/build" --target aji aji_cuda -j $Jobs
    if ($LASTEXITCODE) { throw 'CUDA build failed.' }
    $hashes = [ordered]@{}
    foreach ($dll in 'aji.dll','aji_cuda.dll') {
        $hashes[$dll] = (Get-FileHash -LiteralPath "$dest/build/$dll").Hash
    }
    [ordered]@{
        component = 'animejanai-inference'
        upstream = $base
        commit = (git -C $PSScriptRoot rev-parse HEAD)
        modified = [bool](git -C $PSScriptRoot status --porcelain)
        architectures = $arch
        compiler = (& $nvcc --version | Select-String 'release ' | ForEach-Object Line)
        binaries = $hashes
    } | ConvertTo-Json -Depth 3 | Set-Content "$dest/manifest.json" -Encoding utf8NoBOM
    Get-Item "$dest/manifest.json"

} finally {
    # Launch-VsDevShell also adds compiler paths and Visual Studio variables.
    foreach ($key in [Environment]::GetEnvironmentVariables().Keys) {
        if (!$oldEnv.Contains($key)) { [Environment]::SetEnvironmentVariable($key, $null) }
    }
    foreach ($key in $oldEnv.Keys) {
        if ([Environment]::GetEnvironmentVariable($key) -cne $oldEnv[$key]) {
            [Environment]::SetEnvironmentVariable($key, $oldEnv[$key])
        }
    }
}
