param(
    [string]$CudaArchs = "89;120",
    [string]$BuildDir = "build",
    [string]$TorchDir = "",
    [int]$Jobs = 16,
    [switch]$WithMmq = $true,
    [switch]$PtxasVerbose,
    [switch]$RunCpuTest,
    [switch]$Clean
)

$ErrorActionPreference = "Stop"
$TrainRoot = Split-Path -Parent $MyInvocation.MyCommand.Path

function Find-VsVars {
    $candidates = @(
        "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
    )
    foreach ($p in $candidates) {
        if (Test-Path $p) { return $p }
    }
    throw "vcvars64.bat not found."
}

function Find-Ninja {
    $cmd = Get-Command ninja -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $candidates = @(
        "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe",
        "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe",
        "C:\Program Files\Microsoft Visual Studio\2022\Professional\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe",
        "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
    )
    foreach ($p in $candidates) {
        if (Test-Path $p) { return $p }
    }
    return $null
}

function Import-MsvcEnv {
    if (Get-Command cl.exe -ErrorAction SilentlyContinue) { return }
    $vcvars = Find-VsVars
    $lines = & cmd.exe /d /c "call `"$vcvars`" >nul && set"
    if ($LASTEXITCODE -ne 0) { throw "vcvars64.bat failed with exit code $LASTEXITCODE" }
    foreach ($line in $lines) {
        $eq = $line.IndexOf('=')
        if ($eq -gt 0) {
            [System.Environment]::SetEnvironmentVariable($line.Substring(0, $eq), $line.Substring($eq + 1), "Process")
        }
    }
}

Push-Location $TrainRoot
try {
    if ($Clean -and (Test-Path $BuildDir)) {
        Remove-Item -Recurse -Force $BuildDir
    }

    if (-not $TorchDir) {
        $defaultTorch = Resolve-Path (& python -c "import torch, os; print(os.path.dirname(torch.__file__))") -ErrorAction SilentlyContinue
        if ($defaultTorch) { $TorchDir = $defaultTorch.Path }
    }

    Import-MsvcEnv
    $ninja = Find-Ninja
    if ($ninja) {
        $env:PATH = "$(Split-Path -Parent $ninja);$env:PATH"
    }
    $genArgs = if ($ninja) { @("-G", "Ninja") } else { @() }

    $binDir = (Join-Path $TrainRoot "$BuildDir\bin") -replace "\\", "/"
    $mmqFlag = if ($WithMmq) { "ON" } else { "OFF" }
    $ptxFlag = if ($PtxasVerbose) { "ON" } else { "OFF" }

    $cmakeArgs = @("-S", ".", "-B", $BuildDir) + $genArgs + @(
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_POLICY_DEFAULT_CMP0141=NEW",
        "-DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded",
        "-DCMAKE_CUDA_ARCHITECTURES=$CudaArchs",
        "-DSTRATA_TRAIN_WITH_MMQ=$mmqFlag",
        "-DSTRATA_TRAIN_PTXAS_VERBOSE=$ptxFlag",
        "-DCMAKE_RUNTIME_OUTPUT_DIRECTORY=$binDir",
        "-DCMAKE_LIBRARY_OUTPUT_DIRECTORY=$binDir"
    )
    if ($TorchDir) {
        $cmakeArgs += "-DSTRATA_TORCH_DIR=$($TorchDir -replace '\\', '/')"
    }

    & cmake @cmakeArgs
    if ($LASTEXITCODE -ne 0) { throw "cmake configure failed ($LASTEXITCODE)" }

    & cmake --build $BuildDir -j $Jobs
    if ($LASTEXITCODE -ne 0) { throw "cmake build failed ($LASTEXITCODE)" }

    if ($RunCpuTest) {
        & "$BuildDir\bin\test_dequant_cpu.exe"
        if ($LASTEXITCODE -ne 0) { throw "test_dequant_cpu failed ($LASTEXITCODE)" }
    }
}
finally {
    Pop-Location
}
