# Runs gates 1-5 (see docs/REPORT-v1.md). Needs the GPU to itself, the Ling-3.0-tiny weights (LING_MODEL_DIR)
# and, for gates 3-4, the held-out eval items (LING_EVAL_ITEMS) and training cache (LING_CACHE_DIR).
param(
    [string]$GgufPath = "",          # optional native GGUF (e.g. a UDx-Q3 / UDx-Q6 Ling-3.0-tiny file)
    [switch]$SkipTrainParity,
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$ggufArgs = if ($GgufPath) { @("--gguf", $GgufPath) } else { @() }

Write-Host "=== Gate 1: Op Parity ==="
& $Python "$Root\tests\check_op_parity.py" @ggufArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== Gate 2: check_model.py (fused + deterministic) ==="
& $Python "$Root\tests\check_model.py" --moe-kernel fused --loss-kernel fused --deterministic
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== Gate 3: 600-item Eval Parity ==="
& $Python "$Root\tests\check_eval_parity.py" @ggufArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if (-not $SkipTrainParity) {
    Write-Host "=== Gate 4: 250k-token Training Parity (ref vs fused) + ledger ==="
    $GateDir = Join-Path $Root "runs-gate4"
    & $Python "$Root\train.py" --arm onepass --site-kind gate --budget 250000 --init-seed 1 --data-seed 1 --eval-at 0,250000 --moe-kernel ref --loss-kernel ref --out (Join-Path $GateDir "ref-250k")
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $Python "$Root\train.py" --arm onepass --site-kind gate --budget 250000 --init-seed 1 --data-seed 1 --eval-at 0,250000 --moe-kernel fused --loss-kernel fused --out (Join-Path $GateDir "fused-250k")
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $ledger = Join-Path $Root "sidecars\ledger\target\release\ledger.exe"
    if (Test-Path $ledger) { & $ledger compare ref-250k fused-250k --root $GateDir } else { Write-Host "ledger not built (cargo build --release in sidecars\ledger)" }
}

Write-Host "=== Gate 5: Speed & VRAM Table ==="
& $Python "$Root\tests\bench_kernels.py" @ggufArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "ALL GATES COMPLETE"
