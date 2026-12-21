<#
.SYNOPSIS
    Remote development workflow for constrained-geo-compression.
    Source files live locally for browsing/editing; all CMake builds, CTest suites,
    benchmarks, and PyTorch training execute strictly on hyperuranion-dev.

.EXAMPLE
    .\remote.ps1 build   # Sync local edits -> remote cmake build (-j2)
    .\remote.ps1 test    # Sync -> remote build -> remote ctest (all 4 suites)
    .\remote.ps1 bench   # Sync -> remote build -> run Tomography, Swarm & Roofline
    .\remote.ps1 demo    # Sync -> remote build -> run adaptive pipeline demo
    .\remote.ps1 train   # Sync -> remote PyTorch C-AVX2 training -> fetch models/*.bin
    .\remote.ps1 pull    # Pull latest committed changes from server/main
    .\remote.ps1 publish # Sync -> Build -> CTest -> Commit -> Push GitHub -> Align server
    .\remote.ps1 decode-data                     # Build held-out decode-eval dataset + reference dump on server, fetch locally
    .\remote.ps1 decode-exp -Message "label1,label2"  # Run decode experiments (all if empty), fetch experiments/decode_run_*
#>
param(
    [Parameter(Position = 0)]
    [ValidateSet("sync", "build", "test", "bench", "demo", "train", "pull", "status", "publish", "decode-data", "decode-exp", "mri-train", "mri-exp")]
    [string]$Action = "test",

    [string]$Message = "",
    [string]$RemoteHost = "hyperuranion-dev",
    [string]$RemoteDir  = "/data/projects/neural_network"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$TarExe = if (Test-Path "$env:SystemRoot\System32\tar.exe") { "$env:SystemRoot\System32\tar.exe" } else { "tar" }

function Invoke-SyncToServer {
    Write-Host "[remote] Syncing workspace sources -> ${RemoteHost}:${RemoteDir} ..." -ForegroundColor Cyan
    Push-Location $RepoRoot
    try {
        $items = @("CMakeLists.txt", "README.md", "include", "src", "tests", "benchmarks", "python", "scripts", "docs", "models") |
            Where-Object { Test-Path $_ }
        $tmpTar = Join-Path $env:TEMP ("cgc_sync_" + [guid]::NewGuid().ToString("N") + ".tgz")
        try {
            & $TarExe -czf $tmpTar $items
            cmd /c "ssh -o BatchMode=yes $RemoteHost ""tar -xzf - -C $RemoteDir"" < ""$tmpTar"""
            if ($LASTEXITCODE -ne 0) { throw "SSH tar sync failed with exit code $LASTEXITCODE" }
        } finally {
            if (Test-Path $tmpTar) { Remove-Item -Force $tmpTar }
        }
    } finally {
        Pop-Location
    }
}

function Invoke-RemoteBash([string]$Script) {
    $clean = $Script -replace "`r", ""
    $clean | ssh -o BatchMode=yes -o ConnectTimeout=8 $RemoteHost "tr -d '\r' | bash -se"
    if ($LASTEXITCODE -ne 0) { throw "Remote command failed with exit code $LASTEXITCODE" }
}

switch ($Action) {
    "sync" {
        Invoke-SyncToServer
        Write-Host "[remote] Sync complete." -ForegroundColor Green
    }
    "build" {
        Invoke-SyncToServer
        Write-Host "[remote] Building on $RemoteHost (-j2) ..." -ForegroundColor Cyan
        Invoke-RemoteBash @"
cd $RemoteDir
cmake -B build
cmake --build build -j2
"@
    }
    "test" {
        Invoke-SyncToServer
        Write-Host "[remote] Building & running CTest on $RemoteHost ..." -ForegroundColor Cyan
        Invoke-RemoteBash @"
cd $RemoteDir
cmake -B build
cmake --build build -j2
ctest --test-dir build --output-on-failure
"@
    }
    "bench" {
        Invoke-SyncToServer
        Write-Host "[remote] Running all Milestone 5 & Roofline benchmarks on $RemoteHost ..." -ForegroundColor Cyan
        Invoke-RemoteBash @"
cd $RemoteDir
cmake -B build
cmake --build build -j2
./build/bench_tomography
./build/bench_drone_swarm
./build/bench_roofline
./build/bench_wine_inference
if [ -x ./build/bench_octomap_swarm ]; then ./build/bench_octomap_swarm; fi
if [ -x ./build/bench_sdrbench ]; then ./build/bench_sdrbench; fi
if [ -x ./build/bench_medical_mri ]; then ./build/bench_medical_mri; fi
"@
    }
    "demo" {
        Invoke-SyncToServer
        Invoke-RemoteBash @"
cd $RemoteDir
cmake -B build
cmake --build build -j2 --target neural_network
./build/neural_network
"@
    }
    "train" {
        Invoke-SyncToServer
        Write-Host "[remote] Training specialized neural priors on $RemoteHost ..." -ForegroundColor Cyan
        Invoke-RemoteBash @"
cd $RemoteDir
cmake -B build
cmake --build build -j2 --target nn_kernels_shared
python3 python/train_unrolled.py
"@
        Write-Host "[remote] Fetching updated models/*.bin back to local workspace ..." -ForegroundColor Cyan
        Push-Location $RepoRoot
        try {
            $tmpModels = Join-Path $env:TEMP ("cgc_models_" + [guid]::NewGuid().ToString("N") + ".tgz")
            try {
                cmd /c "ssh -n -o BatchMode=yes $RemoteHost ""cd '$RemoteDir' && tar -czf - models"" > ""$tmpModels"""
                if ($LASTEXITCODE -ne 0) { throw "SSH models fetch failed with exit code $LASTEXITCODE" }
                & $TarExe -xzf $tmpModels
            } finally {
                if (Test-Path $tmpModels) { Remove-Item -Force $tmpModels }
            }
        } finally {
            Pop-Location
        }
    }
    "pull" {
        Push-Location $RepoRoot
        try {
            git pull server main
        } finally {
            Pop-Location
        }
    }
    "status" {
        Push-Location $RepoRoot
        try {
            git fetch -q origin
            $localHead  = (git rev-parse --short HEAD).Trim()
            $originHead = (git rev-parse --short origin/main).Trim()
            Write-Host "=== Local Workspace ($RepoRoot) [$localHead] ===" -ForegroundColor Yellow
            git status -sb
            Write-Host "=== GitHub (origin/main) [$originHead] ===" -ForegroundColor Yellow
            Write-Host "`n=== Remote Server (${RemoteHost}:${RemoteDir}) ===" -ForegroundColor Yellow
            Invoke-RemoteBash "cd $RemoteDir && git log -1 --oneline && git status -sb && ls -ld build 2>/dev/null || true"
        } finally {
            Pop-Location
        }
    }
    "decode-data" {
        Invoke-SyncToServer
        Write-Host "[remote] Building fixed decode-eval dataset + reference results dump ..." -ForegroundColor Cyan
        Invoke-RemoteBash @"
cd $RemoteDir
cmake -B build > /dev/null
cmake --build build -j2 --target bench_decode_variant
python3 python/make_decode_dataset.py
mkdir -p datasets/decode_eval/reference
./build/bench_decode_variant --weights models/unrolled_3d_sdrbench_dct_v6_fast_h4.bin --label v6_h4_ref --csv datasets/decode_eval/reference/baseline_results.csv --dump-dir datasets/decode_eval/reference
"@
        Write-Host "[remote] Fetching datasets/decode_eval ..." -ForegroundColor Cyan
        Push-Location $RepoRoot
        try {
            $tmp = Join-Path $env:TEMP ("cgc_decode_" + [guid]::NewGuid().ToString("N") + ".tgz")
            try {
                cmd /c "ssh -n -o BatchMode=yes $RemoteHost ""cd '$RemoteDir' && tar -czf - datasets/decode_eval"" > ""$tmp"""
                if ($LASTEXITCODE -ne 0) { throw "SSH dataset fetch failed with exit code $LASTEXITCODE" }
                & $TarExe -xzf $tmp
            } finally { if (Test-Path $tmp) { Remove-Item -Force $tmp } }
        } finally { Pop-Location }
    }
    "decode-exp" {
        Invoke-SyncToServer
        $only = if ([string]::IsNullOrWhiteSpace($Message)) { "" } else { "--only $Message" }
        Write-Host "[remote] Running decode experiments on $RemoteHost (-j2 build) ..." -ForegroundColor Cyan
        Invoke-RemoteBash @"
cd $RemoteDir
python3 -u python/run_decode_experiments.py $only
"@
        Write-Host "[remote] Fetching experiments/ ..." -ForegroundColor Cyan
        Push-Location $RepoRoot
        try {
            $tmp = Join-Path $env:TEMP ("cgc_exp_" + [guid]::NewGuid().ToString("N") + ".tgz")
            try {
                cmd /c "ssh -n -o BatchMode=yes $RemoteHost ""cd '$RemoteDir' && tar -czf - experiments"" > ""$tmp"""
                if ($LASTEXITCODE -ne 0) { throw "SSH experiments fetch failed with exit code $LASTEXITCODE" }
                & $TarExe -xzf $tmp
            } finally { if (Test-Path $tmp) { Remove-Item -Force $tmp } }
        } finally { Pop-Location }
    }
    "mri-train" {
        Invoke-SyncToServer
        Write-Host "[remote] Preparing Stanford Raw k-Space + IXI 3D Brain & training Medical CNNW v6/v7 priors ..." -ForegroundColor Cyan
        Invoke-RemoteBash @"
cd $RemoteDir
cmake -B build
cmake --build build -j2 --target nn_kernels_shared
python3 -u python/prepare_and_train_medical_mri.py
cmake -B build
cmake --build build -j2 --target bench_medical_mri
./build/bench_medical_mri
"@
        Write-Host "[remote] Fetching trained medical models + held-out fixture back to local workspace ..." -ForegroundColor Cyan
        Push-Location $RepoRoot
        try {
            $tmp = Join-Path $env:TEMP ("cgc_mri_" + [guid]::NewGuid().ToString("N") + ".tgz")
            try {
                cmd /c "ssh -n -o BatchMode=yes $RemoteHost ""cd '$RemoteDir' && tar -czf - models/unrolled_*mri*.bin benchmarks/08_medical_mri/medical_mri_heldout.bin"" > ""$tmp"""
                if ($LASTEXITCODE -ne 0) { throw "SSH medical artifacts fetch failed with exit code $LASTEXITCODE" }
                & $TarExe -xzf $tmp
            } finally { if (Test-Path $tmp) { Remove-Item -Force $tmp } }
        } finally { Pop-Location }
    }
    "mri-exp" {
        Invoke-SyncToServer
        $only = if ([string]::IsNullOrWhiteSpace($Message)) { "" } else { "--only $Message" }
        Write-Host "[remote] Running 6 Medical MRI Training Paradigm experiments on $RemoteHost (-j2 build) ..." -ForegroundColor Cyan
        Invoke-RemoteBash @"
cd $RemoteDir
python3 -u python/run_mri_experiments.py $only
"@
        Write-Host "[remote] Fetching experiments/mri_paradigms_* ..." -ForegroundColor Cyan
        Push-Location $RepoRoot
        try {
            $tmp = Join-Path $env:TEMP ("cgc_mri_exp_" + [guid]::NewGuid().ToString("N") + ".tgz")
            try {
                cmd /c "ssh -n -o BatchMode=yes $RemoteHost ""cd '$RemoteDir' && tar -czf - experiments/mri_paradigms_*"" > ""$tmp"""
                if ($LASTEXITCODE -ne 0) { throw "SSH mri experiments fetch failed with exit code $LASTEXITCODE" }
                & $TarExe -xzf $tmp
            } finally { if (Test-Path $tmp) { Remove-Item -Force $tmp } }
        } finally { Pop-Location }
    }    "publish" {
        Invoke-SyncToServer
        Write-Host "[remote] Running build & CTest gate before commit/push ..." -ForegroundColor Cyan
        Invoke-RemoteBash @"
cd $RemoteDir
cmake -B build
cmake --build build -j2
ctest --test-dir build --output-on-failure
"@
        Push-Location $RepoRoot
        try {
            $dirty = git status --porcelain
            if ($dirty) {
                $commitMsg = if ([string]::IsNullOrWhiteSpace($Message)) {
                    "chore: sync and verified update ($(Get-Date -Format 'yyyy-MM-dd HH:mm'))"
                } else {
                    $Message
                }
                git add -A
                git commit -m $commitMsg
                if ($LASTEXITCODE -ne 0) { throw "git commit failed" }
            } else {
                Write-Host "[local] Working tree clean; pushing existing commits." -ForegroundColor Gray
            }

            Write-Host "[git] Pushing main -> GitHub + hyperuranion-dev (auto sync & build) ..." -ForegroundColor Cyan
            git push origin main
            if ($LASTEXITCODE -ne 0) { throw "git push origin main failed" }

            Write-Host "[publish] Local, GitHub (origin/main), and $RemoteHost are aligned & built." -ForegroundColor Green
        } finally {
            Pop-Location
        }
    }
}
