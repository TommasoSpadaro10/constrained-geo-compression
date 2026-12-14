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
#>
param(
    [Parameter(Position = 0)]
    [ValidateSet("sync", "build", "test", "bench", "demo", "train", "pull", "status", "publish")]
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
        $items = @("CMakeLists.txt", "README.md", "include", "src", "tests", "benchmarks", "python", "docs", "models") |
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
    "publish" {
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

            Write-Host "[git] Pushing main -> origin (GitHub) ..." -ForegroundColor Cyan
            git push origin main
            if ($LASTEXITCODE -ne 0) { throw "git push origin main failed" }

            Write-Host "[remote] Aligning $RemoteHost -> origin/main ..." -ForegroundColor Cyan
            Invoke-RemoteBash @"
cd $RemoteDir
git fetch -q origin
git reset -q --hard origin/main
git log -1 --oneline
git status -sb
"@
            Write-Host "[publish] Local, GitHub (origin/main), and $RemoteHost are aligned." -ForegroundColor Green
        } finally {
            Pop-Location
        }
    }
}
