# AGENTS.md â€” Constrained Geometric Compression & Neural Reconstruction Engine

Questo file guida automaticamente **ORCA** (parallel Git worktrees) e **OpenCode** su regole operative, architettura e delegazione multi-agente per questo repository.

## 1. Regole Critiche di Ambiente (Windows Locale -> Build Remota Linux)
- **NON compilare mai in locale su Windows e NON creare una cartella `build/` locale:** il motore usa syscall POSIX (`mmap`) e istruzioni x86_64 (`AVX2`, `FMA`, `BMI2`) calibrate sul server remoto `hyperuranion-dev`.
- **Usa SEMPRE `.\remote.ps1` per sincronizzare, compilare e testare sul server (`hyperuranion-dev:/data/projects/neural_network`):**
  - `powershell -NoProfile -ExecutionPolicy Bypass -File .\remote.ps1 build` â€” sync sorgenti + `cmake --build build -j2`
  - `powershell -NoProfile -ExecutionPolicy Bypass -File .\remote.ps1 test` â€” sync + build + tutte le 4 suite `ctest`
  - `powershell -NoProfile -ExecutionPolicy Bypass -File .\remote.ps1 bench` â€” esegue `bench_tomography`, `bench_drone_swarm`, `bench_roofline`
  - `powershell -NoProfile -ExecutionPolicy Bypass -File .\remote.ps1 train` â€” training PyTorch C-AVX2 remoto + download `models/*.bin`
- **Limite RAM Server:** mantieni sempre `-j2` su CMake e non fermare/riavviare mai servizi `llama-server`, `s6` o `/data/gateway/`.
- **Git Remotes:** `server` punta a `ssh://hyperuranion-dev/data/projects/neural_network`, `origin` punta a `https://github.com/TommasoSpadaro10/constrained-geo-compression.git`. Mantieni fine-riga **LF**.

## 2. Invarianti Architetturali & Matematici Obbligatori
1. **Zero-Allocation nel Hot Path:** nessuna `malloc` / `new` / `std::vector` ridimensionato nei loop di codifica, decodifica o solver; usa sempre `nn::MemoryArena` + `nn::ArenaScope` e verifica `arena.used() == 0`.
2. **Garanzia Rangeâ€“Nullspace:** ogni ricostruzione $\hat{x} = \mathcal{A}^\dagger y + (I - \mathcal{A}^\dagger \mathcal{A}) f_\theta(y)$ deve soddisfare $\|\mathcal{A}\hat{x} - y\|_2 < 10^{-5}$ (o $\|\mathcal{A}\hat{x} - \tilde{y}\|_\infty \le \Delta/2$ in modalitÃ  `INT4`).
3. **Dual Implementation:** ogni kernel in `src/*_kernels.c` mantiene versione Scalar Reference e versione ottimizzata `AVX2/FMA/BMI2` con guardie su tail `< 8` (`i + 8 <= n`) e check di allineamento a 32 byte prima di `_mm256_stream_ps`.

## 3. Subagent Consigliati in OpenCode / ORCA
- `@orchestrator` *(Tab)* â€” coordinamento multi-step su feature complesse.
- `@hpc-architect` â€” `include/memory_arena.hpp`, `include/constrained_solver.hpp`, formati `HYPR` / `CNNW v1..v4`, dispatch C++20.
- `@simd-kernel-opt` â€” `src/space_filling_kernels.c`, `src/implicit_operators_kernels.c`, `src/router_kernels.c`, `src/neural_inference_kernels.c`.
- `@math-optimizer` â€” `include/implicit_operators.hpp`, solver CG `fp64`, Ram-Lak FBP, ADMM `[v, u]`, proiettori $\ell_\infty$ / 1-Bit / CBF.
- `@quant-ml-bridge` â€” `python/constrained_unrolled_net.py`, `python/train_unrolled.py`, export `.bin`.
- `@perf-roofline-auditor` & `@security-reviewer` â€” profilazione Roofline (`bench_roofline`) e audit di sicurezza prima di ogni commit (oppure comando rapido `/audit-hpc`).
