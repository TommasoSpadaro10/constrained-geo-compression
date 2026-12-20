# Report Tecnico — Ottimizzazione del Decoding Neurale `CNNW v6` su `HYPR-DCT3D`
*(Studio comparativo di 6 configurazioni architetturali e di training ispirate alla pipeline `wine_quality_classification`)*

> **Branch origine**: `perf/fast-decode-v6` *(integrato in `main`)*
> **Dataset di valutazione held-out**: `datasets/decode_eval/decode_eval_v1.bin` (`768` blocchi `16×16×16` stratificati: `256` ciascuno per `TCf48`, `QVAPORf48`, `CLOUDf48`, `SHA-256 = a4f26470c34a6bc1...`)
> **Campi di training (zero data leakage)**: esclusivamente `Uf48`, `Vf48`, `QCLOUDf48` (SDRBench *Hurricane-ISABEL*)
> **Target hardware**: `hyperuranion-dev` (`Intel Core i5-10210U`, 4 core fisici / 8 thread, AVX2 + FMA, L1d = `32 KB`/core, `MemoryArena used == 0 B`)

---

## 1. Contesto, Obiettivo e Protocollo Sperimentale

Nella versione iniziale su `main`, il decoder vincolato `HYPR-DCT3D + CNNW v6` (`3` step ADMM, `H = 16` canali, `109.280 B` di pesi) superava il compressore ufficiale DOE **`LLNL ZFP v1.0.1`** su 9 punti operativi su 9, ma impiegava **`~1.480 µs`** per decodificare un singolo blocco `16³` (`4.096` voxel), contro gli `11–25 µs` di `ZFP`.

Dopo aver eliminato gli stalli hardware di *store-to-load forwarding* in `conv3d_forward_impl_avx2`, vettorizzato lo Stage-3 della `3D-DCT-II` senza `vhaddps` e fuso la proiezione nel Null-Space (`dct3d_16_nullspace_compose_avx2`), questo studio esplora **6 configurazioni della rete neurale `CNNW v6`** (`IC = 4` canali fisici `[v, u, x_range, |∇x_range|]`) con un doppio obiettivo:
1. **Massimizzare la velocità di decoding C11/C++20 AVX2** portando l'intero modello dentro la cache L1d (`32 KB`), nella fascia **`80–170 µs` single-block** (`35–42 µs` in batch a 4 core su Base Station).
2. **Verificare quali tecniche avanzate del progetto `wine_quality_classification`** (*Kennard-Stone Space Enveloping*, *Cost-Sensitive Risk*, *Mahalanobis Latent Orthogonality*, *Negative Correlation Learning* e *K-FAC Fisher-Mahalanobis Natural Gradient*) trasferiscono benefici reali da un problema di **classificazione tabulare sovraparametrizzata** a un problema di **ricostruzione PDE 3D continua vincolata al Null-Space**.

Ogni configurazione è addestrata tramite `python/train_sdrbench_dct_v6.py`, validata per parità numerica PyTorch ↔ C-AVX2 (`< 2.1e-7`) e misurata sul binario C++ `bench_decode_variant` su **9 condizioni held-out** (`3` campi × `3` tagli radio a MTU esatta: `256 B = 0.50 bpv`, `512 B = 1.00 bpv`, `1024 B = 2.00 bpv`).

---

## 2. Le 6 Configurazioni Esplorate e Scelte Progettuali

### Configurazione 1 — `h4_s1_ref` *(Baseline L1-Resident Ultra-Fast)*
- **Architettura**: `1` step diretto Range–Nullspace ($\hat{x} = x_{\text{range}} + (I - \mathcal{A}^\dagger\mathcal{A}) f_\theta$), `H = 4` canali nascosti (`4 → 4 → 4 → 1`, kernel `3×3×3`), **`981` parametri (`3.944 B`)**.
- **Training**: split casuale stratificato *density-preserving* con simmetria di polarità (`[x, flip(x), -x]`), `AdamW` (`lr = 4e-3`, `40` epoche), loss $\text{MSE} + 0.08\,\|\nabla \hat{x} - \nabla x\|_1$.
- **Razionale**: corrisponde alla *Fase 0 Baseline* del progetto vini, dimensionata esattamente su **1 blocco SIMD AVX2 da 4 canali di output** (`oc_blocks = H / 4 = 1`) per azzerare i cicli di resto scalare/singolo-canale e risiedere interamente in cache L1d insieme al volume `16³` (`16 KB`).

### Configurazione 2 — `h8_s1_ref` *(Riferimento Wide L1-Resident)*
- **Architettura**: `1` step diretto, `H = 8` canali (`4 → 8 → 8 → 1`, `oc_blocks = 2`), **`2.825` parametri (`11.320 B`)**.
- **Training**: identico a `h4_s1_ref` (`lr = 3.5e-3`, `40` epoche).
- **Razionale**: isola l'effetto puro del **raddoppio della larghezza (`Width Scaling`)** sulla capacità espressiva nel Null-Space e sul costo computazionale (`2.808` vs `972` MAC/voxel).

### Configurazione 3 — `h2_s1_ks_micro` *(Micro-Prior Estremo + Kennard-Stone Space Enveloping)*
- **Architettura**: `1` step diretto, `H = 2` canali (`4 → 2 → 2 → 1`), **`383` parametri (`1.552 B`)**.
- **Training**: campionamento deterministico **Kennard-Stone Space Enveloping** (da *Alternativa 2* del progetto vini) su descrittori fisico-spettrali 8-D standardizzati (`[log_std, skewness, log_kurtosis, mean_grad, max_grad, E_lo, E_mid, E_hi]`), `lr = 5e-3`, `50` epoche, decorrelazione canali $\lambda_{\text{ortho}} = 0.10$.
- **Razionale**: verifica se dimezzare ulteriormente i canali sotto `H = 4` riduca la latenza sotto gli `80 µs`, usando l'involucro convesso di Kennard-Stone per massimizzare la copertura geometrica con soli `383` pesi.

### Configurazione 4 — `h4_s1_ks_cost_ortho` *(Asymmetric Front Cost-Sensitive + Channel Orthogonality)*
- **Architettura**: identica a `h4_s1_ref` (`1` step, `H = 4`, **`3.944 B`** → zero overhead di memoria o latenza a inferenza).
- **Training**: **Kennard-Stone** + **Loss Cost-Sensitive Asimmetrica sui Fronti Fisici** $w(\mathbf{r}) = 1 + 0.45 \cdot \min(6,\, |\nabla x_{\text{gt}}(\mathbf{r})| / \overline{|\nabla x_{\text{gt}}|})$ + **Loss Spettrale esplicita sui modi DCT non misurati** (`0.15`) + **Decorrelazione Ortogonale dei 4 filtri 3D** ($\lambda_{\text{ortho}} = 0.20$, early stopping calibrato `patience = 5`).
- **Razionale**: traduce la `CostSensitiveLoss` asimmetrica (*Fase 3* vini: `G2B = 19.5, B2G = 12.0`) e l'ortogonalità latente (*Alternativa 3* vini) nel dominio continuo 3D, penalizzando maggiormente gli errori di Gibbs sui fronti termici/nuvolosi netti e forzando i 4 canali `Conv3D` a non apprendere filtri ridondanti.

### Configurazione 5 — `h4_s1_unified_ncl_fisher` *(Unified NCL + Mahalanobis Ortho + K-FAC Fisher Natural Gradient)*
- **Architettura a inferenza**: singola rete `1` step, `H = 4` (**`3.944 B`**, latenza identica a `h4_s1_ref`).
- **Training**: traduce il *Modello Unificato + Natural Gradient* del progetto vini sullo split *density-preserving*:
  1. **Joint Dual-Network Negative Correlation Learning ($\lambda_{\text{NCL}} = 0.50$)**: due reti gemelle `M1, M2` addestrate simultaneamente penalizzando la covarianza degli errori residui $\text{Cov}(e_1, e_2)$.
  2. **Online Consensus Self-Distillation (`0.35`)**: a differenza dei vini (dove l'ensemble di 2 MLP a inferenza costa pochi microsecondi, mentre in `Conv3D` raddoppierebbe la latenza da `84` a `168 µs`), `M1` distilla online il consenso $0.5(\hat{x}_1 + \hat{x}_2)$ così da esportare **un solo file `.bin` da `3.944 B`**.
  3. **Ortogonalità Latente di Mahalanobis ($\lambda_{\text{ortho}} = 0.05$)** sui vettori latenti pooled `2×2×2 × H` (`D = 32`) tramite tensore di precisione empirico regolarizzato $(\Sigma_h + \varepsilon I)^{-1}$.
  4. **Precondizionatore Riemanniano K-FAC Fisher-Mahalanobis (`Conv3dFisherMahalanobisPreconditioner`)** con *Convex Blending* `50%` Euclideo / `50%` Naturale (`blend = 0.50`, `damping = 0.10`, `EMA = 0.95`, inversione ogni `15` step su patch `3×3×3` campionate a stride 4).

### Configurazione 6 — `h4_s2_ks_admm_cascade` *(2-Step Primal-Dual ADMM Orthogonal Cascade)*
- **Architettura**: `2` step ADMM unrolled con variabili duali `[v, u, x_range, |∇x_range|]`, `H = 4` canali per step, **`1.962` parametri (`7.868 B`)**.
- **Training**: Kennard-Stone bilanciato in polarità + **Mutua Ortogonalità di Mahalanobis inter-step** ($H^{(1)} \perp_M H^{(2)}$, $\lambda_{\text{ortho}} = 0.15$), ispirata alla *3-Network Latent Cascade* (*Alternativa 3* vini).
- **Razionale**: confronta a parità di fascia di latenza (`~164 µs` vs `~168 µs` di `h8_s1_ref`) se sia più efficace scalare in **profondità iterativa ADMM (`2 × H=4`)** o in **larghezza singola (`1 × H=8`)**.

---

## 3. Report Completo dei Risultati Sperimentali

### 3.1 Tabella Sintetica Globale (`768` blocchi held-out × `3` profili = `2.304` decodifiche per modello)

*(Riferimenti non neurali sullo stesso dataset: **Lineare puro $\mathcal{A}^\dagger y$** = `55.02 dB` medi; **`LLNL ZFP v1.0.1` fixed-rate** = `51.12 dB` medi. Tutti i modelli neurali mantengono errore di conservazione della massa `MassErr` tra `1.9e-10` e `8.0e-9`, 4–5 ordini di grandezza inferiore a `ZFP`.)*

| Run | Configurazione | Step × H | Pesi (B) | Train (s) | TC `256B` (dB) | QV `256B` (dB) | CL `256B` (dB) | **Avg PSNR (9 celle)** | **Δ vs Lineare** | **Δ vs `LLNL ZFP`** | **Dec Mean (µs)** | Dec p95 (µs) |
| :-: | :--- | :-: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| **1** | **`h4_s1_ref`** | `1 × 4` | `3.944` | `70` | `64.47` | `52.95` | `38.98` | **`56.19 dB`** | **`+1.17 dB`** | **`+5.07 dB`** | **`84.5 µs`** | `112.7` |
| **2** | **`h8_s1_ref`** | `1 × 8` | `11.320` | `105` | **`64.74`** | **`52.98`** | **`39.25`** | **`56.40 dB`** | **`+1.38 dB`** | **`+5.28 dB`** | `168.4 µs` | `215.3` |
| **3** | `h2_s1_ks_micro` | `1 × 2` | `1.552` | `72` | `64.23` | `52.73` | `38.90` | `55.80 dB` | `+0.78 dB` | `+4.68 dB` | `121.7 µs` | `125.0` |
| **4** | `h4_s1_ks_cost_ortho` | `1 × 4` | `3.944` | `115` | `64.24` | `52.64` | `38.84` | `55.71 dB` | `+0.69 dB` | `+4.60 dB` | **`83.6 µs`** | **`94.8`** |
| **5** | `h4_s1_unified_ncl_fisher` | `1 × 4` | `3.944` | `212` | `64.26` | `52.78` | `38.98` | `55.91 dB` | `+0.88 dB` | `+4.79 dB` | `84.5 µs` | `121.0` |
| **6** | `h4_s2_ks_admm_cascade` | `2 × 4` | `7.868` | `206` | `64.05` | `52.57` | `38.72` | `55.58 dB` | `+0.56 dB` | `+4.46 dB` | `163.9 µs` | `179.3` |

### 3.2 Dettaglio Completo sulle 9 Celle Held-Out (PSNR in dB)

| Campo / Budget | `LLNL ZFP` | Lineare $\mathcal{A}^\dagger y$ | `1. h4_s1_ref` | `2. h8_s1_ref` | `3. h2_ks_micro` | `4. h4_ks_cost` | `5. h4_ncl_fisher` | `6. h4_s2_cascade` |
| :--- | --: | --: | --: | --: | --: | --: | --: | --: |
| **`TCf48` `256B`** (`64×`) | `47.47` | `61.99` | `64.47` | **`64.74`** | `64.23` | `64.24` | `64.26` | `64.05` |
| **`TCf48` `512B`** (`32×`) | `63.11` | `65.96` | `67.81` | **`68.13`** | `67.65` | `67.65` | `67.47` | `67.69` |
| **`TCf48` `1024B`** (`16×`) | `72.36` | `71.32` | **`72.60`** | **`72.81`** | `71.75` | `72.12` | `72.26` | `72.22` |
| **`QVAPORf48` `256B`** (`64×`) | `44.63` | `52.41` | `52.95` | **`52.98`** | `52.73` | `52.64` | `52.78` | `52.57` |
| **`QVAPORf48` `512B`** (`32×`) | `52.34` | `56.67` | **`57.38`** | `57.34` | `57.02` | `56.84` | `56.89` | `56.73` |
| **`QVAPORf48` `1024B`** (`16×`) | `59.99` | `61.72` | **`62.64`** | `62.54` | `62.33` | `61.91` | `62.03` | `61.78` |
| **`CLOUDf48` `256B`** (`64×`) | `35.12` | `38.69` | `38.98` | **`39.25`** | `38.90` | `38.84` | `38.98` | `38.72` |
| **`CLOUDf48` `512B`** (`32×`) | `39.40` | `41.55` | `42.35` | **`42.85`** | `41.96` | `41.87` | `42.24` | `41.57` |
| **`CLOUDf48` `1024B`** (`16×`) | `45.64` | `44.89` | **`46.53`** | **`46.97`** | `45.60` | `45.31` | **`46.26`** | `44.90` |
| **Vittorie su `LLNL ZFP`** | — | `7 / 9` | **`9 / 9`** | **`9 / 9`** | `7 / 9` | `7 / 9` | `8 / 9` | `7 / 9` |

---

## 4. Analisi Tecnica Approfondita

Dall'incrocio delle 6 configurazioni emergono **cinque risultati tecnici fondamentali** per l'architettura del decoder:

### 4.1 Scoperta dello "Scalino Hardware SIMD 4-OC" (`H = 2` è più lento di `H = 4`!)
Paradossalmente, **`h2_s1_ks_micro` (`1.552 B`, `383` pesi) impiega `121.7 µs`, risultando `1.45×` più lento di `h4_s1_ref` (`3.944 B`, `981` pesi, `84.5 µs`) nonostante faccia meno della metà dei FLOP**.
- **Causa architetturale**: nel kernel C11 `conv3d_forward_impl_avx2` (`src/neural_inference_kernels.c`), il fast-path principale fa *register-tiling* su **blocchi di 4 canali di output contemporanei** (`oc_blocks = out_channels / 4`), caricando ogni riga `16`-float una sola volta in registri YMM e alimentando 8 accumulatori FMA (`4 OC × 2 YMM`), oltre a superare la soglia `min_work = 1.048.576` che attiva i 4 core fisici su Layer 1 e Layer 2 (`1.77M` MAC-work ciascuno).
- Quando `H = 2`, `oc_blocks = 0`: l'esecuzione cade nel loop di resto *single-channel* e sotto la soglia OpenMP (`884k < 1.048.576`), perdendo sia il riuso in registri dei dati di input sia il parallelismo sui 4 core fisici.
- **Regola progettuale**: per il motore C-AVX2, **`H = 4` è il minimo quantistico hardware ottimale** (`83.6–84.5 µs` single-block, `~35–41 µs` in batch multi-blocco a 4 thread).

### 4.2 Perché Kennard-Stone eccelle sui Vini (`+10%` acc.) ma penalizza i Campi PDE 3D (`-0.42 dB`)
Tutte le configurazioni con campionamento **Kennard-Stone** (`Runs 3, 4, 6`, più il test intermedio su `Run 5`) si attestano tra `55.58` e `55.80 dB`, perdendo sistematicamente **`~0.40 dB`** rispetto allo split stratificato *density-preserving* (`56.19 dB`), con il calo concentrato ad alto bitrate (`1024 B`, dove su `CLOUDf48` si passa da `46.53 dB` a `45.31 dB`).
- **Spiegazione matematica (*Density-Shift in Regressione $\ell_2$*)**:
  - Nel problema dei vini (`1.599` campioni tabulari in $\mathbb{R}^{12}$), la metrica è l'accuratezza su una **frontiera di decisione binaria**, e selezionare il `60%` dei punti ai vertici dell'involucro convesso garantisce che il test cada per interpolazione senza estrapolazione.
  - Nei volumi atmosferici 3D continui (`4.096` voxel per blocco), la metrica `PSNR` dipende dall'**errore quadratico medio atteso sulla distribuzione reale** $\mathbb{E}_{x \sim p_{\text{data}}}[\|\hat{x}_\theta - x\|_2^2]$. Poiché Kennard-Stone seleziona iterativamente i blocchi a massima distanza euclidea, **sovracampiona di ~5× le singolarità estreme/turbolente di coda** e svuota il nucleo laminare/baroclino ad alta densità (confermato dai log di training: il validation set residuo interno di KS ha un PSNR lineare base di `38.94 dB` contro `36.35 dB` della popolazione reale, `+2.59 dB` più liscio). Con soli `981` parametri (`H = 4`), spostare la misura di training $p_{\text{KS}} \neq p_{\text{data}}$ sposta i 4 filtri condivisi verso outlier rari, degradando l'MSE medio sui `768` blocchi held-out.
  - **Conferma per ablazione diretta**: riportando `h4_s1_unified_ncl_fisher` (`Run 5`) dallo split `kennard_stone` (`55.77 dB`) allo split `random` *density-preserving* (`55.91 dB`), il PSNR su `CLOUDf48 1024B` balza immediatamente da `45.26 dB` a **`46.26 dB` (`+1.00 dB`)**, riconquistando la vittoria su `LLNL ZFP` (`45.64 dB`).

### 4.3 Regime *Over-Parameterized* (Vini) vs Regime *Under-Parameterized* (`CNNW v6` L1-Resident)
Perché nel progetto vini l'aggiunta di `NCL` + `Mahalanobis Ortho` + `K-FAC Fisher Natural Gradient` portava un guadagno netto enorme, mentre su `1-step, H = 4` (`Run 5: 55.91 dB`) resta `0.28 dB` sotto l'`AdamW` puro (`Run 1: 56.19 dB`)?
- **Rapporto osservazioni / parametri**:
  - **Wine Classifier**: `~2.080` parametri su `920` etichette scalari → rapporto osservazioni/parametri **`0.44 : 1`** (*regime dominato dalla varianza / overfitting severo*, gap Val–Test iniziale `6.5%`). Qui `NCL`, ortogonalità latente e damping di Fisher (`γ = 0.1`) abbattono la varianza.
  - **`CNNW v6` (`1-step, H = 4`)**: **`981` parametri** addestrati su `1.376` blocchi × `4.096` voxel × `3` profili spettrali → **`> 5.700` vincoli scalari per parametro** (*regime fortemente sotto-parametrizzato / dominato dal bias di approssimazione*).
- In un modello da `981` pesi già immune da overfitting:
  1. Imporre vincoli di decorrelazione tra canali (`ortho_lambda`) e di anti-correlazione duale (`ncl_lambda`) quando a inferenza si esegue **una sola rete** (per non raddoppiare i `84 µs` di decode) restringe il sottospazio dei 4 filtri `3×3×3` e introduce un piccolo bias (`-0.28 dB`).
  2. Analogamente, la pesatura spaziale asimmetrica sui fronti (`Run 4`, `front_cost_alpha = 0.45`) ottimizza una norma $\ell_{2,w}$ pesata sui bordi anziché la norma $\ell_2$ uniforme con cui è definito il `PSNR`, riducendo la coda di latenza (`p95 = 94.8 µs`) ma cedendo `0.08–0.20 dB` sul PSNR globale.

### 4.4 *Width (`1 × H=8`) vs Depth (`2 × H=4`)* a Parità di Latenza (`~165 µs`)
Il confronto diretto tra **`Run 2` (`h8_s1_ref`: `1` step, `H = 8`, `168.4 µs`, `56.40 dB`)** e **`Run 6` (`h4_s2_ks_admm_cascade`: `2` step ADMM, `H = 4`, `163.9 µs`, `55.58 dB`)** è netto:
- A parità quasi identica di tempo di decode (`~164–168 µs`), **un singolo step più largo (`H = 8`) batte nettamente due step più stretti (`2 × H=4`) di `+0.82 dB`** (e costa la metà di chiamate `3D-DCT-II` di proiezione nel Null-Space: `3` trasformate contro `5`).
- Il motivo è che i 4 canali fisici `[v, u, x_range, |∇x_range|]` forniscono già al primo step l'informazione geometrica completa sui bordi: ciò che serve per cancellare gli anelli di Gibbs ad alta frequenza (`1024 B`, dove la rete ribalta il deficit di `-0.75 / -1.04 dB` del lineare contro `ZFP`) è **ricchezza direzionale di filtri 3D paralleli (`H = 8` o `H = 16`)**, non iterazioni successive attraverso un collo di bottiglia a 4 canali.

### 4.5 Dove agisce davvero la Rete Neurale rispetto alla `3D-DCT-II` Lineare
Dalla Tabella 3.2 si vede con precisione chirurgica il ruolo della rete:
- A **`256 B` (`64×`) e `512 B` (`32×`)**, la sola `3D-DCT-II` a 3 bande (`INT16/INT8/INT4`) con conservazione esatta `DC = 0` supera già `LLNL ZFP` di `+2.1` fino a `+14.5 dB`; la rete aggiunge ulteriori **`+0.3 – +2.5 dB`** (soprattutto su `TCf48 256B`: `61.99 → 64.74 dB`, **`+2.75 dB`**).
- A **`1024 B` (`16×`)**, invece, la ricostruzione lineare $\mathcal{A}^\dagger y$ **perde contro `LLNL ZFP`** sia su `TCf48` (`71.32` vs `72.36 dB`) sia su `CLOUDf48` (`44.89` vs `45.64 dB`). **È qui che la rete vincolata al Null-Space è decisiva**: sia `h4_s1_ref` (`84.5 µs`) sia `h8_s1_ref` (`168.4 µs`) colmano oltre `+1.3 / +2.1 dB` nel Null-Space e portano il codec a **vincere `9 / 9` punti operativi contro `LLNL ZFP`**.

---

## 5. Frontiera di Pareto Finale e Raccomandazione Operativa

| Profilo Operativo | Modello Consigliato | Pesi | Decode Single-Block | Decode Batch 4-Core | Avg PSNR (768 blk) | Vittorie vs `ZFP` | Caso d'Uso Ideale |
| :--- | :--- | --: | --: | --: | --: | :-: | :--- |
| **Ultra-Low-Latency** | **`h4_s1_ref`** (`1×H4`) | `3.9 KB` (L1) | **`84.5 µs`** | **`~36–41 µs`** | **`56.19 dB`** | **`9 / 9`** | Streaming real-time ad alta frequenza / Base Station embedded |
| **Balanced Sweet-Spot** | **`h8_s1_ref`** (`1×H8`) | `11.3 KB` (L1) | **`168.4 µs`** | **`~65–75 µs`** | **`56.40 dB`** | **`9 / 9`** | Telemetria scientifica UAV con margine extra ad alto bitrate (`1024 B`) |
| **Max-Quality Offline** | **`unrolled_3d_sdrbench_dct_v6`** (`3×H16`) | `107 KB` (L2) | `~835 µs` | `~310 µs` | Massima qualità (+0.4/+0.9 dB extra) | **`9 / 9`** | Ricostruzione post-volo / assimilazione offline ad alta precisione |

### Come lanciare nuovi tentativi con la pipeline
1. Modificare o aggiungere una voce in `python/decode_experiments.json` (o modificare i blocchi in `python/constrained_unrolled_net.py`).
2. Eseguire da Windows:
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\remote.ps1 decode-exp -Message "nome_config"
   ```
3. Consultare `experiments/decode_run_*/experiment_results.md` e i CSV per-campo/per-profilo `*_eval.csv` scaricati automaticamente in locale.
