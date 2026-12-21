# Report Tecnico — Validazione Clinica MRI: Accelerazione Raw $k$-Space & Compressione Volumetrica 3D
*(Branch `feat/medical-mri-benchmark` — Validazione duale su dataset ospedalieri `Stanford 3.0T FSE ISMRMRD` e `Imperial College IXI 1.5T/3.0T`)*

> **Target hardware**: `hyperuranion-dev` (`Intel Core i5-10210U`, 4 core fisici / 8 thread, AVX2 + FMA, L1d = `32 KB`/core, `MemoryArena used == 0 B`)
> **Parità numerica verificata**: `torch.fft.fft2(norm='ortho')` $\leftrightarrow$ `fft2d_complex_forward_avx2` = **`6.26e-07`**; parità reti `CNNW v6/v7` PyTorch $\leftrightarrow$ C11 AVX2 $\le$ **`1.07e-06`**.

---

## 1. Architettura Estesa per l'Imaging Biomedicale (`KSpace2DOperator` & `CNNW v7`)

Per evitare qualsiasi *inverse crime* (sintesi artificiale di Fourier da immagini già ricostruite in modulo), il motore C11/C++20 è stato esteso al dominio **complesso planare** $x = [\text{Re}(z), \text{Im}(z)] \in \mathbb{R}^{2HW}$:

1. **FFT Complessa 2D Ortonormale Dual-Implementation (`src/implicit_operators_kernels.c`)**:
   - `fft2d_complex_{forward,inverse}_{scalar,avx2}` con farfalle Radix-2 vettorizzate su 8 colonne parallele FMA e trasposizione matriciale `8×8` interamente in registri YMM (`0 malloc`, tabella twiddle su stack thread-safe per OpenMP).
   - Composizione fusa nel Null-Space `kspace2d_nullspace_compose_{scalar,avx2}`:
     $$\hat{z} = \mathcal{F}_{2D}^* P_\Omega^* y + \mathcal{F}_{2D}^* (I - P_\Omega^* P_\Omega) \mathcal{F}_{2D} f_\theta(z_{\text{range}})$$
     che garantisce l'invariabilità matematica di **ogni singola frequenza complessa $k$-space realmente acquisita dallo scanner** ($\|\mathcal{A}\hat{z} - y\|_2 / \|y\|_2 \sim 2 \cdot 10^{-7}$).
2. **Backbone `CNNW v7` Complesso Condizionato dalla Fisica (`include/constrained_solver.hpp`)**:
   - Blocchi `Conv2D 3×3` a 3 layer con `IC = 6` canali `[Re(v), Im(v), Re(u), Im(u), |z_range|, |∇_2d(|z_range|)|]` e `OC = 2` canali di residuo complesso `[ΔRe, ΔIm]`:
     - **`unrolled_2d_mri_kspace_v7_fast_h8.bin`**: `1` step × `H = 8` (**`4.700 B`**, interamente residente in L1d).
     - **`unrolled_2d_mri_kspace_v7_h16.bin`**: `3` step ADMM × `H = 16` (**`41.900 B`**).

---

## 2. Parte 1 — Accelerazione Scanner MRI (`4.0×` e `8.0×` su Raw Complex $k$-Space, *Stanford Hospital 3.0T FSE*)

- **Protocollo Zero-Leakage (Cross-Patient & Cross-Anatomy)**:
  - **Training**: esclusivamente `2` pazienti *Stanford 3.0T GE HDx Shoulder* (`mridata.org`: `1f8e6baf`, `41ea5f8e`, `66` slice complesse estratte via compressione SVD sulla bobina virtuale dominante, preservando fase B0 reale e rumore termico).
  - **Test Held-Out**: paziente completamente inedito *Stanford 3.0T GE 32-Body Hip* (`56215408`, `11` slice complesse `128×128`).

### 2.1 Risultati Sintetici su Paziente Held-Out (`128×128` Complex `(Re, Im)`)

| Protocollo Scanner | Metodo | Tempo / Slice | Mag PSNR | Complex PSNR | SSIM | Violazione $k$-Space |
| :--- | :--- | --: | --: | --: | --: | --: |
| **`4.0×` 1D-Cartesian** *(fastMRI `8%` ACS)* | Zero-Filled 2D IFFT ($\mathcal{A}^\dagger y$) | `79.2 µs` | `28.39 dB` | `26.38 dB` | `0.6923` | `2.25e-07` |
| | *Unconstrained 2D-CNN (No Nullspace)* | `304.7 µs` | *`21.17 dB`* | *`14.24 dB`* | *`0.4617`* | **`1.15e+00` (CORROTTO)** |
| | Iterative CS-MRI (`FISTA-TV`, 35 iter) | `10.777 µs` | `29.69 dB` | `27.44 dB` | `0.7104` | `2.26e-07` |
| | **`CGC Nullspace CNNW v7-Fast` (`1×H8`, 4C)** | **`424.2 µs`** | **`29.47 dB`** | **`27.39 dB`** | **`0.7151`** | **`2.21e-07`** |
| | **`CGC Nullspace CNNW v7-ADMM` (`3×H16`, 1T)** | `2.588 µs` | `29.46 dB` | **`27.58 dB`** | `0.7061` | **`2.14e-07`** |
| **`4.0×` 2D Var-Density** *(3D-FSE $k_y\text{-}k_z$)* | Zero-Filled 2D IFFT ($\mathcal{A}^\dagger y$) | `98.7 µs` | `31.86 dB` | `29.56 dB` | `0.7845` | `1.77e-07` |
| | *Unconstrained 2D-CNN (No Nullspace)* | `291.3 µs` | *`20.55 dB`* | *`13.42 dB`* | *`0.4735`* | **`1.30e+00` (CORROTTO)** |
| | Iterative CS-MRI (`FISTA-TV`, 35 iter) | `12.216 µs` | `32.89 dB` | `30.36 dB` | `0.8024` | `1.88e-07` |
| | **`CGC Nullspace CNNW v7-Fast` (`1×H8`, 4C)** | **`437.5 µs`** | **`32.58 dB`** | `30.13 dB` | **`0.7989`** | **`2.29e-07`** |
| | **`CGC Nullspace CNNW v7-ADMM` (`3×H16`, 1T)** | `2.557 µs` | **`32.88 dB`** | **`30.55 dB`** | `0.7972` | **`1.94e-07`** |
| **`8.0×` 2D Var-Density** *(87.5% tempo in meno)* | Zero-Filled 2D IFFT ($\mathcal{A}^\dagger y$) | `99.4 µs` | `29.60 dB` | `27.58 dB` | `0.6917` | `1.69e-07` |
| | Iterative CS-MRI (`FISTA-TV`, 35 iter) | `12.547 µs` | `30.84 dB` | `28.60 dB` | `0.7141` | `1.76e-07` |
| | **`CGC Nullspace CNNW v7-Fast` (`1×H8`, 4C)** | **`420.4 µs`** | **`30.61 dB`** | `28.48 dB` | **`0.7096`** | **`1.85e-07`** |
| | **`CGC Nullspace CNNW v7-ADMM` (`3×H16`, 1T)** | `2.545 µs` | **`30.76 dB`** | **`28.76 dB`** | `0.7034` | **`2.32e-07`** |

**Evidenze chiave Parte 1**:
1. **Prova diretta del rischio clinico delle reti non vincolate**: nel passaggio cross-anatomico *Spalla $\to$ Anca*, la `2D-CNN` senza proiezione nel Null-Space altera il $k$-space misurato del `115%–130%` facendo crollare il PSNR da `28.39` a `21.17 dB`. La stessa identica architettura vincolata al Null-Space mantiene errore **`~2e-07`** sul $k$-space acquisito e guadagna **`+1.0 / +1.2 dB`** oltre l'IFFT.
2. **Speedup `25×–30×` rispetto al Compressed Sensing iterativo (`FISTA-TV`)**: `CNNW v7-Fast` (`4.7 KB` in L1d) ricostruisce una slice `128×128` complessa in **`~420 µs`** su CPU (oltre `2.300 slice/s`) raggiungendo un `SSIM` superiore a `FISTA-TV` su `4×` 1D-Cartesian (`0.7151` vs `0.7104`), mentre `CNNW v7-ADMM` supera `FISTA-TV` sul Complex PSNR in tutti i regimi `4×` e `8× 2D` impiegando `5×` meno tempo (`2.55 ms` vs `12.5 ms`).

---

## 3. Parte 2 — Compressione Volumetrica 3D Brain MRI (`IXI`: Training `1.5T` Guy's `T1` $\to$ Test `3.0T` Hammersmith `T1 / T2 / MRA`)

I modelli L1-residenti `unrolled_3d_mri_dct_v6_fast_h4.bin` (`3.9 KB`) e `unrolled_3d_mri_dct_v6_h8.bin` (`11.3 KB`) sono addestrati **esclusivamente su volumi `T1` a `1.5 Tesla` del Guy's Hospital** e valutati su pazienti inediti a **`3.0 Tesla` dell'Hammersmith Hospital** su **3 modalità cliniche** (`T1`, contrasto fluido/edema inedito `T2`, angiografia vascolare cerebrale inedita `MRA`), contro il compressore ufficiale **`LLNL ZFP`**.

| Modalità `3.0T` Held-Out | Budget / Ratio | `LLNL ZFP` PSNR (`SSIM`) | `HYPR-Med v6-H8` PSNR (`SSIM`) | `HYPR-Med v6-H4` PSNR | **Δ vs `ZFP`** | Enc `HYPR` vs `ZFP` | Dec `H4*4C` | Conservazione `TissueDC` |
| :--- | :-: | --: | --: | --: | --: | :-: | --: | --: |
| **`IXI-T1`** *(Anatomia)* | `256 B` (`64×`) | `27.42 dB` (`0.8933`) | **`32.18 dB` (`0.9621`)** | `32.04 dB` | **`+4.76 dB`** | **`11.1`** vs `56.3 µs` | `50.6 µs` | **`4.1e-09`** vs `1.0e-03` |
| | `512 B` (`32×`) | `31.88 dB` (`0.9620`) | **`35.37 dB` (`0.9826`)** | `35.23 dB` | **`+3.49 dB`** | **`12.3`** vs `65.1 µs` | `50.7 µs` | **`4.2e-09`** vs `5.0e-04` |
| | `1024 B` (`16×`) | `37.32 dB` (`0.9892`) | **`39.75 dB` (`0.9939`)** | `39.66 dB` | **`+2.43 dB`** | **`14.9`** vs `76.6 µs` | `51.6 µs` | **`4.1e-09`** vs `1.7e-04` |
| **`IXI-T2`** *(Contrasto Inedito)* | `256 B` (`64×`) | `27.22 dB` (`0.8770`) | **`31.77 dB` (`0.9473`)** | `31.69 dB` | **`+4.55 dB`** | **`11.5`** vs `63.4 µs` | `42.2 µs` | **`2.4e-09`** vs `8.8e-04` |
| | `512 B` (`32×`) | `32.41 dB` (`0.9573`) | **`34.38 dB` (`0.9737`)** | `34.33 dB` | **`+1.97 dB`** | **`12.8`** vs `75.0 µs` | `39.3 µs` | **`2.5e-09`** vs `4.2e-04` |
| | `1024 B` (`16×`) | `38.20 dB` (`0.9882`) | **`38.42 dB` (`0.9899`)** | `38.32 dB` | **`+0.22 dB`** | **`15.3`** vs `89.2 µs` | `40.0 µs` | **`2.4e-09`** vs `2.0e-04` |
| **`IXI-MRA`** *(Vasi Inediti)* | `256 B` (`64×`) | `32.48 dB` (`0.8782`) | **`37.10 dB` (`0.9430`)** | `37.02 dB` | **`+4.62 dB`** | **`11.9`** vs `51.9 µs` | `42.2 µs` | **`1.9e-09`** vs `4.3e-04` |
| | `512 B` (`32×`) | `36.66 dB` (`0.9462`) | **`40.09 dB` (`0.9708`)** | `40.01 dB` | **`+3.43 dB`** | **`13.2`** vs `60.2 µs` | `41.4 µs` | **`1.9e-09`** vs `2.3e-04` |
| | `1024 B` (`16×`) | `42.87 dB` (`0.9854`) | **`44.42 dB` (`0.9885`)** | `44.33 dB` | **`+1.55 dB`** | **`15.8`** vs `71.3 µs` | `40.3 µs` | **`2.0e-09`** vs `7.4e-05` |

- **Vittoria `9 / 9` su `LLNL ZFP`**: sia `v6-H8` sia il micro-prior `v6-H4` (`3.9 KB`) battono `LLNL ZFP` su tutte e 9 le condizioni. A `256 B` (`64×`), `HYPR-Med` supera persino lo `ZFP` a `512 B` (`32×`, metà compressione!) sia su `IXI-T1` (`32.18` vs `31.88 dB`) sia sull'angiografia `IXI-MRA` (`37.10` vs `36.66 dB`), codificando **`5×` più velocemente** (`~11–15 µs/blocco`) e conservando la densità media tessutale a `~2e-09`.

---

## 4. Parte 3 — Tele-MRI da Ambulanza / Mobile Stroke Unit sotto Burst Packet Loss (`64×64×16` Brain Slab, `MTU = 256 B`)

- Su link cellulare/satellitare con **perdita a raffica del `10%` e `25%`** (modello Gilbert-Elliott):
  - Lo stream PACS tradizionale **`INT8 + Zstd-9`** (`54.8 KB`) perde il **`100%` dei blocchi (`0.0% RX`, `10.71 dB`)** già al `10%` di frame loss per corruzione della catena entropica.
  - **`Argonne SZ3` chunked** (`19.3 KB`) scende al `62.5%` di ricezione (`14.48 dB`) al `10%` di loss e al `31.2%` (`12.51 dB`) al `25%` di loss perché i chunk variable-rate sforano su più frame MTU.
  - **`HYPR-Med + v6-H4` (`256 B = 1-MTU`, soli `4.0 KB` totali = `64×`)** mantiene il **`93.8%` di sub-mappe diagnostiche integre al `10%` di loss (`19.79 dB`)** e ottiene il miglior PSNR assoluto in ogni regime di perdita (`+4.05 dB` su `ZFP 1-MTU` a `0%` loss, `+0.56 dB` al `10%`, `+0.50 dB` con `512B` al `25%`).
