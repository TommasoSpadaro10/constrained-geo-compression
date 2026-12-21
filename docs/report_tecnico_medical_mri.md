# Report Tecnico — Hardened Clinical MRI Stress Suite: Accelerazione Raw $k$-Space Multi-Risoluzione & Compressione 3D Multi-Ospedale / Cross-Vendor
*(Branch `feat/medical-mri-benchmark` — Coorte espansa: `5` pazienti raw complex $k$-space `Stanford 3.0T FSE ISMRMRD` + `85` volumi cerebrali 3D `Imperial College IXI` su `3` ospedali e `2` costruttori `Philips` / `General Electric`, con confronto ufficiale `DICOM JPEG-2000 OpenJPEG v2.5.2`, `LLNL ZFP`, `Argonne SZ3`, `Zstd`)*

> **Target hardware**: `hyperuranion-dev` (`Intel Core i5-10210U`, 4 core fisici / 8 thread, AVX2 + FMA, L1d = `32 KB`/core, `MemoryArena used == 0 B`)
> **Parità numerica verificata**: `torch.fft.fft2(norm='ortho')` $\leftrightarrow$ `fft2d_complex_forward_avx2` = **`6.26e-07`**; parità reti `CNNW v6/v7` PyTorch $\leftrightarrow$ C11 AVX2 $\le$ **`7.15e-07`**.

---

## 1. Protocollo di Stress Clinico Senza Compromessi (Zero Inverse Crime & Zero Patient/Vendor Overlap)

Per mettere realmente in difficoltà il motore matematico, il benchmark [`bench_medical_mri.cpp`](../benchmarks/08_medical_mri/bench_medical_mri.cpp) è stato portato a **5 suite cliniche avversarie**:

1. **Coorte Multi-Paziente & Fuori-Cache (`128×128` + `256×256` Raw Complex $k$-Space, `10.0×` Extreme Acceleration)**:
   - **Training (`3` pazienti Stanford `3.0T FSE`)**: `stanford_cohort_1_0e0b0437.h5`, `stanford_cohort_2_846c5c2d.h5`, `stanford_extra_1_1f8e6baf.h5` (solo matrici `128×128`, bobina virtuale dominante SVD + auto-centratura spin-echo $k=0$ e gestione anti-cancellazione RF phase-cycling).
   - **Held-Out Test (`2` pazienti completamente inediti)**: `stanford_extra_2_41ea5f8e.h5` (Spalla `3.0T`) e `stanford_p01_56215408.h5` (Anca `32-Body Coil` cross-anatomia), valutati su **`45` slice `128×128`** (fino a **`10.0×` = 90% di taglio tempo scansione**) e **`20` slice `256×256` (`65.536` pixel complessi = `512 KB`/slice fuori cache L2)** senza alcun ri-addestramento a `256×256`.
2. **Stress Test Avversario A — Sopravvivenza Micro-Lesione Focale `3 mm` / Micro-Aneurisma (`0%` Esposizione in Training)**:
   - Iniezione prima del campionamento $k$-space `8.0×` (e prima della compressione `64× = 256 B` su `MRA 3D`) di una micro-patologia focale `3×3` coerente in fase (`+0.45` contrasto), misurando **PSNR nella ROI patologica** e **% di recupero del picco di contrasto**.
3. **Stress Test Avversario B — MRI Portatile Low-Field in Terapia Intensiva (Rumore Termico + ADC `INT4/INT5` $\to$ `Snodo 4` $\ell_\infty$-Box)**:
   - Sottocampionamento `4.0×` + rumore termico complesso ($\sigma = 0.022$) + quantizzazione grossolana AC a `5 bit`/`INT4`, confrontando il vincolo rigido $\mathcal{A}\hat{x} = y_q$ (`tol = 0`, che inchioda i bin rumorosi dell'ADC) contro il proiettore euclideo **`Snodo 4`** $\|\mathcal{A}\hat{x} - y_q\|_\infty \le \text{hw}$.
4. **Coorte 3D Multi-Ospedale & Cross-Vendor (`85` Volumi `IXI`, `1.024` Sub-Mappe `16³` Held-Out) vs Standard Ospedaliero `DICOM JPEG-2000 (OpenJPEG v2.5.2)`**:
   - **Training esclusivamente su `1` ospedale / `1` scanner / `1` contrasto**: `34` volumi *Guy's Hospital* (`Philips Intera 1.5T`, solo `T1`).
   - **Held-Out Test su `2` altri ospedali, salto di campo magnetico, `2` contrasti mai visti e cambio costruttore scanner**:
     - *Hammersmith Hospital* (`Philips 3.0T`): `T1` (`14` volumi), `T2` fluido/edema (`7` volumi), `MRA` angiografia vascolare (`3` volumi);
     - *Institute of Psychiatry (`IXI-IOP`)* (**`General Electric 1.5T` Cross-Vendor!**): volumi `GE` mai visti in training (`256` blocchi per ciascuna delle 4 coorti = **`1.024` blocchi 3D**), confrontati contro **`DICOM JPEG-2000` (`OpenJPEG v2.5.2` CDF 9-7 DWT)**, **`LLNL ZFP`** e **`Argonne SZ3`**.
5. **Tele-MRI Mobile Stroke Unit su Grande Slab (`128×128×32 = 524.288` Voxel = `2.0 MB` raw)** su link radio `MTU = 256 B` con perdita a raffica Gilbert-Elliott (`0%`, `10%`, `25%`).

---

## 2. Suite 1 — Accelerazione Scanner Raw Complex $k$-Space (`128×128` Diagnostica & `256×256` High-Res Out-of-Cache)

### 2.1 Matrice `128×128` Complessa (`45` Slice Held-Out su Pazienti Inediti, `4×` $\to$ `10×` Extreme)

| Protocollo Scanner | Metodo | Tempo / Slice | Mag PSNR | Complex PSNR | SSIM | Violazione $k$-Space |
| :--- | :--- | --: | --: | --: | --: | --: |
| **`4.0×` 1D-Cartesian** *(fastMRI `8%` ACS)* | Zero-Filled 2D IFFT ($\mathcal{A}^\dagger y$) | `78.8 µs` | `27.14 dB` | `25.43 dB` | `0.6741` | `2.25e-07` |
| | *Unconstrained 2D-CNN (No Nullspace)* | `602.9 µs` | *`16.61 dB`* | *`15.75 dB`* | *`0.5053`* | **`9.97e-01` (CORROTTO)** |
| | Iterative CS (`FISTA TV+Haar`, 35 it) | `13.101.8 µs` | `29.25 dB` | `27.20 dB` | `0.7376` | `2.24e-07` |
| | **`CGC Nullspace CNNW v7-Fast` (`1×H8`, 4C)** | **`595.0 µs`** | `29.02 dB` | `27.08 dB` | **`0.7449`** | **`2.32e-07`** |
| | **`CGC Nullspace CNNW v7-ADMM` (`3×H16`, 4C)** | **`2.516.7 µs`** | **`30.29 dB`** | **`28.41 dB`** | **`0.7507`** | **`2.19e-07`** |
| **`4.0×` 2D Var-Density** *(3D-FSE $k_y\text{-}k_z$)* | Zero-Filled 2D IFFT ($\mathcal{A}^\dagger y$) | `80.6 µs` | `31.63 dB` | `29.31 dB` | `0.8070` | `2.02e-07` |
| | Iterative CS (`FISTA TV+Haar`, 35 it) | `12.790.3 µs` | `33.41 dB` | `30.86 dB` | `0.8385` | `2.06e-07` |
| | **`CGC Nullspace CNNW v7-Fast` (`1×H8`, 4C)** | **`356.1 µs`** | `32.84 dB` | `30.35 dB` | `0.8271` | **`2.32e-07`** |
| | **`CGC Nullspace CNNW v7-ADMM` (`3×H16`, 4C)** | **`2.495.0 µs`** | `33.29 dB` | **`30.91 dB`** | `0.8152` | **`2.41e-07`** |
| **`8.0×` 2D Var-Density** *(87.5% taglio tempo)* | Zero-Filled 2D IFFT ($\mathcal{A}^\dagger y$) | `79.0 µs` | `29.22 dB` | `27.28 dB` | `0.7361` | `1.92e-07` |
| | Iterative CS (`FISTA TV+Haar`, 35 it) | `12.842.1 µs` | `30.76 dB` | `28.66 dB` | `0.7676` | `2.00e-07` |
| | **`CGC Nullspace CNNW v7-Fast` (`1×H8`, 4C)** | **`357.2 µs`** | `30.50 dB` | `28.42 dB` | `0.7573` | **`2.12e-07`** |
| | **`CGC Nullspace CNNW v7-ADMM` (`3×H16`, 4C)** | **`2.498.3 µs`** | **`31.14 dB`** | **`29.18 dB`** | `0.7434` | **`2.12e-07`** |
| **`10.0×` Extreme 2D-VD** *(90.0% taglio tempo!)* | Zero-Filled 2D IFFT ($\mathcal{A}^\dagger y$) | `74.6 µs` | `28.59 dB` | `26.68 dB` | `0.7121` | `1.86e-07` |
| | Iterative CS (`FISTA TV+Haar`, 35 it) | `12.880.4 µs` | `30.16 dB` | `28.13 dB` | `0.7493` | `1.96e-07` |
| | **`CGC Nullspace CNNW v7-Fast` (`1×H8`, 4C)** | **`364.7 µs`** | `30.00 dB` | `27.98 dB` | `0.7442` | **`2.33e-07`** |
| | **`CGC Nullspace CNNW v7-ADMM` (`3×H16`, 4C)** | **`2.529.8 µs`** | **`30.61 dB`** | **`28.73 dB`** | `0.7259` | **`2.22e-07`** |

### 2.2 Generalizzazione Zero-Shot a Risoluzione Doppia `256×256` Fuori-Cache (`20` Slice Held-Out, Addestrato Solo a `128×128`)

| Protocollo `256×256` | Zero-Filled IFFT | `FISTA TV+Haar` (35 it) | `Unconstrained CNN` | **`CNNW v7-Fast` (`1×H8`, 4C)** | **`CNNW v7-ADMM` (`3×H16`, 4C)** | Speedup `Fast` vs `FISTA` |
| :--- | --: | --: | --: | --: | --: | --: |
| **`4.0×` 1D-Cartesian** | `28.97 dB` (`551 µs`) | `29.77 dB` (`62.5 ms`) | *`18.90 dB`* (*viol `1.01`*) | **`29.92 dB` (`2.38 ms`, SSIM `0.6389`)** | **`30.07 dB` (`12.46 ms`)** | **`26.2×` (+0.15 dB)** |
| **`4.0×` 2D Var-Density** | `31.21 dB` (`639 µs`) | `31.71 dB` (`64.3 ms`) | *`18.84 dB`* (*viol `1.05`*) | **`31.50 dB` (`1.72 ms`)** | `31.33 dB` (`11.05 ms`) | **`37.3×`** |
| **`8.0×` 2D Var-Density** | `29.76 dB` (`598 µs`) | `30.29 dB` (`63.5 ms`) | *`18.77 dB`* (*viol `1.04`*) | **`30.15 dB` (`1.71 ms`, Cplx `27.80`)** | `30.11 dB` (`Cplx 27.94 dB`) | **`37.1×`** |

- Su `4.0×` 1D-Cartesian (`fastMRI`), **`CNNW v7-ADMM` guadagna `+3.15 dB` sull'IFFT (`30.29` vs `27.14 dB`) e batte il solver iterativo `FISTA TV+Wavelet` di `+1.04 dB` girando `5.2×` più veloce**, mentre a `10.0×` estremo supera `FISTA TV+Wavelet` di **`+0.45 dB` (`30.61` vs `30.16 dB`)**.
- Anche scalando zero-shot su matrici **`256×256` fuori cache**, `CNNW v7-Fast` (`4.7 KB` in L1d) batte `FISTA TV+Wavelet` su `4×` 1D-Cartesian (`29.92` vs `29.77 dB`, `SSIM 0.6389` vs `0.6335`) in **`2.38 ms` contro `62.5 ms` (`26.2×` più rapido)**.

---

## 3. Suite 2 & Suite 3 — Stress Test Clinici Avversari (Micro-Lesioni Focali & Low-Field `INT4` `Snodo 4`)

### 3.1 Suite 2A & 2B — Sopravvivenza Patologia Focale `3 mm` Inedita (`0%` Esposizione in Training)

| Scenario Avversario | Metodo / Codec | Lesion-ROI PSNR | Recupero Contrasto Focale | Diagnosi Fisica |
| :--- | :--- | --: | --: | :--- |
| **2A. `8.0×` Raw $k$-Space Micro-Lesione (`24` slice)** | Zero-Filled 2D IFFT ($\mathcal{A}^\dagger y$) | `22.08 dB` | `31.5%` | Sfocamento severo da taglio alte frequenze |
| | *Unconstrained 2D-CNN (No Nullspace)* | *`12.08 dB`* | *`118.2%` (drift)* | **Deriva incontrollata dello sfondo anatomico** |
| | **`CGC Nullspace CNNW v7-ADMM`** | **`26.51 dB`** | **`60.0%`** | **`+4.43 dB` su IFFT, raddoppio contrasto lesione senza mai aver visto patologie** |
| **2B. `64×` (`256 B`) 3D MRA Micro-Aneurisma (`32` blocchi)** | `LLNL ZFP Fixed-Rate 256B` | `24.37 dB` | `106.1%` | Overshoot di blocco `4×4×4` ma rumore locale più alto |
| | `DICOM JPEG-2000 (OpenJPEG 256B)` | `25.66 dB` | `87.1%` | Localizzazione wavelet 2D favorevole ai picchi puntiformi |
| | **`HYPR-Med + CNNW v6-H8 256B`** | **`25.05 dB`** | `40.2%` | **`+0.68 dB` su ZFP, ma attenuazione picco puntiforme a `64×` (motivazione diretta per la loss clinica focale nel branch a 6 paradigmi)** |

### 3.2 Suite 3 — Scanner Portatile Low-Field ICU (`4.0×` + Rumore Termico + ADC `INT4/INT5` $\to$ `Snodo 4` $\ell_\infty$-Box)

- `Zero-Filled Dequantized IFFT`: **`26.39 dB`**
- `Exact Equality Pinning (tol = 0)`: **`26.37 dB`** *(il vincolo di uguaglianza rigida $\mathcal{A}\hat{x} = y_q$ inchioda l'errore di quantizzazione e il rumore termico dei bin ADC)*
- **`Snodo 4` $\ell_\infty$-Box Solver ($\|\mathcal{A}\hat{x} - y_q\|_\infty \le \text{hw}$)**: **`26.65 dB` (`+0.28 dB` rispetto al pinning esatto, `+0.27 dB` sull'IFFT)** con violazione matematica del tubo $\ell_\infty$ pari a **`9.18e-08`**.

---

## 4. Suite 4 — Compressione Volumetrica 3D Multi-Ospedale & Cross-Vendor (`1.024` Blocchi Held-Out vs `DICOM JPEG-2000`, `ZFP`, `SZ3`)

Addestramento **esclusivamente su `34` volumi `Philips 1.5T Guy's T1`**; test zero-shot su **`1.024` blocchi `16³`** (`256` per coorte) su `Philips 3.0T` (`T1`, `T2`, `MRA`) e **`General Electric 1.5T` (`IXI-IOP` Cross-Vendor)**.

| Coorte Held-Out (`256` blocchi/coorte) | Budget (`Ratio`) | `LLNL ZFP` PSNR (`SSIM`) | `DICOM JPEG-2000` (`OpenJPEG`) | **`HYPR-Med v6-H8`** (`SSIM`) | **`HYPR-Med v6-H4*4C`** | **Δ vs `ZFP` / vs `J2K`** | Speedup Enc vs `J2K` | `TissueDC` (`HYPR` vs `J2K`) |
| :--- | :-: | --: | --: | --: | --: | --: | --: | --: |
| **`IXI-T1`** *(Philips `3.0T` Field-Jump)* | `256 B` (`64×`) | `28.98` (`0.8772`) | `28.81` (`0.8463`) | **`33.16 dB` (`0.9471`)** | `33.11 dB` (`37.3 µs`) | **`+4.18` / `+4.35 dB`** | **`84.5×`** (`9.8` vs `829 µs`) | **`3.1e-09`** vs `1.1e-03` |
| | `512 B` (`32×`) | `32.88` (`0.9493`) | `34.07` (`0.9589`) | **`35.99 dB` (`0.9735`)** | `35.96 dB` (`37.1 µs`) | **`+3.11` / `+1.92 dB`** | **`77.1×`** (`10.9` vs `841 µs`) | **`3.1e-09`** vs `3.4e-04` |
| | `1024 B` (`16×`) | `37.94` (`0.9840`) | `39.82` (`0.9894`) | **`39.87 dB` (`0.9894`)** | `39.82 dB` (`37.4 µs`) | **`+1.93` / `+0.05 dB`** | **`66.3×`** (`12.9` vs `855 µs`) | **`3.2e-09`** vs `1.4e-04` |
| **`IXI-T2`** *(Philips `3.0T` Unseen T2)* | `256 B` (`64×`) | `28.52` (`0.8886`) | `27.37` (`0.8198`) | **`33.06 dB` (`0.9556`)** | `33.03 dB` (`37.4 µs`) | **`+4.54` / `+5.69 dB`** | **`83.1×`** (`9.9` vs `822 µs`) | **`2.7e-09`** vs `1.4e-03` |
| | `512 B` (`32×`) | `33.35` (`0.9610`) | `33.08` (`0.9559`) | **`36.48 dB` (`0.9807`)** | `36.48 dB` (`37.1 µs`) | **`+3.13` / `+3.40 dB`** | **`77.5×`** (`10.8` vs `837 µs`) | **`2.8e-09`** vs `4.4e-04` |
| | `1024 B` (`16×`) | `39.19` (`0.9895`) | `39.41` (`0.9901`) | **`41.04 dB` (`0.9935`)** | `41.03 dB` (`37.6 µs`) | **`+1.85` / `+1.63 dB`** | **`65.9×`** (`13.0` vs `856 µs`) | **`2.7e-09`** vs `1.5e-04` |
| **`IXI-MRA`** *(Philips `3.0T` Angiography)* | `256 B` (`64×`) | `34.69` (`0.8770`) | `35.08` (`0.8801`) | **`39.07 dB` (`0.9438`)** | `39.05 dB` (`37.0 µs`) | **`+4.38` / `+3.99 dB`** | **`83.8×`** (`9.8` vs `821 µs`) | **`1.5e-09`** vs `5.1e-04` |
| | `512 B` (`32×`) | `38.91` (`0.9485`) | `40.61` (`0.9638`) | **`42.11 dB` (`0.9718`)** | **`42.14 dB`** (`36.9 µs`) | **`+3.23` / `+1.53 dB`** | **`76.6×`** (`10.9` vs `835 µs`) | **`1.5e-09`** vs `1.6e-04` |
| | `1024 B` (`16×`) | `44.70` (`0.9859`) | **`46.79`** (`0.9911`) | `46.31 dB` (`0.9895`) | `46.33 dB` (`37.7 µs`) | **`+1.63` / `-0.46 dB`** | **`65.7×`** (`12.9` vs `847 µs`) | **`1.6e-09`** vs `5.8e-05` |
| **`IXI-IOP`** *(**GE `1.5T` Cross-Vendor!**)* | `256 B` (`64×`) | `29.77` (`0.9141`) | `28.77` (`0.8888`) | **`35.37 dB` (`0.9683`)** | `35.32 dB` (`37.3 µs`) | **`+5.60` / `+6.60 dB`** | **`80.8×`** (`10.1` vs `816 µs`) | **`5.5e-10`** vs `1.3e-03` |
| | `512 B` (`32×`) | `34.53` (`0.9665`) | `35.52` (`0.9729`) | **`38.39 dB` (`0.9841`)** | `38.39 dB` (`37.1 µs`) | **`+3.86` / `+2.87 dB`** | **`76.3×`** (`10.9` vs `831 µs`) | **`6.1e-10`** vs `3.4e-04` |
| | `1024 B` (`16×`) | `40.18` (`0.9903`) | `41.99` (`0.9936`) | `42.05 dB` (`0.9932`) | **`42.16 dB`** (`37.2 µs`) | **`+1.98` / `+0.17 dB`** | **`64.7×`** (`13.0` vs `841 µs`) | **`6.9e-10`** vs `9.9e-05` |

- **Vittoria `12 / 12` su `LLNL ZFP` e `11 / 12` sullo standard ospedaliero `DICOM JPEG-2000 (OpenJPEG v2.5.2)`**: il guadagno più ampio si registra proprio sul **cambio di costruttore (`Philips` $\to$ `General Electric IXI-IOP`)**, dove a `64×` (`256 B`) `HYPR-Med` stacca `ZFP` di **`+5.60 dB`** e `DICOM JPEG-2000` di **`+6.60 dB`**, codificando **`80×` più velocemente** di `OpenJPEG` (`~10 µs` vs `~820 µs/blocco`) e decodificando in **`37 µs/blocco`** (`> 110 milioni di voxel/s`) con errore di densità media tessutale **`~10⁻⁹`**.

---

## 5. Suite 5 — Mobile Stroke Unit / Tele-MRI su Grande Slab (`128×128×32 = 524.288` Voxel, `MTU = 256 B`)

| Burst Frame Loss | `Whole-Slab INT8 + Zstd-9` (`432.2 KB`) | `Argonne SZ3 Chunked` (`157.0 KB`) | `LLNL ZFP 1-MTU` (`32.0 KB`) | `DICOM JPEG-2000 Chunked` (`25.8 KB`) | **`HYPR-Med + v6-H4 1-MTU` (`32.0 KB = 64×`)** |
| :-: | --: | --: | --: | --: | --: |
| **`0%`** | `59.73 dB` (`100% RX`) | `41.75 dB` (`100% RX`) | `25.41 dB` (`100% RX`) | `25.41 dB` (`100% RX`) | **`29.49 dB` (`+4.08 dB` su ZFP/J2K)** |
| **`10%`** | *`11.02 dB` (`0.0% RX` — perso)* | `16.15 dB` (`68.8% RX`) | `18.15 dB` (`89.1% RX`) | `18.15 dB` (`89.1% RX`) | **`18.63 dB` (`89.1% RX`, #1 assoluto)** |
| **`25%`** | *`11.02 dB` (`0.0% RX` — perso)* | `13.36 dB` (`39.1% RX`) | `15.78 dB` (`73.4% RX`) | `15.78 dB` (`73.4% RX`) | **`15.99 dB` (`73.4% RX`, #1 assoluto)** |
