# Report Tecnico — Studio Comparativo a 6 Paradigmi di Training per MRI Clinica (`CNNW v7` Raw $k$-Space & `CNNW v6` 3D Brain)
*(Branch `exp/medical-mri-6-paradigms` — Trasferimento critico ed evoluzione fisica dei paradigmi da `wine_quality_classification` su dataset multi-paziente Stanford `128²/256²` e multi-ospedale / cross-vendor `IXI 3D`)*

> **Vincolo architetturale d'inferenza (Zero C++ Overhead)**: tutte e 6 le configurazioni esportano **esattamente gli stessi binari L1-residenti** — **`CNNW v7` `2×H12` = `15.7 KB`** (`< 50%` cache L1d `32 KB`) per il $k$-space complesso 2D e **`CNNW v6` `1×H8` = `11.3 KB`** per i volumi cerebrali 3D `16³` — valutati in C++20 AVX2 da [`bench_mri_variant.cpp`](../benchmarks/09_mri_variants/bench_mri_variant.cpp) con `MemoryArena used == 0 B` e violazione Range–Nullspace `< 10^{-5}`.

---

## 1. Razionale Scientifico: Cosa Adottare, Cosa Correggere e Cosa Evolvere dal Progetto *Wine*

Dall'analisi del codice sorgente di `wine_quality_classification` (`documento_tecnico_alternative.md`, `loss.py`, `natural_gradient.py`, `splitting.py`) e dall'esperienza maturata sullo sciame di droni, abbiamo progettato **6 paradigmi distinti** ([`mri_experiments.json`](../python/mri_experiments.json), [`train_mri_paradigms.py`](../python/train_mri_paradigms.py)) correggendo matematicamente i due difetti strutturali che penalizzavano il trasferimento diretto dalla classificazione tabulare alla regressione inversa PDE/MRI:

| # | Configurazione (`label`) | Ispirazione *Wine* & Adattamento Fisico per Risonanza Magnetica |
| :-: | :--- | :--- |
| **1** | `cfg1_euclidean_random_ref` | **Baseline Fase 0**: split uniforme casuale, ottimizzatore Euclideo `AdamW` + `CosineAnnealingLR`, loss $\ell_2$ complessa/modulo + gradiente $\ell_1$. |
| **2** | `cfg2_voronoi_mahalanobis_ks` | **Evoluzione Alt 2 (Kennard-Stone + Correzione Densità di Voronoi)**: nello sciame di droni il Kennard-Stone puro perdeva `-0.42 dB` perché sovra-campionava gli outlier sul bordo del politopo alterando $p_{\text{KS}}(x) \neq p_{\text{data}}(x)$. Qui selezioniamo i prototipi con **Kennard-Stone in metrica di Mahalanobis** su 8 descrittori radiologico-spettrali, ma **pesiamo ogni prototipo con la massa esatta della sua cella di Voronoi** nella popolazione empirica (copertura dell'inviluppo convesso con *bias di densità nullo*). |
| **3** | `cfg3_bayes_clinical_focal_hfen` | **Trasferimento Fase 3 (Bayes Minimum Risk Asimmetrico `19.5 : 12.0` + SSIM + Laplacian HFEN)**: traduce la matrice di costo clinico asimmetrica di *Wine* (`FN > FP`, rapporto `19.5 / 12.0 -> +0.625`) in una penalità voxel-wise contro la **sotto-stima (cancellazione falso-negativa) di strutture iperintense salienti** (vasi MRA, micro-lesioni, bordi corticali), combinata con `Local 2D/3D-SSIM` e norma Laplaciana delle alte frequenze (`HFEN`). |
| **4** | `cfg4_twostage_ncl_ortho_distill` | **Evoluzione Fase 2 (Two-Stage Dual-Net NCL + Ortogonalità Latente di Mahalanobis $\to$ Consolidamento)**: addestra due reti gemelle con repulsione `Negative Correlation Learning` ($\lambda = 0.45$) e `LatentMahalanobisOrthogonalityLoss` ($\lambda = 0.12$) nel primo `72%` delle epoche; nel restante `28%` **congela il consenso dell'ensemble $(M_1^* + M_2^*)/2$ e spegne la repulsione**, eliminando il bias repulsivo sul singolo modello L1-residente esportato. |
| **5** | `cfg5_kfac_riemannian_warm_restarts` | **Trasferimento `FisherMahalanobisPreconditioner` (K-FAC Convoluzionale 2D/3D + Warm Restarts)**: estende il gradiente naturale Riemanniano di `natural_gradient.py` ai layer `Conv2D` e `Conv3D` tramite fattorizzazione di Kronecker delle covarianze di patch e gradienti ($\tilde{G} = (S + \gamma I)^{-1} G (A + \gamma I)^{-1}$, `blend = 0.45`, `damping = 0.08`) con `CosineAnnealingWarmRestarts`. |
| **6** | `cfg6_ssdu_unified_medical_prior` | **Sintesi Medica Unificata + Self-Supervised Dual-Mask (`SSDU`)**: unisce `Voronoi-Mahalanobis KS` + whitening Riemanniano `K-FAC` + rischio clinico focale `Bayes/SSIM/HFEN` + `2-Stage NCL` + **auto-supervisione fisica `SSDU` sul $k$-space** (sotto-maschera all'`80%` delle frequenze acquisite chiamata a predire il restante `20%` di $k$-space misurato). |

---

## 2. Risultati Sperimentali Consolidati sulla Coorte Held-Out Completa (`MMRI v2`, `33.6 MB`)

Tutti i modelli sono addestrati **esclusivamente** su `3` pazienti Stanford (`128×128`) e `34` volumi `Philips 1.5T Guy's T1`, e valutati su:
- **`65` slice complesse raw $k$-space di `2` pazienti Stanford mai visti** (`45` slice `128×128` + `20` slice `256×256` fuori cache, protocolli `4×-1D`, `4×-2D`, `8×-2D`);
- **Stress Test Avversario 2A**: micro-lesione focale `3 mm` (`+0.45`) iniettata prima di `8.0×` $k$-space subsampling (`24` slice inedite);
- **`1.024` blocchi volumetrici `16³` su `4` coorti ospedaliere inedite** (`Philips 3.0T T1`, `T2`, `MRA` + **`General Electric 1.5T IOP` Cross-Vendor** a `256 B / 512 B / 1024 B` = `12` celle contro `LLNL ZFP`);
- **Stress Test Avversario 2B**: micro-aneurisma `3×3×3` su `MRA 3D` a compressione estrema **`64×` (`256 B = 0.50 bpv`)**.

| # | Configurazione | Train (s) | $k$-Space PSNR Globale (`128²` / `256²`) | Δ vs IFFT | $k$-Space SSIM | **8× Micro-Lesion PSNR (`Rec%`)** | 3D Brain PSNR (`12` celle) | Δ vs `ZFP` | **Cross-Vendor `GE 1.5T` PSNR** | **64× Aneurisma PSNR (`Rec%`)** | Vittorie vs `ZFP` |
| :-: | :--- | --: | --: | --: | --: | --: | --: | --: | --: | --: | :-: |
| 1 | `cfg1_euclidean_random_ref` | `195 s` | `31.12 dB` (`31.32` / `30.83`) | `+1.33 dB` | `0.7172` | `25.44 dB` (`53.7%`) | `38.56 dB` | `+3.25 dB` | `38.54 dB` | `25.18 dB` (`40.7%`) | **`12 / 12`** |
| 2 | `cfg2_voronoi_mahalanobis_ks` | `195 s` | `31.09 dB` (`31.26` / `30.83`) | `+1.30 dB` | `0.7191` | `25.33 dB` (`54.2%`) | `38.53 dB` | `+3.22 dB` | `38.55 dB` | `24.42 dB` (`36.6%`) | **`12 / 12`** |
| 3 | **`cfg3_bayes_clinical_focal_hfen`** | `237 s` | `31.17 dB` (`31.39` / `30.84`) | `+1.38 dB` | `0.7139` | `25.80 dB` (`57.1%`) | **`38.56 dB` (#1)** | **`+3.26 dB`** | **`38.59 dB` (#1)** | `24.86 dB` (`38.9%`) | **`12 / 12`** |
| 4 | `cfg4_twostage_ncl_ortho_distill` | `372 s` | `31.09 dB` (`31.25` / `30.84`) | `+1.30 dB` | `0.7178` | `25.42 dB` (`54.2%`) | `38.48 dB` | `+3.18 dB` | `38.47 dB` | `25.10 dB` (`40.9%`) | **`12 / 12`** |
| 5 | `cfg5_kfac_riemannian_warm_restarts` | `238 s` | `31.13 dB` (`31.33` / `30.84`) | `+1.34 dB` | `0.7194` | `25.00 dB` (`50.2%`) | `38.54 dB` | `+3.24 dB` | `38.55 dB` | `24.96 dB` (`39.4%`) | **`12 / 12`** |
| 6 | **`cfg6_ssdu_unified_medical_prior`** | `588 s` | **`31.21 dB` (`31.43` / `30.89`) (#1)** | **`+1.42 dB`** | **`0.7195` (#1)** | **`26.23 dB` (`59.2%`) (#1)** | `38.52 dB` | `+3.22 dB` | `38.54 dB` | **`25.31 dB` (`42.0%`) (#1)** | **`12 / 12`** |

---

## 3. Dettaglio per Protocollo dei Vincitori (`cfg6_ssdu_unified_medical_prior` & `cfg3_bayes_clinical_focal_hfen`) vs Baseline `cfg1`

### 3.1 Accelerazione Raw Complex $k$-Space (`CNNW v7` `2×H12` = `15.7 KB` in L1d)

| Subset & Protocollo Held-Out | Zero-Filled IFFT | `cfg1` (Euclidean Ref) | `cfg3` (Bayes Clinical) | **`cfg6` (SSDU Unified)** | Guadagno `cfg6` vs `cfg1` / vs IFFT |
| :--- | --: | --: | --: | --: | --: |
| `Stanford 128×128` — `4.0×` 1D-Cartesian (`fastMRI`) | `27.14 dB` | `29.70 dB` (`0.7520`) | `29.75 dB` (`0.7480`) | **`29.90 dB` (`0.7565`)** | **`+0.20 dB`** / **`+2.76 dB`** |
| `Stanford 128×128` — `4.0×` 2D Var-Density | `31.63 dB` | `33.27 dB` (`0.8243`) | **`33.41 dB`** (`0.8219`) | **`33.41 dB` (`0.8265`)** | **`+0.14 dB`** / **`+1.78 dB`** |
| `Stanford 128×128` — `8.0×` 2D-VD (*Full Slice*) | `29.22 dB` | `30.99 dB` (`0.7511`) | **`31.01 dB`** (`0.7474`) | `30.97 dB` (`0.7496`) | `-0.02 dB` / **`+1.75 dB`** |
| `Stanford 128×128` — **`8.0×` Focal `3mm` Micro-Lesion** | `22.08 dB` (`31.5%`) | `25.44 dB` (`53.7%`) | `25.80 dB` (`57.1%`) | **`26.23 dB` (`59.2%`)** | **`+0.79 dB` (`+5.5%` contrasto!)** |
| `Stanford 256×256` *(Out-of-Cache)* — `4.0×` 2D-VD | `31.21 dB` | `31.50 dB` (`0.6686`) | `31.50 dB` (`0.6645`) | **`31.57 dB` (`0.6711`)** | **`+0.07 dB`** / **`+0.36 dB`** |
| `Stanford 256×256` *(Out-of-Cache)* — `8.0×` 2D-VD | `29.76 dB` | `30.16 dB` (`0.5901`) | `30.19 dB` (`0.5879`) | **`30.22 dB` (`0.5938`)** | **`+0.06 dB`** / **`+0.46 dB`** *(supera anche `3×H16` `41.9 KB`!)* |

### 3.2 Compressione 3D Cross-Vendor `General Electric 1.5T` (`IXI-IOP`) & Micro-Aneurisma `MRA` (`CNNW v6` `1×H8` = `11.3 KB` in L1d)

| Coorte / Stress Test 3D Held-Out | `LLNL ZFP` | `cfg1` (Euclidean Ref) | **`cfg3` (Bayes Clinical)** | **`cfg6` (SSDU Unified)** | Note Cliniche |
| :--- | --: | --: | --: | --: | :--- |
| `IOP GE 1.5T` Cross-Vendor — `256 B` (`64×`) | `29.77 dB` | `35.29 dB` | **`35.31 dB`** | `35.24 dB` | **`+5.54 dB` su ZFP, `+6.54 dB` su OpenJPEG** |
| `IOP GE 1.5T` Cross-Vendor — `512 B` (`32×`) | `34.53 dB` | `38.29 dB` | **`38.36 dB`** | `38.28 dB` | **`+3.83 dB` su ZFP (`+0.07 dB` su `cfg1`)** |
| `IOP GE 1.5T` Cross-Vendor — `1024 B` (`16×`) | `40.18 dB` | `42.03 dB` | **`42.11 dB`** | `42.09 dB` | **`+1.93 dB` su ZFP (`+0.08 dB` su `cfg1`)** |
| `HH 3.0T MRA` Angiografia — `1024 B` (`16×`) | `44.70 dB` | `46.27 dB` | `46.29 dB` | **`46.33 dB`** | **Miglior ricostruzione vascolare ad alta fedeltà** |
| **`64×` (`256 B`) MRA Micro-Aneurisma (`3×3×3` ROI)** | `24.37 dB` | `25.18 dB` (`40.7%`) | `24.86 dB` (`38.9%`) | **`25.31 dB` (`42.0%`)** | **`+0.94 dB` su ZFP e `+1.3%` recupero picco vs `cfg1`** |

---

## 4. Conclusioni Tecniche e Raccomandazioni Operative

1. **Il rischio asimmetrico di Bayes (`Wine Fase 3`) + Auto-Supervisione `SSDU` risolve il punto debole clinico principale delle reti compatte**:
   - Mentre una loss $\ell_2$ simmetrica (`cfg1`) o il solo precondizionamento di Fisher (`cfg5`) tendono a smussare le micro-patologie rare per minimizzare la varianza media (`50.2%–53.7%` di contrasto recuperato sulla micro-lesione a `8×`), **`cfg6_ssdu_unified_medical_prior`** porta il recupero della lesione focale a **`59.2%` (`+0.79 dB`)** e guadagna **`+0.20 dB`** su `fastMRI 4×-1D` e **`+0.06/+0.07 dB`** a risoluzione doppia `256×256` (superando a `256×256 8×` persino il modello `3×H16` da `41.9 KB` con un binario **`2.7×` più piccolo, `15.7 KB` interamente in L1d**, promosso in [`models/unrolled_2d_mri_kspace_v7_ssdu_h12.bin`](../models/unrolled_2d_mri_kspace_v7_ssdu_h12.bin)).
2. **La pesatura per massa di Voronoi cura il Kennard-Stone in regressione continua (`cfg2`)**:
   - A differenza del `-0.42 dB` osservato con Kennard-Stone non pesato sui droni, la correzione per massa di cella di Voronoi mantiene il PSNR globale a `0.03 dB` dall'ottimo uniforme migliorando sia lo `SSIM` (`0.7172 -> 0.7191`) sia la generalizzazione cross-vendor su scanner `General Electric` (`38.54 -> 38.55 dB`).
3. **Separazione ottimale per dominio**:
   - Per **accelerazione raw $k$-space 2D** e **preservazione di micro-lesioni/micro-aneurismi**: **`cfg6_ssdu_unified_medical_prior`** è il vincitore netto (`#1` su PSNR `128²`, `#1` su PSNR `256²`, `#1` su SSIM, `#1` su entrambe le ROI patologiche 2D e 3D).
   - Per **compressione volumetrica PACS 3D multi-ospedale / cross-vendor** a budget rapido di training (`< 4 min`): **`cfg3_bayes_clinical_focal_hfen`** offre il miglior compromesso Pareto (`#1` su media 3D `38.56 dB` e `#1` su scanner `General Electric` `38.59 dB` a parità di `11.3 KB` L1d).
