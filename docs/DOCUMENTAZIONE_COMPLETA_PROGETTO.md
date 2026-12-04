# Documentazione Tecnica Esaustiva: Motore C11/C++20 di Compressione Geometrica e Ricostruzione tramite Constrained Deep Learning

> [!IMPORTANT]
> **Repository ufficiale:** [TommasoSpadaro10/constrained-geo-compression](https://github.com/TommasoSpadaro10/constrained-geo-compression)  
> **Ambiente di sviluppo e validazione:** Server Linux `hyperuranion-dev` (`/data/projects/neural_network`, architettura x86\_64 `Intel Core i5-10210U` con estensioni `AVX2`, `FMA`, `BMI2`, compilazione `C11` / `C++20` `-O3`, runtime di inferenza **zero-dependency** e **zero-allocation**).

---

## Indice

1. [Visione Esecutiva e Obiettivo del Progetto](#1-visione-esecutiva-e-obiettivo-del-progetto)
2. [Concetti Matematici di Base](#2-concetti-matematici-di-base)
   - 2.1 Problemi Inversi Lineari Sottodeterminati
   - 2.2 Decomposizione Ortogonale Range–Nullspace (Vincolo Hard)
   - 2.3 Topologia Discreta e Curve Space-Filling (Morton vs Hilbert)
   - 2.4 Operatori Impliciti Veloci in $O(N \log N)$: SRHT e Trasformata di Radon
   - 2.5 Omomorfismo Lineare e Fusione Distribuita su Canale Radio
3. [Architettura Software e Gestione Deterministica della Memoria](#3-architettura-software-e-gestione-deterministica-della-memoria)
   - 3.1 Separazione ABI C11 e Runtime C++20
   - 3.2 Flusso End-to-End di Codifica e Decodifica
   - 3.3 `MemoryArena`, `ArenaScope` e `TensorView` (Zero Dynamic Allocations)
   - 3.4 Formato Binario dei Pesi `CNNW` (`v1–v4`) e Caricamento Zero-Copy `mmap`
4. [Catalogo delle Ottimizzazioni Hardware e Low-Level (HPC)](#4-catalogo-delle-ottimizzazioni-hardware-e-low-level-hpc)
   - 4.1 Hardware Bit-Interleaving (`BMI2`: `PDEP`/`PEXT`) per Morton 2D/3D
   - 4.2 LUT in Cache L1 e Tiling 3D `4x4x4` In-Register SIMD per Hilbert
   - 4.3 Fast Walsh-Hadamard Radix-8 In-Register AVX2 con Cache Blocking L1
   - 4.4 Flip del Segno di Rademacher Branchless in IEEE-754
   - 4.5 Epilogue Fusion nel Layer di Null-Space e Non-Temporal Streaming Stores
   - 4.6 Ray-Tracing Discreto di Radon in Fixed-Point `Q16.16` Strength-Reduced
   - 4.7 Micro-Kernel di Inferenza Neurale Vettorizzati (`Linear`, `Conv1D`, `Conv2D`, `ReLU`)
5. [Il Router Analitico e il Protocollo Binario `HYPR`](#5-il-router-analitico-e-il-protocollo-binario-hypr)
6. [Scelte Implementative sui 5 Snodi Architetturali](#6-scelte-implementative-sui-5-snodi-architetturali)
   - Snodo 1: Pseudo-Inversa $\mathcal{A}^\dagger$ (Tight-Frame vs CG `fp64` e Ram-Lak FBP)
   - Snodo 2: Bridge Ibrido di Training C–PyTorch (`autograd.Function` via `ctypes`)
   - Snodo 3: Vincoli Fisici di Disuguaglianza — POCS vs Primal-Dual ADMM Unrolled (`CNNW v2/v4`)
   - Snodo 4: Quantizzazione Estrema (`INT8`, `INT4`, `1-Bit CS`) e Scatola di Tolleranza $\ell_\infty$
   - Snodo 5: Dispatching Ibrido (Concept C++20 Statico + Polimorfismo Runtime)
7. [Audit Ingegneristico: Bug Critici Rilevati e Corretti](#7-audit-ingegneristico-bug-critici-rilevati-e-corretti)
8. [Validazione Sperimentale, Benchmark Applicativi e Analisi Roofline](#8-validazione-sperimentale-benchmark-applicativi-e-analisi-roofline)
9. [Mappa Completa dei File del Repository](#9-mappa-completa-dei-file-del-repository)

---

## 1. Visione Esecutiva e Obiettivo del Progetto

Nella compressione scientifica di campi fisici multidimensionali (tomografia medica/SAR, campi scalari volumetrici, mappe di occupazione 3D per robotica e sciami di droni) esistono tradizionalmente due approcci opposti, entrambi con limiti strutturali:

1. **Compressive Sensing Classico (LASSO / TV / Basis Pursuit):** garantisce il rispetto delle misure lineari acquisite, ma richiede decine o centinaia di iterazioni costose in fase di decodifica e usa regolarizzatori analitici rigidi (es. Total Variation) che introducono artefatti a scalino (*staircasing*).
2. **Deep Learning Generativo End-to-End:** ricostruisce in pochi millisecondi tramite una rete neurale $f_\theta(y)$, ma **non offre alcuna garanzia algebrica**: la rete può alterare o "allucinare" anche le componenti del segnale che erano state effettivamente misurate dal sensore ($\mathcal{A} f_\theta(y) \neq y$).

Il progetto risolve alla radice questo compromesso fondendo:
- un **Encoder Geometrico Lineare ultra-leggero** in $O(N \log N)$ basato su curve *Space-Filling* e operatori impliciti (*matrix-free*);
- un **Decoder Neurale Vincolato (*Constrained Unrolled Deep Learning*)** che confina per costruzione geometrica l'output della rete neurale al solo **nucleo ($\ker \mathcal{A}$)** dell'operatore di misura, garantendo l'esattezza matematica rispetto ai dati acquisiti a precisione di macchina ($\|\mathcal{A}\hat{x} - y\|_2 \sim 10^{-6}$) oppure entro i limiti fisici esatti della quantizzazione ($\|\mathcal{A}\hat{x} - \tilde{y}\|_\infty \le \Delta/2$).

---

## 2. Concetti Matematici di Base

### 2.1 Problemi Inversi Lineari Sottodeterminati
Dato un segnale discretizzato $x \in \mathbb{R}^N$ (es. un volume $16 \times 16 \times 16$ o una slice tomografica $64 \times 64$, con $N = 4096$), l'acquisizione compressa applica un operatore lineare $\mathcal{A} \in \mathbb{R}^{M \times N}$ con $M \ll N$ (rapporto di compressione $N/M$, tipicamente $4\times$ prima della quantizzazione):

$$y = \mathcal{A} x \in \mathbb{R}^M$$

Poiché $M < N$, il sistema lineare $\mathcal{A} x = y$ ammette infiniti vettori soluzione: lo spazio $\mathbb{R}^N$ si decompone nella somma diretta ortogonale tra il **sottospazio delle righe** $\operatorname{Im}(\mathcal{A}^T)$ (dimensione $M$, osservato dalle misure) e il **Null-Space** $\ker(\mathcal{A}) = \{v \in \mathbb{R}^N : \mathcal{A} v = 0\}$ (dimensione $N - M$, invisibile al sensore):

$$\mathbb{R}^N = \operatorname{Im}(\mathcal{A}^T) \oplus \ker(\mathcal{A})$$

### 2.2 Decomposizione Ortogonale Range–Nullspace (Vincolo Hard)
Indicata con $\mathcal{A}^\dagger = \mathcal{A}^T (\mathcal{A}\mathcal{A}^T)^{-1}$ la pseudo-inversa di Moore-Penrose destra di $\mathcal{A}$ (che soddisfa $\mathcal{A}\mathcal{A}^\dagger = I_M$), gli operatori:

$$P_{\text{range}} = \mathcal{A}^\dagger \mathcal{A}, \qquad P_{\text{null}} = I_N - \mathcal{A}^\dagger \mathcal{A}$$

sono **proiettori ortogonali idempotenti** ($P_{\text{null}}^2 = P_{\text{null}}$) rispettivamente su $\operatorname{Im}(\mathcal{A}^T)$ e su $\ker(\mathcal{A})$. Qualsiasi ricostruzione $\hat{x}$ generata dal motore ha la forma:

$$\hat{x} = \underbrace{\mathcal{A}^\dagger y}_{\text{Componente esatta nel Range}} + \underbrace{(I_N - \mathcal{A}^\dagger \mathcal{A}) f_\theta(y)}_{\text{Componente generativa nel Null-Space}}$$

Moltiplicando a sinistra per $\mathcal{A}$:

$$\mathcal{A}\hat{x} = \mathcal{A}\mathcal{A}^\dagger y + (\mathcal{A} - \mathcal{A}\mathcal{A}^\dagger \mathcal{A}) f_\theta(y) = I_M y + (\mathcal{A} - \mathcal{A}) f_\theta(y) = y$$

> [!NOTE]
> **Proprietà fondamentale di sicurezza numerica:** L'identità $\mathcal{A}\hat{x} = y$ vale **qualunque siano i pesi $\theta$ della rete neurale** — anche qualora i pesi fossero non addestrati, corrotti o puramente casuali! La rete neurale non può in alcun modo corrompere l'informazione misurata; può solo sintetizzare le frequenze mancanti appartenenti a $\ker(\mathcal{A})$.

Nella versione **Unrolled** a $K$ stadi implementata in `ConstrainedSolver`, questo schema viene iterato raffinando progressivamente la stima $x^{(k)}$:

$$x^{(0)} = \mathcal{A}^\dagger y, \qquad \tilde{x}^{(k+1)} = x^{(k)} + g_{\theta_k}\!\left(x^{(k)}\right), \qquad x^{(k+1)} = \mathcal{A}^\dagger y + (I - \mathcal{A}^\dagger \mathcal{A}) \tilde{x}^{(k+1)}$$

### 2.3 Topologia Discreta e Curve Space-Filling (Morton vs Hilbert)
Un tensore 3D $T(z, y, x)$ linearizzato nel classico ordine lessicografico (*row-major* `z*D*D + y*D + x`) presenta discontinuità spaziali enormi ai bordi di riga e di piano: due voxel adiacenti lungo l'asse $z$ distano $D^2$ posizioni in memoria.

Per preservare la località spaziale nel passaggio $3\text{D}/2\text{D} \leftrightarrow 1\text{D}$, il progetto implementa due biiezioni discrete:
- **Curva di Morton (Z-Order):** ottenuta interlacciando i bit delle coordinate $(x, y, z) \mapsto \dots z_1 y_1 x_1 z_0 y_0 x_0$. È calcolabile in hardware in 3 cicli di clock, ma presenta salti diagonali tra ottanti successivi.
- **Curva di Hilbert 2D/3D:** curva frattale auto-simile in cui **ogni passo consecutivo nell'indice 1D $d \mapsto d+1$ corrisponde sempre a due celle adiacenti per faccia (distanza di Manhattan esattamente pari a 1)**. Soddisfa la condizione di Hölder discreta $\|H(d_1) - H(d_2)\|_2 \le C |d_1 - d_2|^{1/3}$, trasformando campi 3D fisicamente lisci in segnali 1D ad altissima autocorrelazione e sparsi nel dominio di Walsh-Hadamard.

### 2.4 Operatori Impliciti Veloci in $O(N \log N)$: SRHT e Trasformata di Radon
Istanziare esplicitamente una matrice densa $\mathcal{A} \in \mathbb{R}^{M \times N}$ richiederebbe memoria $O(MN)$ e costo computazionale $O(MN)$ (proibitivo già per $N = 65536$). Tutti gli operatori del progetto sono quindi **impliciti (*matrix-free*)**:

1. **Subsampled Randomized Hadamard Transform (SRHT):**
   $$\mathcal{A} = S \cdot H_N \cdot D_{\text{seed}}$$
   - $D_{\text{seed}} = \operatorname{diag}(\pm 1)$: matrice diagonale di segni casuali di Rademacher generati deterministicamente da un seed a 64 bit. Ha il compito matematico di "spalmare" uniformemente su tutto lo spettro anche segnali concentrati su singoli picchi (es. impulsi di Dirac), garantendo la *Restricted Isometry Property (RIP)* universale.
   - $H_N$: trasformata di Walsh-Hadamard veloce normalizzata per $1/\sqrt{N}$, simmetrica e ortogonale ($H_N^T = H_N$, $H_N^2 = I_N$), calcolabile in $O(N \log_2 N)$ con sole somme e sottrazioni.
   - $S \in \mathbb{R}^{M \times N}$: operatore di subsampling pseudo-casuale biiettivo su $\{0, \dots, N-1\}$ tramite permutazione affine dispari $(a \cdot i + b) \bmod N$ ($a$ dispari, $\gcd(a, N)=1$ poiché $N=2^k$).
   - Poiché $D$ e $H_N$ sono ortogonali e $S S^T = I_M$, l'operatore SRHT è un **Tight-Frame esatto**:
     $$\mathcal{A}\mathcal{A}^T = S H_N D^2 H_N^T S^T = S S^T = I_M \implies \mathcal{A}^\dagger = \mathcal{A}^T$$
     La pseudo-inversa coincide quindi esattamente con l'aggiunto $\mathcal{A}^T$, senza alcuna inversione di sistema!

2. **Trasformata di Radon Discreta 2D:**
   Integra l'immagine lungo fasci di raggi parametrizzati da angolo $\theta_a \in [0, \pi)$ e offset radiale $\rho_r$:
   $$(\mathcal{A} x)(a, r) = \sum_{t} x\big(\lfloor x_c + \rho_r \cos\theta_a - t \sin\theta_a \rfloor,\ \lfloor y_c + \rho_r \sin\theta_a + t \cos\theta_a \rfloor\big)$$
   È l'operatore naturale quando il segnale presenta **forte anisotropia direzionale** (fronti d'onda planari, bordi netti, tomografia a raggi X / SAR). Non essendo un tight-frame ($\mathcal{A}\mathcal{A}^T \neq I_M$), il progetto fornisce sia l'inversione analitica **Filtered Back-Projection (FBP)** con filtro rampa di **Ram-Lak**, sia l'inversione algebrica esatta tramite **Conjugate Gradient (CG)** in doppia precisione.

### 2.5 Omomorfismo Lineare e Fusione Distribuita su Canale Radio
Poiché l'encoder SRHT è strettamente lineare, se $K$ agenti autonomi (es. uno sciame di droni) condividono lo stesso seed di Rademacher a 64 bit (8 byte di configurazione iniziale) e osservano mappe locali $X_1, \dots, X_K \in \mathbb{R}^N$, vale l'**omomorfismo additivo esatto**:

$$\sum_{i=1}^K y_i = \sum_{i=1}^K \mathcal{A} X_i = \mathcal{A} \left(\sum_{i=1}^K X_i\right)$$

La stazione base (o il canale radio in sovrapposizione coerente / aggregazione mesh) somma direttamente i vettori compressi $y_i \in \mathbb{R}^M$ in $O(M)$ ed esegue **una sola decodifica neurale vincolata** per ricostruire la mappa globale $\sum_i X_i$, mantenendo complessità di decodifica **indipendente dal numero di droni $K$**!

---

## 3. Architettura Software e Gestione Deterministica della Memoria

### 3.1 Separazione ABI C11 e Runtime C++20
Il progetto adotta un'architettura stratificata a due livelli:
- **Layer C11 (`include/*_kernels.h`, `src/*.c`):** funzioni pure `extern "C"` prive di stato globale mutabile, senza eccezioni né allocazioni, operanti su puntatori raw `float*` / `const float*`. Espongono sempre la doppia implementazione **Scalar Reference** (usata come oracolo matematico nei test) e **Hardware-Optimized (`AVX2` / `FMA` / `BMI2`)**.
- **Layer C++20 (`include/*.hpp`, `src/constrained_solver.cpp`, `src/neuron.cpp`):** gestione RAII deterministica della memoria (`MemoryArena`), viste non-owning (`std::span`, `TensorView`), astrazione operatori (`LinearOperator` + concept `LinearOperatorLike`), routing analitico e solver vincolato.

### 3.2 Flusso End-to-End di Codifica e Decodifica

```mermaid
flowchart LR
    subgraph Encoder ["Encoder Geometrico Veloce O(N log N)"]
        IN["Blocco Input 2D/3D (x)"] --> ROUTER["AnalyticalRouter\n(Hurst, Gini, Structure Tensor)"]
        ROUTER -->|Smooth| HILB["Hilbert 3D Tiled 4x4x4 AVX2"]
        ROUTER -->|Anisotropo| RAD["Radon Q16.16 DDA"]
        HILB --> SRHT["SRHT (Rademacher XOR + FWHT Radix-8)"]
        ROUTER -->|Sparso| SRHT
        SRHT --> QUANT["Quantizer\n(FP32 / INT8 / INT4 / 1-Bit)"]
        RAD --> QUANT
    end

    QUANT --> PKT["Pacchetto Binario HYPR\n(Header 32B + Payload)"]

    subgraph Decoder ["Decoder Constrained Unrolled C++20 (Zero-Alloc)"]
        PKT --> UNPACK["Dequantizer + Tolleranza Δ/2"]
        UNPACK --> PINV["Range Init: x_range = A† y"]
        PINV --> LOOP["Unrolled Block k=1..K\nConv1D/2D AVX2 + ReLU"]
        LOOP --> PROJ["Proiezione Vincolo Misura\n(Null-Space Fused / L∞ Box / 1-Bit)"]
        PROJ --> ADMM["Vincolo Fisico Disuguaglianza\n(POCS / ADMM [v,u] + CBF)"]
        ADMM -->|Next step| LOOP
        ADMM --> UNFOLD["Unfold Hilbert + Stream Store"]
    end
```

### 3.3 `MemoryArena`, `ArenaScope` e `TensorView` (Zero Dynamic Allocations)
Nel file `include/memory_arena.hpp`, la classe `nn::MemoryArena` pre-alloca all'avvio un unico blocco contiguo tramite `std::aligned_alloc(64, capacity)`.
- Ogni allocazione `arena.allocate<T>(count, 64)` avanza semplicemente un offset intero allineato a multipli di 64 byte (`(offset + 63) & ~63`) in **tempo $O(1)$** (2 istruzioni assembly).
- La guardia RAII `nn::ArenaScope` salva il marker all'ingresso di ogni funzione/iterazione e lo ripristina nel distruttore (`offset_ = marker_`), garantendo **zero frammentazione, zero chiamate a `malloc`/`free` nel loop real-time e verifica formale di assenza di leak** (`arena.used() == 0` verificato alla fine di ogni test e benchmark).
- `nn::TensorView<T>` fornisce indicizzazione 1D/2D/3D zero-overhead su buffer Arena già allineati.

### 3.4 Formato Binario dei Pesi `CNNW` (`v1–v4`) e Caricamento Zero-Copy `mmap`
Per eliminare qualsiasi dipendenza da librerie esterne (ONNX/Protobuf/libtorch) nel runtime C++20, `UnrolledWeights` mappa direttamente in memoria virtuale il file binario piatto `.bin` tramite la syscall POSIX `mmap(..., PROT_READ, MAP_PRIVATE, ...)`:
- **Header fisso a 20 byte (`<5I` little-endian):**
  - `magic = 0x434E4E57` (`"CNNW"`)
  - `num_blocks` ($K$, numero di step *unrolled*)
  - `version`:
    - `v1`: **1D-CNN** standard (`in_channels = 1`, `spatial_dims = 1`)
    - `v2`: **1D-CNN Primal-Dual ADMM** (`in_channels = 2`, riceve `[v, u]` con i moltiplicatori di Lagrange)
    - `v3`: **2D-CNN** per tomografia/immagini (`in_channels = 1`, `spatial_dims = 2`, kernel $K \times K$)
    - `v4`: **2D-CNN Primal-Dual ADMM** (`in_channels = 2`, `spatial_dims = 2`)
  - `hidden_channels` ($H$) e `kernel_size` ($K$).
- Seguono contiguamente i puntatori `float32` (`w1, b1, w2, b2`) per ciascun blocco: `std::span<const float>` punta direttamente alle pagine mappate dal kernel Linux, con tempo di avvio istantaneo e zero copie in RAM.

---

## 4. Catalogo delle Ottimizzazioni Hardware e Low-Level (HPC)

Ogni kernel numerico in `src/` è stato ingegnerizzato per sfruttare la microarchitettura x86\_64 (`AVX2`, `FMA`, `BMI2`, gerarchia cache L1D da `32 KB`, cache line da `64 B`):

### 4.1 Hardware Bit-Interleaving (`BMI2`: `PDEP`/`PEXT`) per Morton 2D/3D
In `src/space_filling_kernels.c`, la codifica/decodifica scalare di Morton richiede una cascata di maschere e shift bit-a-bit. La versione ottimizzata utilizza direttamente le istruzioni hardware x86 **Parallel Bits Deposit (`_pdep_u64`)** e **Parallel Bits Extract (`_pext_u64`)**:
- Codifica 3D in 3 istruzioni pure senza alcun salto condizionato:
  `_pdep_u64(x, 0x1249249249249249ULL) | _pdep_u64(y, 0x2492492492492492ULL) | _pdep_u64(z, 0x4924924924924924ULL)`.

### 4.2 LUT in Cache L1 e Tiling 3D `4x4x4` In-Register SIMD per Hilbert
Un ciclo ingenuo che scorre linearmente un volume 3D scrivendo nell'indice 1D di Hilbert `out[hilbert(x,y,z)]` effettua **scatter casuali in RAM**, sprecando fino al 93% di ogni cache line da 64 byte.
- **Soluzione implementata (`hilbert3d_fold_tiled_avx2` / `unfold_tiled_avx2`):**
  1. Le transizioni di orientamento degli ottanti di Hilbert sono precalcolate in una *Lookup Table* compatta allineata in memoria, permanentemente residente in cache **L1 Data**.
  2. Il volume viene suddiviso in micro-cubi di dimensione **$4 \times 4 \times 4 = 64$ float = 256 byte = 4 cache line esatte**. Poiché la curva di Hilbert visita ogni sotto-cubo $4 \times 4 \times 4$ come un segmento **strettamente contiguo di 64 elementi** nell'array 1D, il kernel carica le righe del micro-cubo con load vettoriali `_mm_loadu_ps`, riordina i 64 voxel in un buffer locale L1 secondo la sotto-curva di Hilbert 64-entry e scarica nell'array 1D con 8 store contigui `_mm256_storeu_ps`!
  3. **Impatto reale misurato:** nella demo 3D la latenza di decodifica Hilbert+SRHT è scesa da **`291 µs` a `31–36 µs` (`8.1x–9.3x` speedup)**.

### 4.3 Fast Walsh-Hadamard Radix-8 In-Register AVX2 con Cache Blocking L1
Una FWHT standard esegue $\log_2 N$ scansioni dell'intero array in RAM: non appena lo stride supera la pagina da `4 KB` e la capienza della L1 (`32 KB`), il codice crolla per *cache thrashing* e *TLB miss*.
- In `src/implicit_operators_kernels.c` (`fwht_inplace_radix8_avx2`):
  - **Primi 3 stage (*Radix-8*) interamente dentro i registri YMM** da 256 bit (`fwht_radix8_register_avx2`) tramite `_mm256_shuffle_ps`, `_mm256_permute_ps` e `_mm256_permute2f128_ps`, con **zero accessi intermedi alla memoria**.
  - **Cache-Blocking L1 (`L1_BLOCK_FLOATS = 4096` = `16 KB`):** tutti gli stage fino a `stride < 4096` vengono completati blocco per blocco mentre i dati sono ancora caldi in L1D, riducendo drasticamente i trasferimenti da L2/L3/DRAM.

### 4.4 Flip del Segno di Rademacher Branchless in IEEE-754
Applicare segni casuali $\pm 1$ tramite un `if (rand_bit) x = -x;` causerebbe il **50% esatto di branch mispredictions** (caso pessimo assoluto per la pipeline della CPU).
- `rademacher_flip_avx2` genera bit pseudo-casuali direttamente in registri AVX2 (`_mm256_xor_si256` / Xorshift vettoriale), isola esclusivamente il **bit 31** (bit di segno IEEE-754 single-precision) tramite `_mm256_and_si256(rng, 0x80000000)` ed esegue un singolo `_mm256_xor_ps` sui float: inversione esatta del segno in **1 ciclo di clock, zero moltiplicazioni FP e zero branch**!

### 4.5 Epilogue Fusion nel Layer di Null-Space e Non-Temporal Streaming Stores
Nella formula $\hat{x} = x_{\text{range}} + f_y - \mathcal{A}^\dagger(\mathcal{A} f_y)$, scrivere in RAM il vettore $\mathcal{A}^\dagger(\mathcal{A} f_y)$ per poi rileggerlo subito dopo triplicherebbe inutilmente il traffico sul bus di memoria.
- `srht_nullspace_fused_avx2` azzera direttamente in-place le componenti $i \ge M$ nello spazio trasformato (calcolando $(I - S^T S) H D f_y$ o $S^T S H D f_y$) e **fonde la combinazione algebrica `x_range + f_y - proj` nell'epilogo finale** mentre i valori risiedono ancora nei registri YMM.
- Nella scrittura finale dell'output ricostruito (`stream_copy_avx2` e `epilogue_fusion_avx2`), quando il puntatore di destinazione è allineato a 32 byte (`((uintptr_t)dst & 31) == 0`), viene utilizzata l'istruzione **Non-Temporal Store `_mm256_stream_ps`** seguita da `_mm_sfence()`, bypassando la gerarchia cache ed evitando il ciclo inutile di *Read-For-Ownership (RFO)* (raggiungendo **`22.38 GB/s`** effettivi su singolo core).

### 4.6 Ray-Tracing Discreto di Radon in Fixed-Point `Q16.16` Strength-Reduced
In `radon2d_forward_q16_16` e `radon2d_adjoint_q16_16`:
- Le funzioni trigonometriche $\cos\theta_a, \sin\theta_a$ sono pre-quantizzate una sola volta in interi a 32 bit in formato **`Q16.16`** (`round(cos * 65536)`).
- **Strength Reduction DDA esatta:** anziché ricalcolare `rho*c - t*s` con moltiplicazioni a 64 bit ad ogni passo lungo il raggio, la coordinata sub-pixel iniziale viene calcolata una sola volta fuori dal loop interno, e ogni passo avanza con **sole somme intere e shift a destra (`>> 16`)**:
  `x_q32 += step_x_q32; y_q32 += step_y_q32;`.
- Poiché forward e adjoint percorrono bit-a-bit la medesima traiettoria intera, il **Dot-Product Test** $\langle \mathcal{A}x, y \rangle = \langle x, \mathcal{A}^T y \rangle$ è verificato con errore relativo **`3.60e-09`**!

### 4.7 Micro-Kernel di Inferenza Neurale Vettorizzati (`Linear`, `Conv1D`, `Conv2D`, `ReLU`)
In `src/neural_inference_kernels.c`:
- `linear_forward_avx2`: prodotto scalare riga-vettore con accumulo `_mm256_fmadd_ps` e riduzione orizzontale SSE3 (`_mm_movehdup_ps` / `_mm_movehl_ps`).
- `conv1d_forward_avx2` e `conv2d_forward_avx2`: convoluzioni con **zero-padding centrato (`pad = k / 2`)** — identico a `torch.nn.Conv1d` / `Conv2d` — riformulate scambiando il ciclo sul tap del filtro $k$ all'esterno e vettorizzando contiguamente lungo l'asse spaziale con `_mm256_fmadd_ps` senza bisogno di matrici intermedie `im2col` (zero memoria extra!).

---

## 5. Il Router Analitico e il Protocollo Binario `HYPR`

Prima di comprimere un blocco dati, `AnalyticalRouter` (`include/analytical_router.hpp` + `src/router_kernels.c`) ispeziona la struttura matematica del segnale con tre kernel AVX2 a singolo passaggio:

1. **Autocorrelazione lag-1 & Esponente di Hurst ($H \in [0, 1]$):** accumula in AVX2 media, varianza, covarianza lag-1 e variogramma $\mathbb{E}[(x_{i+1}-x_i)^2]$, stimando la persistenza spaziale $H = \operatorname{clamp}(1 - \frac{\mathbb{E}[\Delta x^2]}{4\,\text{Var}(x)}, 0, 1)$. Se $H > 0.6$ o $\rho_1 > 0.4$, attiva il folding topologico di **Hilbert (`OPERATOR_HILBERT`)**.
2. **Indice di Gini Spettrale ($G \in [0, 1]$):** esegue una FWT veloce su blocchi da 256 campioni e misura la concentrazione energetica dei coefficienti ordinati:
   $$G = 1 - \frac{2 \sum_{i=0}^{255} (256 - i - 0.5)\,|c_{(i)}|}{256 \sum_{i=0}^{255} |c_{(i)}|}$$
   Valori elevati ($G > 0.45$) confermano la sparsità nel dominio di Walsh-Hadamard, attivando **SRHT (`OPERATOR_CS_HADAMARD`)**.
3. **Anisotropia del Tensore di Struttura 2D/3D ($A \in [0, 1]$):** calcola in AVX2/FMA le differenze finite centrali $(g_x, g_y, g_z)$ e integra le 6 componenti simmetriche di $J = \sum \nabla u \nabla u^T$:
   - In 2D (`dim_z < 3`): coerenza agli autovalori $\frac{\sqrt{(J_{xx}-J_{yy})^2 + 4 J_{xy}^2}}{J_{xx}+J_{yy}}$.
   - In 3D (`dim_z >= 3`): anisotropia frazionaria di Frobenius $\sqrt{\frac{3}{2} \frac{\|J\|_F^2 - (\operatorname{tr} J)^2 / 3}{\|J\|_F^2}}$.
   Quando il campo presenta fronti direzionali netti ($A > 0.65$ e $H < 0.75$), il router seleziona in mutua esclusione la **Trasformata di Radon (`OPERATOR_RADON | RECON_CG`)**.

Il pacchetto serializzato inizia con una struct `CompressedPacketHeader` (`#pragma pack(push, 1)`, esattamente **32 byte**):
- `magic` (`"HYPR"` = `0x48595052`), `version` (`1`), `flags` (`HILBERT`, `CS_HADAMARD`, `RADON`, `RECON_CG`, `CONSTRAINT_POCS`, `QUANT_INT8`, `QUANT_INT4`, `QUANT_1BIT`), `grid_dim`, `original_size`, `compressed_measurements`, `rademacher_seed`, `quant_scale` ($\Delta$), `quant_offset`, `tolerance_half_width` ($\Delta/2$).

---

## 6. Scelte Implementative sui 5 Snodi Architetturali

Il Vademecum individuava cinque bivi progettuali critici. Anziché limitarsi alle sole opzioni minime, nel progetto sono state integrate e validate le soluzioni più complete e rigorose per ciascuno snodo:

### Snodo 1 — Calcolo della Pseudo-Inversa $\mathcal{A}^\dagger$
- **Scelta adottata:** **Supporto completo a entrambe le famiglie di operatori.**
  - Per **SRHT** (*Tight-Frame*, $\mathcal{A}\mathcal{A}^T = I_M$): $\mathcal{A}^\dagger = \mathcal{A}^T$ esatta in $O(N \log N)$ con Epilogue Fusion.
  - Per **Radon Discreto** ($\mathcal{A}\mathcal{A}^T \neq I_M$): implementati sia il solver iterativo **Conjugate Gradient con accumulatori `fp64`** e regolarizzazione di Tikhonov $\varepsilon = 10^{-6}$ (che porta l'errore relativo di pseudo-inversione a `5.22e-06`), sia la **Filtered Back-Projection (FBP)** analitica con filtro discreto **Ram-Lak** (`255 µs` su immagini $64 \times 64$).

### Snodo 2 — Ambiente di Training e Parità Numerica
- **Scelta adottata:** **Bridge Ibrido C–PyTorch con zero discrepanze numeriche.**
  - `CMakeLists.txt` compila i kernel C anche come libreria dinamica `libnn_kernels_shared.so`.
  - In `python/train_unrolled.py`, `CSRHTForwardFn` e `CSRHTAdjointFn` ereditano da `torch.autograd.Function` invocando via `ctypes` esattamente `srht_forward_avx2` nel forward e `srht_adjoint_avx2` nel backward (poiché la trasposta del Jacobiano di un operatore lineare coincide col suo aggiunto $\mathcal{A}^T$!).
  - Sono stati addestrati ed esportati in `models/` **4 modelli specializzati**:
    1. `unrolled_weights.bin` (`CNNW v1`, 1D SRHT): da `10.35 dB` a **`20.25 dB`** (`+9.90 dB`)
    2. `unrolled_admm_v2.bin` (`CNNW v2`, Primal-Dual ADMM 2 canali `[v, u]`): da `6.98 dB` a **`20.99 dB`** (`+14.01 dB`)
    3. `unrolled_int4_qat.bin` (`CNNW v1`, Quantization-Aware `INT4` con *Straight-Through Estimator*): da `6.76 dB` a **`19.92 dB`** (`+13.16 dB`)
    4. `unrolled_2d_tomo.bin` (`CNNW v3`, 2D-CNN per Tomografia): da `10.76 dB` a **`17.85 dB`** (`+7.09 dB`)

### Snodo 3 — Vincoli di Disuguaglianza: POCS vs Primal-Dual ADMM Unrolled
- **Scelta adottata:** **Implementati sia POCS sia Primal-Dual ADMM Unrolled a 2 canali (`CNNW v2` / `v4`).**
  - L'ottimizzazione vincolata viene splittata tramite variabile ausiliaria $z \in [x_{\min}, x_{\max}]^N$ e **moltiplicatore duale scalato di Lagrange $u^{(k)}$**:
    1. Argomento prossimale: $v^{(k)} = z^{(k)} - u^{(k)}$ (vettorizzato AVX2).
    2. **Passaggio duale nella rete (`CNNW v2/v4`):** il tensore a 2 canali $[v^{(k)}, u^{(k)}]$ entra direttamente nel blocco residuo `Conv1D/2D(2 -> H) -> ReLU -> Conv1D/2D(H -> 1)`, permettendo alla rete di "vedere" dove il vincolo fisico sta spingendo!
    3. $x$-update: proiezione sul vincolo di misura $x^{(k+1)} = \Pi_{\mathcal{C}_{\text{meas}}}(v^{(k)} + \Delta_{\text{nn}})$.
    4. $z/u$-update fuso in un singolo passaggio AVX2/FMA (`admm_z_u_update_avx2`):
       $$z^{(k+1)} = \operatorname{clamp}\!\left(x^{(k+1)} + u^{(k)},\ x_{\min},\ x_{\max}\right), \qquad u^{(k+1)} = u^{(k)} + \rho\left(x^{(k+1)} - z^{(k+1)}\right)$$
  - A parità di iterazioni (20 step), ADMM puro converge a MSE inferiore rispetto a POCS (`1.34e-02` vs `1.46e-02`) mantenendo $\|\mathcal{A}\hat{x}-y\|_2 = 8.96 \times 10^{-7}$.

### Snodo 4 — Quantizzazione Estrema (`INT4` & `1-Bit CS`) e Scatola di Tolleranza $\ell_\infty$
- **Scelta adottata:** **Implementate `INT8`, `INT4` packed (2 valori/byte) e `1-Bit CS` packed (8 segni/byte) con proiettori geometrici dedicati.**
  - Quando $y$ viene quantizzato a passo $\Delta$ (`INT4` in $[-7, +7]$, compressione payload $8\times$ rispetto a `fp32`, ossia **$32\times$ totale** combinata con SRHT $4\times$), imporre rigidamente $\mathcal{A}x = \tilde{y}$ forzerebbe la ricostruzione a riprodurre il rumore di quantizzazione!
  - Il vero vincolo fisico soddisfatto dal segnale originale è la **scatola di tolleranza $\ell_\infty$**:
    $$\mathcal{B}_\infty(\tilde{y}, \tfrac{\Delta}{2}) = \left\{x \in \mathbb{R}^N : \|\mathcal{A}x - \tilde{y}\|_\infty \le \frac{\Delta}{2}\right\}$$
  - Per operatori tight-frame ($\mathcal{A}\mathcal{A}^T = I_M$), `LinearOperator::project_linf_box` calcola la **proiezione euclidea esatta in forma chiusa**:
    $$z = \mathcal{A}x, \qquad z_{\text{proj}} = \operatorname{clamp}\!\left(z,\ \tilde{y} - \tfrac{\Delta}{2},\ \tilde{y} + \tfrac{\Delta}{2}\right), \qquad x_{\text{proj}} = x + \mathcal{A}^\dagger(z_{\text{proj}} - z)$$
    Lasciando la rete neurale libera di muoversi all'interno di ciascun intervallo $[\tilde{y}_i - \Delta/2, \tilde{y}_i + \Delta/2]$ senza mai sforarlo!
  - Per **`1-Bit CS`** (compressione totale **$128\times$** rispetto a `fp32`), `project_1bit_sign` proietta sul cono di consistenza dei segni $s_i (\mathcal{A}x)_i \ge \varepsilon$, raggiungendo il **100% di segni coerenti (`128/128`)** e similarità coseno `0.871–0.882` col segnale continuo originale.

### Snodo 5 — Dispatching degli Operatori (Statico vs Runtime)
- **Scelta adottata:** **Architettura ibrida Template C++20 + Polimorfismo Virtuale.**
  - All'ingresso di rete (`AdaptiveCompressionEncoder`/`Decoder`), uno `switch`/branch sui bit di `header.flags` smista verso istanze template specializzate (`decode_pipeline<OpType, HasHilbert, HasPocs>`).
  - In `ConstrainedSolver`, il concept C++20 `LinearOperatorLike` abilita `solve_static<OpType>(...)` per azzerare il costo di chiamate virtuali nei loop ad alta frequenza (usato nei benchmark tomografici e sciame di droni), mantenendo `solve(const LinearOperator&, ...)` per il polimorfismo dinamico (verificati bit-identici `max_diff = 0.00e+00`).

---

## 7. Audit Ingegneristico: Bug Critici Rilevati e Corretti

Durante l'ispezione iniziale del codice esistente sul server sono stati individuati e risolti **7 bug critici** (funzionali, numerici e di sicurezza memoria):

| File | Problema Rilevato | Soluzione Implementata | Impatto Verificato |
| :--- | :--- | :--- | :--- |
| `analytical_router.hpp` | `inspect()` passava dimensioni fisse `(1, 1, 1)` al kernel del tensore di struttura, rendendo l'anisotropia sempre `0.000` e impedendo l'attivazione di Radon. | Introdotto overload `inspect(data, dx, dy, dz)` con deduzione geometrica 2D/3D e regole mutuamente esclusive `RADON` vs `HILBERT/CS`. | Il fascio planare direzionale (Blocco C) passa da Anisotropia `0.000` a **`1.000`**, attivando `RADON \| CG`. |
| `router_kernels.c` | Accumulatori `s_x`/`s_x2` su `size` campioni divisi per `size - 1` + loop tail duplicato; Hurst non limitato (esplodeva a `2.480`); underflow unsigned su `dim_z == 0` e immagini 2D ignorate. | Allineati tutti gli accumulatori su $N = \text{size}-1$ coppie, variogramma Hurst in $[0, 1]$, supporto AVX2 sia 2D sia 3D. | Hurst rientra nel dominio fisico $[0,1]$ (`0.984` su campi lisci, `0.556` su onde). |
| `adaptive_pipeline.hpp` | Chiamava `hilbert3d_fold/unfold_scalar` invece della versione tiled AVX2; allocava `std::vector<int8_t>` su heap nel loop critico; Radon falliva su volumi 3D (`grid_dim^3`). | Attivato `hilbert3d_*_tiled_avx2`, buffer quantizzati allocati su `MemoryArena` (`0` heap allocs), supporto Radon slice-by-slice 3D. | Latenza di decodifica ridotta di **8.1x–9.3x** (`291 µs -> 31–36 µs`). |
| `neural_inference_kernels.c` | **Underflow intero unsigned** (`j <= in_features - 8`, `i <= length - 8` $\rightarrow$ `SIZE_MAX` e **SIGSEGV** se `< 8`); `conv1d`/`conv2d` non vettorizzati e con padding solo a destra. | Bounds sicuri `j + 8 <= n`; vettorizzazione completa **AVX2/FMA** di `conv1d` e `conv2d` con **centered padding (`k/2`)** compatibile con PyTorch. | Parità numerica `max_diff < 1e-5` col riferimento scalare e con PyTorch. |
| `constrained_solver.cpp` & `CMakeLists.txt` | Sorgente non collegato in `CMakeLists.txt`; `_mm256_stream_ps` invocato senza verifica di allineamento a 32 byte (rischio **SIGSEGV**) e senza `_mm_sfence()`. | Aggiunto a `nn_engine`, check di allineamento `((uintptr_t)x_out & 31) == 0` + `_mm_sfence()`, e implementata l'intera classe `ConstrainedSolver`. | Streaming sicuro su `MemoryArena` e fallback `_mm256_storeu_ps` su buffer non allineati. |
| `implicit_operators_kernels.c` | `radon2d_pinv_cg_q16_16` accumulava prodotti scalari in `float` perdendo ortogonalità di Krylov (`residuo ~ 0.19`); moltiplicazioni 64-bit ridondanti nel loop interno di Radon. | Accumulatori `double` (`fp64`) + regolarizzazione Tikhonov `1e-6` nel CG; strength reduction DDA `Q16.16` + aggiunta Ram-Lak FBP. | Residuo relativo Radon sceso da `~1e-1` a **`2.42e-05`** (`5.22e-06` su test pinv). |
| `tests/test_milestones.cpp` | `test_hard_constraint_invariance` era uno **stub vuoto**; `test_pocs_convergence` divideva erroneamente per `N` una FWHT già normalizzata e non aveva asserzioni; test benchmark flaky. | Scritti test completi per `ConstrainedSolver` (`mmap` + pesi random `scale=5.0`), POCS, ADMM `v2`, `INT4`/`1-Bit`, `2D-CNN v3` e FBP. | **4/4 suite `ctest` verdi in `1.10 s`**. |

---

## 8. Validazione Sperimentale, Benchmark Applicativi e Analisi Roofline

Tutti i test e i benchmark sono eseguiti automaticamente tramite `ctest --test-dir build --output-on-failure` sul server `hyperuranion-dev` (`Intel Core i5-10210U @ 1.60GHz`, AVX2/FMA/BMI2).

### 8.1 Invarianti Matematici Formali (`MilestoneVerificationSuite`)
- **Biiettività Topologica Bit-a-Bit:** `Unfold(Fold(x)) == x` verificato esattamente bit-a-bit per Morton 2D/3D (Scalar vs BMI2) e Hilbert 2D/3D (Scalar vs L1-LUT vs Tiled `4x4x4` AVX2).
- **Dot-Product Test ($\langle \mathcal{A}x, y \rangle = \langle x, \mathcal{A}^T y \rangle$):**
  - SRHT AVX2: errore relativo **`1.61e-06`**
  - Radon `Q16.16` DDA: errore relativo **`3.60e-09`**
- **Invarianza Hard del Null-Space ($\|\mathcal{A}\hat{x} - y\|_2$):**
  - `ConstrainedSolver` con pesi `mmap`: **`1.19e-06`**
  - `ConstrainedSolver` con pesi casuali estremi (`scale = 5.0`): **`2.42e-06`**
  - `ConstrainedSolver` 2D-CNN (`CNNW v3`): **`9.02e-07`**
  - `ConstrainedSolver` Primal-Dual ADMM 2-ch `[v, u]` (`CNNW v2`): **`8.96e-07`**

### 8.2 Benchmark 1 — Tomografia Statica 2D (`Shepp-Logan 64x64`, Compressione `4.0x`)

| Operatore & Metodo di Ricostruzione | Latenza | PSNR (dB) | SSIM | Vincolo Misura |
| :--- | ---: | ---: | ---: | ---: |
| **SRHT 2D** — Pseudo-Inversa Lineare $\mathcal{A}^\dagger y$ | `9 µs` | `12.49 dB` | `0.1924` | Esatto |
| **SRHT 2D** — `ConstrainedSolver` 2D-CNN (`CNNW v3` + ADMM) | `530 µs` | **`13.78 dB`** | **`0.6290`** | `\|\|Ax-y\|\|_2 = 1.66e-06` |
| **Radon Q16.16** (`16x64`) — **Ram-Lak FBP** (Analitico) | **`255 µs`** | `15.21 dB` | `0.5887` | Analitico |
| **Radon Q16.16** (`16x64`) — **`fp64` CG Pseudo-Inv** | `82.0 ms` | `17.25 dB` | `0.7996` | `rel = 5.22e-06` |
| **Radon Q16.16** (`16x64`) — **`ConstrainedSolver` 2D-CNN (`v3` + ADMM)** | `620.7 ms` | **`20.53 dB`** | **`0.9159`** | `rel = 2.42e-05` |

### 8.3 Benchmark 2 — Sciame di 8 Droni 3D + Fusione Omomorfica + CBF Safety (`16x16x16`, `4.0x`)
Otto droni esplorano un ambiente 3D con pilastri e barriere, comprimendo le mappe locali con Hilbert Tiled AVX2 + SRHT e sommandole via radio ($\sum \mathcal{A} X_i = \mathcal{A}\sum X_i$), con filtro di sicurezza **Control Barrier Function** ($h(x) = 0.20 - x \ge 0$) sul corridoio di volo centrale:

| Scenario Canale Radio | Pacchetti Ricevuti | Errore Omomorfismo | Vincolo $\|\mathcal{A}\hat{x}-y_{\text{sum}}\|_2$ | Violazioni CBF | Latenza Globale (FPS) | Obstacle Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ideale (0% Loss)** | `80 / 80` | **`0.00e+00`** | **`1.41e-06`** | **`0`** | **`1.029 ms` (`972 FPS`)** | **`89.8%`** |
| **Degradato (20% Loss)** | `62 / 80` | **`0.00e+00`** | **`1.38e-06`** | **`0`** | **`0.994 ms` (`1006 FPS`)** | **`90.3%`** |

### 8.4 Benchmark 3 — Profilazione Hardware & Modello Roofline (`bench_roofline`)
Soffitti empirici misurati su singolo core `Intel Core i5-10210U`:
- **Banda DRAM Sostenuta (Stream Triad AVX2 Non-Temporal, `48 MB` > L3):** **`13.76 GB/s`**
- **Picco Calcolo Single-Core AVX2 FMA (8 accumulatori YMM indipendenti):** **`46.67 GFLOP/s`**
- **Ridge Point del Modello Roofline ($I^* = P_{\text{peak}} / B_{\text{DRAM}}$):** **`3.39 FLOP/Byte`**

| Kernel Profilato | Intensità Aritmetica (`FLOP/B`) | Throughput (`GFLOP/s`) | Banda Effettiva (`GB/s`) | Regime Roofline |
| :--- | ---: | ---: | ---: | :--- |
| `stream_copy_avx2` (`1 MB`, L3/NT) | `0.00` | `—` | **`22.38 GB/s`** | *Memory-Bound* |
| `hilbert3d_fold_tiled_avx2` (`32³`) | `0.12` | `0.42` | **`3.38 GB/s`** | *Memory-Bound* |
| `fwht_radix8_avx2` (`64K` float) | `2.12` | **`5.14`** | `2.42 GB/s` | *Memory-Bound* |
| `srht_nullspace_fused_avx2` (`64K`) | `3.00` | **`3.73`** | `1.24 GB/s` | *Memory-Bound* (prossimo a $I^*$) |
| `conv1d_forward_avx2` (`16->16, L=4096`) | `11.93` | **`6.83`** | `0.57 GB/s` | *Compute-Bound* |
| `conv2d_forward_avx2` (`12->12, 64x64`) | `26.65` | **`4.52`** | `0.17 GB/s` | *Compute-Bound* |

---

## 9. Mappa Completa dei File del Repository

| Percorso | Ruolo nel Sistema |
| :--- | :--- |
| `CMakeLists.txt` | Configurazione CMake (`C11`/`C++20`, `-O3 -mavx2 -mfma -mbmi2`), librerie `nn_kernels`, `nn_kernels_shared`, `nn_engine`, eseguibili e 4 suite `CTest`. |
| `include/memory_arena.hpp` | `MemoryArena` allineata a 64 byte, `ArenaScope` RAII in $O(1)$ e `TensorView<T>`. |
| `include/space_filling_kernels.h` & `src/space_filling_kernels.c` | Codici di Morton 2D/3D (Scalar + BMI2) e curve di Hilbert 2D/3D (Scalar + L1 LUT + Tiling `4x4x4` AVX2). |
| `include/implicit_operators_kernels.h` & `src/implicit_operators_kernels.c` | Flip Rademacher XOR AVX2, FWHT Radix-8 L1-blocked, SRHT forward/adjoint, Null-Space Epilogue Fusion, Radon `Q16.16` DDA, CG `fp64`, Ram-Lak FBP e `stream_copy_avx2`. |
| `include/implicit_operators.hpp` | Interfaccia `LinearOperator`, `SRHTOperator`, `RadonOperator`, proiettori `project_linf_box`, `project_1bit_sign`, vincoli `apply_box`, `apply_positivity`, `apply_cbf_safety`, `RangeNullspaceDecoder`. |
| `include/router_kernels.h` & `src/router_kernels.c` | Kernel AVX2 per Autocorrelazione/Hurst, Indice di Gini spettrale (FWT-256) e Tensore di Struttura 2D/3D, più `CompressedPacketHeader` (32B). |
| `include/analytical_router.hpp` | `AnalyticalRouter` (`inspect`, `route`) e serializzazione/deserializzazione pacchetti `HYPR`. |
| `include/adaptive_pipeline.hpp` | Quantizzatori `INT8`, `INT4` packed, `1-Bit CS` packed, solver `apply_pocs`, `apply_admm`, `apply_pocs_linf_box`, `apply_pocs_1bit` ed Encoder/Decoder templated. |
| `include/neural_inference_kernels.h` & `src/neural_inference_kernels.c` | Kernel C AVX2/FMA per `linear_forward_avx2`, `conv1d_forward_avx2`, `conv2d_forward_avx2` e `relu_epilogue_avx2`. |
| `include/constrained_solver.hpp` & `src/constrained_solver.cpp` | Loader zero-copy `mmap` `UnrolledWeights` (`CNNW v1..v4`), concept `LinearOperatorLike` e `ConstrainedSolver` (`solve` dinamico + `solve_static` statico, POCS/ADMM/$\ell_\infty$/1-Bit, 1D/2D). |
| `python/constrained_unrolled_net.py` | Moduli PyTorch `ConstrainedUnrolledNet`, `ADMMUnrolledNet`, `ConstrainedUnrolledNet2D` ed exporter binario `CNNW v1..v4`. |
| `python/train_unrolled.py` | Bridge `ctypes` + `torch.autograd.Function` verso `libnn_kernels_shared.so` e pipeline di training dei 4 modelli in `models/*.bin`. |
| `tests/test_milestones.cpp` | Suite QA formale completa su tutti gli invarianti algebrici, numerici e di memoria (M1–M4 + Snodi 1–5). |
| `benchmarks/01_static_tomography/bench_tomography.cpp` | Benchmark medico/tomografico Shepp-Logan `64x64` (SRHT + Radon FBP/`fp64`-CG + 2D-CNN `v3`). |
| `benchmarks/02_drone_swarm_mapping/bench_drone_swarm.cpp` | Simulatore cinematico 3D a 8 droni con fusione radio omomorfica, ADMM `v2` e corridoio sicuro CBF. |
| `benchmarks/03_roofline_profiler/bench_roofline.cpp` | Profiler empirico di banda DRAM, picco GFLOP/s AVX2 FMA e classificazione Roofline. |
