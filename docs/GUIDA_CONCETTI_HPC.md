# Guida ai Concetti di Basso Livello del Progetto `constrained-geo-compression`

> **Scopo del documento**: spiegare *cosa* è stato costruito, *perché* funziona e *quali concetti hardware, di compilatore, matematici e di machine learning* ci stanno dietro, così puoi capire il progetto a basso livello anche se lo sviluppi in modo agentico.
>
> **Come usarlo con NotebookLM**: carica questo file come fonte. Alla fine trovi un **glossario A–Z** e una lista di **domande guida**, utili per generare un podcast o una spiegazione a livelli (principiante → esperto).

---

## Indice

1. Mappa generale del progetto
2. L'hardware: cosa c'è dentro la CPU su cui girano i calcoli
3. Il compilatore: come il codice C/C++ diventa istruzioni macchina
4. Modelli di prestazione: FLOP, intensità aritmetica, Roofline, Amdahl, Little
5. Tecniche sui kernel: GEMM, register blocking, accumulatori YMM, code
6. Convoluzioni 1D/2D: tiling, unrolling 3×3, fusione della ReLU
7. Funzioni trascendenti in SIMD: `exp`, Softmax, Sigmoid
8. Multithreading con OpenMP
9. Gestione della memoria: MemoryArena, zero allocazioni, mmap
10. Numerica: float32, FMA, parità con PyTorch, BatchNorm folding
11. Auto-tuning con machine learning: Gaussian Process + UCB
12. Il dominio del progetto: compressione geometrica e deep learning vincolato
13. Risultati misurati, letti in modo onesto
14. Limiti noti e prossimi passi
15. Glossario A–Z
16. Domande guida per NotebookLM

---

## 1. Mappa generale del progetto

Il progetto è un **motore C11/C++20 senza dipendenze esterne** che fa due cose collegate:

1. **Comprime** segnali e dati geometrici (immagini, volumi, sensori) prendendo **meno misure** di quanti valori ci sono nel dato originale (*compressed sensing*).
2. **Ricostruisce** il dato originale con una **rete neurale "srotolata"** (*unrolled*), che però rispetta **vincoli matematici rigidi**: la ricostruzione deve essere coerente con le misure ricevute.

In più contiene un **motore d'inferenza** generico per reti MLP/CNN (testato sul tuo classificatore di vini), ottimizzato a livello di istruzioni CPU.

```mermaid
flowchart LR
    A["Segnale originale x"] --> B["Router analitico (Hurst, Gini, Structure Tensor)"]
    B --> C["Curve di Hilbert / Morton (località in memoria)"]
    C --> D["Operatore di misura A (SRHT o Radon)"]
    D --> E["Quantizzazione INT8 / INT4 / 1-bit"]
    E --> F["Pacchetto HYPR (header 32 byte + payload)"]
    F --> G["Decoder: A pseudo-inversa + rete unrolled"]
    G --> H["Proiezione sui vincoli (Range-Nullspace, box, ADMM)"]
    H --> I["Ricostruzione x_hat coerente con le misure"]
```

**Strati software:**

| Strato | Linguaggio | Ruolo | Esempi |
|---|---|---|---|
| Kernel matematici | C11 + intrinsics AVX2 | Calcolo puro, vettoriale, nessuna allocazione | `linear_batch_forward_fused_avx2`, `conv2d_forward_avx2`, `fast_exp_avx2` |
| Motore | C++20 | Astrazioni sicure, gestione memoria, solver | `NeuralNetwork`, `ConstrainedSolver`, `MemoryArena` |
| Addestramento / tuning | Python + PyTorch + ctypes | Allenare le reti, calibrare l'hardware | `train_unrolled.py`, `autotune_hardware.py` |
| Build | CMake | Compilazione, flag CPU, OpenMP | `CMakeLists.txt` |

---

## 2. L'hardware: cosa c'è dentro la CPU

Il server `hyperuranion-dev` monta un **Intel Core i5-10210U** (famiglia *Comet Lake*, microarchitettura derivata da *Skylake*). Tutte le ottimizzazioni sono pensate per questa classe di CPU.

### 2.1 Core, thread e Hyper-Threading

- **4 core fisici, 8 thread logici.** Ogni core fisico ha le sue unità di calcolo; l'**Hyper-Threading** (SMT) fa sembrare ogni core come due CPU, ma i due thread **condividono** le stesse unità di calcolo e le stesse cache L1/L2.
- **Conseguenza pratica**: se un kernel già satura le unità FMA di un core, il secondo hyper-thread non aggiunge potenza, anzi può rubare cache. Per questo l'auto-tuner ha scoperto che **Conv1D va meglio con 4 thread che con 8**.

### 2.2 Pipeline, superscalarità e porte di esecuzione

- Una CPU moderna è **superscalare**: in ogni ciclo di clock può avviare più istruzioni in parallelo, smistandole su diverse **porte di esecuzione** (*execution ports*).
- È anche **out-of-order**: riordina le istruzioni per non restare ferma quando una dipende dal risultato di un'altra.
- Su Skylake/Comet Lake ci sono **2 unità FMA** (sulle porte 0 e 1): **2 istruzioni FMA vettoriali per ciclo**.
- **Latenza vs throughput**:
  - *Latenza* FMA ≈ **4 cicli**: tempo prima che il risultato sia disponibile.
  - *Throughput* = **2 per ciclo**: quante FMA indipendenti posso avviare ogni ciclo.

### 2.3 Registri: GPR, XMM, YMM, ZMM

| Tipo | Larghezza | Quanti (x86-64 con AVX2) | Contenuto tipico |
|---|---|---|---|
| GPR (`rax`, `rbx`, …) | 64 bit | 16 | Interi, puntatori, contatori di loop |
| **XMM** | 128 bit | 16 | 4 float (SSE) |
| **YMM** | **256 bit** | **16** (`ymm0`–`ymm15`) | **8 float32** (AVX/AVX2) |
| ZMM | 512 bit | 32 | 16 float (AVX-512, **non presente** su questa CPU) |

- Un **registro YMM** è una "scatola" da 256 bit che contiene **8 numeri float32 affiancati**. Un'istruzione su YMM lavora su tutti e 8 insieme.
- Esistono **solo 16 registri YMM**: è la risorsa più preziosa. Se un kernel ne usa più di 16, il compilatore deve salvarli temporaneamente in memoria (**register spill**), e la velocità crolla.

### 2.4 SIMD e le estensioni del set di istruzioni

- **SIMD** = *Single Instruction, Multiple Data*: una sola istruzione, tanti dati.
- **SSE** (128 bit) → **AVX** (256 bit, solo float) → **AVX2** (256 bit anche per interi, *gather*, permutazioni).
- **FMA** (*Fused Multiply-Add*): calcola `a*b + c` in **una sola istruzione e con un solo arrotondamento**. Vale **2 FLOP**.
- **BMI2**: istruzioni sui bit, in particolare **`PDEP`/`PEXT`** (deposito/estrazione di bit secondo una maschera), usate per calcolare in un colpo solo gli indici delle **curve di Morton**.

### 2.5 Picco teorico di calcolo

Per un core:

$$\text{FLOP/ciclo} = 2\ \text{unità FMA} \times 8\ \text{float} \times 2\ \text{FLOP} = 32$$

A circa 4,1–4,2 GHz di turbo: $32 \times 4{,}15 \approx 133$ GFLOP/s. È proprio il valore che misura il nostro `bench_roofline` (**132,45 GFLOP/s**).

> In una sessione precedente era stato misurato `46,67 GFLOP/s`: probabilmente la CPU non era in turbo o era occupata da `llama-server`. I benchmark su un laptop da **15 W di TDP** variano parecchio con temperatura e carico.

### 2.6 La gerarchia di memoria

| Livello | Dimensione (i5-10210U) | Latenza indicativa | Condivisa? |
|---|---|---|---|
| Registri | 16 × 32 byte (YMM) | 0 cicli | per core |
| **Cache L1 dati** | 32 KB | ~4–5 cicli | per core (condivisa dai 2 hyper-thread) |
| **Cache L2** | 256 KB | ~12–14 cicli | per core |
| **Cache L3** | 6 MB | ~40–50 cicli | **condivisa da tutti i core** |
| **DRAM** | GB | ~200–300 cicli | tutti |

- **Cache line**: la memoria si muove sempre a blocchi da **64 byte** (16 float). Per questo `MemoryArena` allinea tutto a 64 byte.
- **Banda DRAM misurata**: circa **28 GB/s**. È il "tubo" che porta i dati dalla RAM alla CPU.
- **Prefetcher hardware**: la CPU intuisce gli accessi sequenziali e carica in anticipo le linee successive. Gli accessi lineari (come nei nostri loop) sono quindi molto più veloci di quelli casuali.
- **TLB**: cache delle traduzioni da indirizzo virtuale a fisico. Accessi molto sparsi causano *TLB miss*.

### 2.7 Turbo, TDP e throttling

La frequenza non è fissa: la CPU sale in **turbo** finché la temperatura e il budget di potenza (**TDP 15 W**) lo permettono. Con 8 thread attivi la frequenza per core scende. Per questo il multithreading **non scala mai in modo perfettamente lineare** su un laptop.

---

## 3. Il compilatore: dal C alle istruzioni macchina

### 3.1 Flag di compilazione usati (`CMakeLists.txt`)

| Flag | Effetto |
|---|---|
| `-O3` | Ottimizzazioni aggressive: inlining, unrolling, auto-vettorizzazione |
| `-mavx2` | Permette di generare istruzioni AVX2 a 256 bit |
| `-mfma` | Permette le istruzioni FMA |
| `-mbmi2` | Permette `PDEP`/`PEXT` |
| `-fopenmp` | Attiva le direttive `#pragma omp` e collega la libreria `libgomp` |
| `POSITION_INDEPENDENT_CODE` (`-fPIC`) | Codice rilocabile, necessario per la libreria condivisa `.so` usata da Python |

> **Attenzione alla portabilità**: un binario compilato con `-mavx2` va in crash (`Illegal instruction`) su CPU senza AVX2. Il codice ha comunque percorsi scalari di riserva (`#ifdef __AVX2__ … #else … #endif`) se si compila senza quei flag.

### 3.2 Intrinsics

Gli **intrinsics** sono funzioni C che corrispondono quasi 1:1 a istruzioni assembly:

| Intrinsic | Istruzione | Significato |
|---|---|---|
| `_mm256_loadu_ps(p)` | `vmovups` | Carica 8 float da memoria (anche non allineata) |
| `_mm256_storeu_ps(p, v)` | `vmovups` | Scrive 8 float |
| `_mm256_set1_ps(x)` | `vbroadcastss` | Copia lo stesso scalare in tutte le 8 corsie (**broadcast**) |
| `_mm256_fmadd_ps(a,b,c)` | `vfmadd231ps` | `a*b + c` su 8 corsie |
| `_mm256_max_ps(a,b)` | `vmaxps` | Massimo corsia per corsia (usato per la **ReLU**) |
| `_mm256_hadd_ps(a,b)` | `vhaddps` | Somma orizzontale di coppie adiacenti |
| `_mm256_stream_ps(p,v)` | `vmovntps` | Scrittura **non-temporale** che salta la cache |
| `_mm256_round_ps`, `_mm256_cvtps_epi32`, `_mm256_slli_epi32` | — | Arrotondamento, conversione float→int, shift di bit (usati in `fast_exp_avx2`) |

### 3.3 `restrict` e aliasing

- `float* restrict p` promette al compilatore che **nessun altro puntatore** accede alla stessa memoria.
- Senza questa promessa, il compilatore deve supporre che scrivere in `output` possa modificare `input` (*aliasing*), e non può riordinare o vettorizzare liberamente.
- Per questo `Layer::forward_batch_into` lancia un'eccezione se `inputs` e `outputs` si sovrappongono.

### 3.4 `static inline`, inlining e loop unrolling

- **`static inline`**: chiede al compilatore di copiare il corpo della funzione nel punto di chiamata, eliminando il costo della chiamata. Usato per `hsum256_ps`, `hsum4_256_ps`, `fast_exp_avx2`, `apply_fused_act_scalar`.
- **Loop unrolling**: scrivere esplicitamente più iterazioni in un solo passo del loop (es. `kw = 0, 1, 2` nella convoluzione 3×3). Riduce i salti condizionali e permette di riusare i registri.

### 3.5 Librerie: OBJECT, STATIC, SHARED

- `nn_kernels_obj` (**OBJECT**): i file `.c` vengono compilati **una volta sola**.
- `nn_kernels` (**STATIC**, `.a`): incollata dentro gli eseguibili C++.
- `nn_kernels_shared` (**SHARED**, `.so`): caricata a runtime da Python con `ctypes` (training e auto-tuner).

### 3.6 `extern "C"` e ABI

I kernel sono in C, il motore in C++. `extern "C"` disattiva il *name mangling* del C++ così che il linker trovi i simboli C. Grazie all'**ABI C** stabile, anche Python (`ctypes`) può chiamare le stesse funzioni passando puntatori a array NumPy.

---

## 4. Modelli di prestazione

### 4.1 FLOP e MAC

- **FLOP**: una operazione in virgola mobile (somma o moltiplicazione).
- **MAC** (*multiply-accumulate*): una moltiplicazione più una somma = **2 FLOP** = una FMA scalare.
- La rete Wine `12→88→10→10` fa $12\cdot88 + 88\cdot10 + 10\cdot10 = 2.036$ MAC per vino ≈ **4.072 FLOP**: pochissimo.

### 4.2 Intensità aritmetica

$$I = \frac{\text{FLOP eseguiti}}{\text{Byte spostati da/verso la memoria}}$$

- Misura **quanto lavoro faccio per ogni byte che leggo o scrivo**.
- **Correzione importante**: l'obiettivo **non** è $I = 1$. Serve $I \ge I^*$ (il *ridge point*), altrimenti la CPU resta ferma ad aspettare la RAM.

### 4.3 Il modello Roofline

$$\text{Prestazione massima} = \min\left(P_{\text{picco}},\ I \times B_{\text{DRAM}}\right)$$

```mermaid
xychart-beta
    title "Roofline di hyperuranion-dev (single core, scala indicativa)"
    x-axis "Intensita aritmetica (FLOP/Byte)" [0.5, 1, 2, 4.7, 8, 16, 27]
    y-axis "GFLOP/s" 0 --> 140
    line [14, 28, 56, 132, 132, 132, 132]
```

- **Tetto obliquo** (sinistra): zona **memory-bound**, la velocità dipende dalla banda RAM.
- **Tetto piatto** (destra): zona **compute-bound**, la velocità dipende dalle unità FMA.
- **Ridge point** $I^* = 132{,}45 / 28{,}12 \approx 4{,}71$ FLOP/Byte: il punto in cui RAM e CPU sono in equilibrio.

| Kernel | AI (FLOP/B) | Regime |
|---|---:|---|
| `fwht_radix8_avx2` | 2,12 | Memory-bound |
| `srht_nullspace_fused_avx2` | 3,00 | Memory-bound |
| `conv1d_forward_avx2 (16×16)` | 11,93 | Compute-bound |
| `linear_batch_fused (64×128)` | 16,00 | Compute-bound |
| `conv2d_forward_avx2 (12×12)` | 26,65 | Compute-bound |

> **Nota di lettura**: nella tabella del profiler la colonna `% Ceiling` supera il 100% per Conv1D/Conv2D/GEMM perché il "tetto" è calcolato su **un solo core**, mentre ora quei kernel usano **più core** con OpenMP. Il tetto corretto multi-core sarebbe circa 4× più alto in teoria, ma nella pratica è limitato dal TDP. È una cosa da correggere nel profiler (vedi §14).

### 4.4 Come si alza l'intensità aritmetica

1. **Riuso nei registri** (*register blocking*): ogni valore caricato viene usato per più FMA.
2. **Riuso in cache** (*cache tiling*): si lavora su blocchi che stanno in L1/L2.
3. **Fusione di operatori** (*operator fusion*): non si scrive in RAM un risultato intermedio per poi rileggerlo subito.
4. **Batching**: i pesi di una rete vengono letti una volta e applicati a più campioni.

### 4.5 Legge di Little: perché servono 8 accumulatori

$$\text{operazioni in volo} = \text{latenza} \times \text{throughput} = 4\ \text{cicli} \times 2\ \text{FMA/ciclo} = 8$$

Se tutte le FMA si sommano **nello stesso registro**, ognuna deve aspettare la precedente (4 cicli): uso 1/8 della potenza. Con **8 accumulatori indipendenti** le due unità FMA restano sempre piene. Questo è il motivo profondo per cui i kernel usano **8 accumulatori YMM**.

### 4.6 Legge di Amdahl

$$\text{Speedup} = \frac{1}{(1-p) + p/s}$$

Se ottimizzi solo una parte $p$ del tempo di un fattore $s$, il resto $(1-p)$ diventa il nuovo collo di bottiglia. Esempio concreto: dopo aver accelerato la GEMM, sulla rete Wine il tempo era dominato dai 10 `expf()` della Softmax. Solo vettorizzando anche quelli (§7) si è sbloccato un altro salto.

---

## 5. Tecniche sui kernel: GEMM e register blocking

### 5.1 GEMV e GEMM

- **GEMV** (*matrice × vettore*): un layer `Linear` applicato a **un solo** campione: $y = Wx + b$.
- **GEMM** (*matrice × matrice*): lo stesso layer applicato a un **batch** di campioni: $Y = XW^T + b$.
- **Perché la GEMM è più efficiente**: in GEMV ogni peso $W_{ij}$ viene letto per **una sola** moltiplicazione. In GEMM lo stesso peso viene riusato per **tutti i campioni del batch** che sono nei registri.

### 5.2 Il micro-kernel `4×2` di `linear_batch_forward_fused_avx2`

Il kernel elabora un "mattoncino" di **4 campioni del batch × 2 neuroni di output** alla volta:

```text
              w0 (neurone oc)    w1 (neurone oc+1)
x0 (vino b)      a00                 a01
x1 (vino b+1)    a10                 a11
x2 (vino b+2)    a20                 a21
x3 (vino b+3)    a30                 a31
```

- **8 accumulatori YMM** (`a00`…`a31`): ognuno contiene 8 somme parziali.
- Per ogni gruppo di 8 feature (`k += 8`):
  - carica **2** vettori di pesi (`vw0`, `vw1`) e **4** vettori di input (`vx0`…`vx3`) = **6 load**
  - esegue **8 FMA**
- Rapporto FMA/load = 8/6 ≈ 1,33, contro 1/2 = 0,5 della GEMV semplice: **~2,7× più lavoro per ogni dato caricato**.
- Registri usati: 8 accumulatori + 2 pesi + 1 input alla volta ≈ **11 su 16 YMM** → **nessuno spill**.

### 5.3 Riduzione orizzontale: `hsum256_ps` e `hsum4_256_ps`

Alla fine del loop ogni accumulatore contiene 8 somme parziali da sommare in un unico numero (**riduzione orizzontale**).

- `hsum256_ps`: riduce **un** vettore con ~6 istruzioni (estrai metà alta, somma, shuffle, somma…).
- `hsum4_256_ps` (nuova): riduce **4 vettori insieme** con 3 `vhaddps` + 1 somma, producendo `[Σa0, Σa1, Σa2, Σa3]` in un solo registro XMM. Con 8 accumulatori per mattoncino il risparmio di istruzioni è importante quando `in_features` è piccolo (come 12 nel Wine).

### 5.4 Epilogue fusion (fusione dell'epilogo)

L'**epilogo** è ciò che si fa dopo il prodotto: aggiungere il **bias** e applicare l'**attivazione** (ReLU/LeakyReLU).

- **Senza fusione**: scrivi `Wx` in RAM → rileggi → aggiungi bias → riscrivi → rileggi → ReLU → riscrivi.
- **Con fusione**: bias e attivazione si applicano **nel registro**, prima dell'unica scrittura. Meno traffico di memoria, quindi intensità aritmetica più alta.

Funzione chiave: `apply_fused_act_scalar(v, act, alpha)` con `NNActivationKind` = `NN_ACT_NONE`, `NN_ACT_RELU`, `NN_ACT_LEAKY_RELU`.

### 5.5 Code (tails) e la trappola dell'underflow unsigned

- I vettori vanno a gruppi di 8: se `in_features = 12`, restano 4 elementi (**coda**) da gestire in modo scalare.
- Lo stesso vale per il batch (306 = 76×4 + 2) e per i neuroni dispari.
- **Trappola**: con `size_t n` (senza segno), la condizione `i <= n - 8` è sbagliata se `n < 8`, perché `n - 8` "va sotto zero" e diventa un numero enorme → accesso fuori memoria. La forma corretta, usata ovunque, è **`i + 8 <= n`**.

### 5.6 Coda sovrapposta (overlapping tail)

Nelle convoluzioni, invece di finire la riga con un loop scalare, si ricalcola **l'ultimo blocco di 8 pixel facendolo terminare esattamente a fine riga**, anche se si sovrappone a pixel già calcolati. Il risultato è identico (stessi calcoli) ma vettoriale.

---

## 6. Convoluzioni 1D/2D

### 6.1 Convoluzione diretta con zero-padding

- Ogni pixel di output è la somma pesata di un intorno $K \times K$ dell'input, su tutti i canali di ingresso:

$$y_{oc}(r,c) = b_{oc} + \sum_{ic}\sum_{kh}\sum_{kw} W_{oc,ic,kh,kw}\cdot x_{ic}(r+kh-p,\ c+kw-p)$$

- **Zero-padding centrato** (`pad = K/2`): ai bordi i pixel "fuori immagine" valgono 0. Il codice separa **bordo sinistro**, **zona interna** (vettoriale, senza controlli) e **bordo destro**, per non pagare controlli `if` nel cuore del loop.
- Non usiamo **im2col** (trasformare la convoluzione in una grande GEMM copiando i dati): la convoluzione diretta evita la copia, ideale per immagini medie e pochi canali.

### 6.2 Register tiling `4 OC × 16 pixel`

- Il kernel tiene **4 canali di output × 16 pixel orizzontali** (2 YMM per canale) = **8 accumulatori**.
- Per ogni peso `(ic, kh, kw)`: **2 load** di input + **4 broadcast** di pesi → **8 FMA**.
- Ogni vettore di input viene riusato per **4 canali di output**. L'output viene scritto **una sola volta**, alla fine di tutta la riduzione.

### 6.3 Specializzazione `3×3` (novità)

- Il caso più comune (kernel `3×3`) ha il loop `kw = 0,1,2` **srotolato a mano**: i 3 load `src+0`, `src+1`, `src+2` sono espliciti e gli indirizzi dei pesi sono costanti.
- Effetto: meno istruzioni di controllo, migliore schedulazione delle FMA.

### 6.4 Fusione della ReLU nella convoluzione

- `conv2d_forward_fused_relu_avx2` e `conv1d_forward_fused_relu_avx2` applicano `max(x, 0)` nei registri prima di scrivere.
- In `ConstrainedSolver::eval_block` questo ha sostituito la coppia `conv + relu_epilogue_avx2`: si elimina **un intero passaggio di lettura/scrittura** del buffer nascosto (`H × n` float) per ogni blocco della rete.

### 6.5 Risultato

| Kernel | Prima | Dopo | Speedup |
|---|---:|---:|---:|
| `conv2d_forward_avx2 (12×12, 64×64)` | 48,72 GFLOP/s | **175,87 GFLOP/s** | **3,61×** |
| `conv1d_forward_avx2 (16×16, 4096)` | 81,02 GFLOP/s | **147,34 GFLOP/s** | **1,82×** |

La maggior parte del guadagno arriva da **OpenMP** (più core); una parte dall'unrolling 3×3.

---

## 7. Funzioni trascendenti in SIMD

### 7.1 Il problema

`expf()` della libreria standard (`libm`) è **scalare**: un esponenziale alla volta, con molti controlli. In una Softmax a 10 classi su 306 vini sono 3.060 chiamate lente.

### 7.2 `fast_exp_avx2`: come si calcola `exp` su 8 valori insieme

1. **Riduzione d'intervallo**: si scrive $x = n \ln 2 + r$, con $n$ intero e $|r| \le \ln2/2$. Allora $e^x = 2^n \cdot e^r$.
2. **Cody-Waite**: $\ln 2$ viene diviso in parte "alta" e "bassa" (`ln2_hi`, `ln2_lo`) per calcolare $r$ senza perdere precisione.
3. **Polinomio di Horner**: $e^r$ si approssima con un polinomio di grado 6, valutato con una catena di FMA: $((c_6 r + c_5) r + c_4) r + \dots$
4. **Trucco IEEE-754**: $2^n$ si costruisce **direttamente nei bit** del float: `(n + 127) << 23` mette $n$ nel campo esponente.
5. **Clamping**: input sotto ~−87,3 → risultato 0 (underflow), sopra ~88,4 → limitato per evitare infinito.

Errore relativo intorno a $10^{-7}$, cioè al livello di precisione di un float32.

### 7.3 Softmax numericamente stabile

$$\text{softmax}(z)_i = \frac{e^{z_i - \max(z)}}{\sum_j e^{z_j - \max(z)}}$$

- Sottrarre il massimo evita overflow (gli esponenti diventano tutti ≤ 0).
- Il kernel gestisce i casi speciali: un `NaN` → tutto `NaN`; un solo `+Inf` → one-hot; più `+Inf` → `NaN`.

### 7.4 Sigmoid

$\sigma(x) = 1/(1 + e^{-x})$ ora usa `fast_exp_avx2` su 8 valori, preservando i `NaN` in ingresso con una maschera (`_CMP_UNORD_Q` + `blendv`).

---

## 8. Multithreading con OpenMP

### 8.1 Modello fork-join

```mermaid
flowchart LR
    M["Thread principale"] --> F["Fork: pragma omp parallel for"]
    F --> T1["Thread 1: blocchi 0..k"]
    F --> T2["Thread 2: blocchi k..2k"]
    F --> T3["Thread 3: ..."]
    F --> T4["Thread 4: ..."]
    T1 --> J["Join: barriera implicita"]
    T2 --> J
    T3 --> J
    T4 --> J
    J --> C["Thread principale continua"]
```

### 8.2 Le clausole usate

| Clausola | Significato |
|---|---|
| `parallel for` | Divide le iterazioni del loop tra i thread |
| `schedule(static)` | Divisione in parti uguali decise in anticipo (ideale quando ogni iterazione costa uguale) |
| `collapse(2)` | Unisce due loop annidati (canali × righe) in uno spazio unico più grande, così ci sono abbastanza pezzi per tutti i thread |
| `if(condizione)` | Attiva il parallelismo solo se il lavoro è abbastanza grande |
| `num_threads(nt)` | Numero di thread deciso a runtime (dalla configurazione calibrata) |

### 8.3 Perché serve una soglia minima di lavoro

Svegliare e sincronizzare i thread costa microsecondi. Se il calcolo dura meno, il multithreading **rallenta**. Da qui i parametri `omp_min_work_*` (in MAC).

### 8.4 Correttezza: nessuna race condition

Ogni thread scrive su **righe o canali di output diversi**, mai sullo stesso indirizzo. Gli input sono solo letti. Quindi non servono lock né operazioni atomiche.

### 8.5 Problemi tipici da conoscere

- **False sharing**: due thread scrivono in variabili diverse che stanno nella **stessa cache line da 64 byte** → la linea "rimbalza" tra i core. I nostri blocchi di output sono abbastanza grandi da evitarlo quasi del tutto.
- **Contesa tra hyper-thread**: due thread sullo stesso core si dividono FMA e cache L1/L2.
- **Saturazione della banda**: sui kernel memory-bound, 2–4 thread saturano già il controller di memoria; aggiungerne altri non serve.

### 8.6 `NNHwConfig`: la configurazione regolabile

```c
typedef struct NNHwConfig {
    int    omp_threads_gemm, omp_threads_conv1d, omp_threads_conv2d;   /* <= 0 = default OpenMP */
    size_t omp_min_work_gemm, omp_min_work_conv1d, omp_min_work_conv2d;
} NNHwConfig;
```

Si imposta con `nn_set_hw_config()` e la leggono i kernel ad ogni chiamata. È il "pannello di controllo" che l'auto-tuner regola.

---

## 9. Gestione della memoria

### 9.1 `MemoryArena` (bump allocator)

- Un grande blocco di memoria allocato **una volta sola** all'avvio.
- Allocare = **spostare in avanti un puntatore** (pochi nanosecondi), con allineamento a 64 byte.
- Non si libera un oggetto alla volta: si **riavvolge** il puntatore.

### 9.2 `ArenaScope` (RAII)

- All'inizio dello scope salva la posizione dell'arena; alla fine (distruttore) la ripristina automaticamente.
- **Invariante verificata nei test**: dopo ogni operazione `arena.used() == 0` → nessuna perdita di memoria.

### 9.3 Zero allocazioni sul percorso critico

`predict_into`, `predict_batch_into` e `ConstrainedSolver::solve` non chiamano mai `new`/`malloc`. Vantaggi: latenza prevedibile (nessuna pausa dell'allocatore), nessuna frammentazione, adatto a sistemi real-time (droni, sensori).

### 9.4 Buffer ping-pong

Una rete a più layer usa **due soli buffer** (`buf_a`, `buf_b`) che si scambiano il ruolo di input/output ad ogni layer. Nel batch ognuno è grande `batch × larghezza_massima`.

### 9.5 `mmap` zero-copy e `std::span`

- I pesi delle reti unrolled (`CNNW`) vengono **mappati in memoria** con `mmap`: il sistema operativo carica le pagine del file solo quando servono, senza copiarle.
- `std::span<const float>` è una "vista" (puntatore + lunghezza) su memoria esistente: niente copie, controlli di dimensione possibili.

### 9.6 Scritture non-temporali

`_mm256_stream_ps` scrive direttamente in RAM **senza passare dalla cache**. Utile quando si scrive un grande risultato che non verrà riletto subito, per non "sporcare" la cache. Richiede indirizzo allineato a 32 byte e una `_mm_sfence()` finale per garantire l'ordine delle scritture.

---

## 10. Numerica

### 10.1 float32 e non-associatività

- Un `float32` ha circa **7 cifre decimali** di precisione (epsilon ≈ 1,19·10⁻⁷).
- In virgola mobile $(a+b)+c \ne a+(b+c)$. Sommare in ordine diverso (8 corsie SIMD, 8 accumulatori, thread diversi) dà risultati leggermente diversi.
- Per questo la differenza con PyTorch è ~**10⁻⁶** e non zero: è **rumore di arrotondamento**, non un errore.

### 10.2 FMA e arrotondamento singolo

`a*b + c` con FMA arrotonda **una volta sola**; con moltiplicazione + somma separate arrotonda **due volte**. FMA è più preciso, ma diverso da un'implementazione che non lo usa.

### 10.3 Test di parità

- **Max |p_C++ − p_PyTorch|** su tutte le 3.060 probabilità: deve stare sotto `1e-4` (siamo a ~`1e-6`).
- **Argmax identici**: la decisione finale (classe scelta) deve coincidere per tutti i 306 vini.
- **Confronto con implementazioni scalari di riferimento** (`*_scalar`): ogni kernel AVX2 è testato contro la sua versione "ingenua" ma sicuramente corretta.

### 10.4 BatchNorm folding

In inferenza la BatchNorm è una trasformazione affine fissa: $y = \gamma \frac{z-\mu}{\sqrt{\sigma^2+\epsilon}} + \beta$. Può essere **incorporata** nei pesi e nel bias del layer `Linear` precedente:

$$W' = \frac{\gamma}{\sqrt{\sigma^2+\epsilon}}\,W,\qquad b' = \frac{\gamma}{\sqrt{\sigma^2+\epsilon}}(b-\mu)+\beta$$

Un layer in meno da calcolare, risultato identico. Il formato `NNBW` contiene già i pesi così "piegati".

---

## 11. Auto-tuning con machine learning

### 11.1 L'idea

Ogni macchina ha cache, core e banda diversi: la configurazione ottima (numero di thread, soglie) cambia. Invece di sceglierla a mano, un algoritmo **misura e impara**. È lo stesso principio di **ATLAS** (BLAS auto-tuned), **FFTW** ("wisdom"), **Apache TVM/Ansor** e **Halide auto-scheduler**.

### 11.2 Spazio di ricerca

- Thread: `{1, 2, 3, 4, 6, 8}`
- Soglia minima di lavoro: `{65.536, 131.072, 262.144, 524.288, 1.048.576}` MAC
- 30 combinazioni per kernel; il tuner ne prova solo **12–14**.

### 11.3 Gaussian Process (GP)

- È un modello statistico che, dati alcuni punti misurati, predice per ogni configurazione non provata:
  - una **media** μ (prestazione attesa)
  - una **incertezza** σ (quanto è sicuro)
- **Kernel RBF**: configurazioni "vicine" (es. 4 e 6 thread) hanno prestazioni simili: $k(a,b) = \exp(-\|a-b\|^2 / 2\ell^2)$.
- Le coordinate sono **normalizzate** in [0,1] (thread lineari, soglie in scala logaritmica).

### 11.4 UCB (Upper Confidence Bound)

$$\text{UCB}(x) = \mu(x) + \beta\,\sigma(x)$$

- Sceglie la prossima configurazione da provare bilanciando **sfruttamento** (μ alta: "qui va bene") ed **esplorazione** (σ alta: "qui non so ancora").
- Le prime 3 prove sono distribuite uniformemente (*space-filling*), poi decide il GP.

### 11.5 Metrica: media geometrica

Per la GEMM si misurano 3 forme (piccola tipo Wine, media, grande) e si combina con la **media geometrica**, così nessuna forma domina il punteggio.

### 11.6 Risultati su `hyperuranion-dev`

| Kernel | Default | Calibrato | Guadagno | Configurazione |
|---|---:|---:|---:|---|
| Batched GEMM (media geom.) | 66,37 | **113,17** GFLOP/s | 1,71× | 8 thread, soglia 262.144 |
| Conv1D 16×16×4096 | 137,15 | **175,93** GFLOP/s | 1,28× | **4 thread**, soglia 524.288 |
| Conv2D 12×12×64×64 | 166,49 | **175,60** GFLOP/s | 1,05× | 8 thread, soglia 1.048.576 |

Il profilo è salvato in `models/hw_profile.json`.

---

## 12. Il dominio del progetto (ripasso dei concetti chiave)

| Concetto | In breve |
|---|---|
| **Compressed sensing** | Ricostruire un segnale da meno misure ($m < n$) sfruttando la sua struttura (sparsità, regolarità) |
| **Operatore di misura A** | Matrice (implicita) che produce le misure $y = Ax$ |
| **SRHT** | *Subsampled Randomized Hadamard Transform*: segni casuali (Rademacher) + trasformata di Walsh-Hadamard + sottocampionamento. Costa $O(n \log n)$ e non serve memorizzare la matrice |
| **FWHT radix-8** | Trasformata di Walsh-Hadamard veloce, 3 livelli della "farfalla" per passata, in AVX2 |
| **Rademacher XOR** | Segni ±1 generati da un seme: si applicano invertendo il bit di segno del float con uno XOR, senza moltiplicazioni |
| **Pseudo-inversa A⁺** | La migliore soluzione ai minimi quadrati di $Ax = y$ |
| **Decomposizione Range-Nullspace** | $\hat x = A^+y + (I - A^+A)f_\theta(\cdot)$: la prima parte rispetta esattamente le misure, la rete può modificare solo la parte "invisibile" all'operatore (lo spazio nullo) |
| **Rete unrolled** | Le iterazioni di un algoritmo di ottimizzazione diventano i "layer" di una rete; ogni blocco = CNN piccola + proiezione sui vincoli |
| **POCS** | Proiezioni alternate su insiemi convessi (es. "coerente con le misure" e "valori in [0,1]") |
| **ADMM / Primal-Dual** | Algoritmo con variabile ausiliaria $z$ e moltiplicatori di Lagrange $u$; qui $u$ entra nella rete come **secondo canale** |
| **Radon / tomografia** | Proiezioni lungo raggi (come una TAC); DDA in virgola fissa Q16.16, ricostruzione con CG o FBP (filtro Ram-Lak) |
| **CG** | Gradiente coniugato: risolve sistemi lineari simmetrici definiti positivi in poche iterazioni |
| **Quantizzazione INT8 / INT4 / 1-bit** | Meno bit per misura. Con INT4 il vincolo diventa una "scatola" $\|Ax-y\|_\infty \le \Delta/2$; con 1-bit si conserva solo il segno |
| **Curve di Morton (Z-order) e Hilbert** | Ordinano pixel/voxel in modo che punti vicini nello spazio siano vicini in memoria → migliore uso delle cache. Morton via `PDEP`/`PEXT` |
| **Router analitico** | Sceglie la pipeline di compressione misurando il segnale: **esponente di Hurst** (regolarità), **indice di Gini spettrale** (sparsità), **structure tensor** (direzionalità) |
| **Header HYPR** | 32 byte impacchettati con magic, flag operatori, dimensioni, seme, scala di quantizzazione |
| **Formati pesi** | `NNBW` (MLP come il Wine), `CNNW v1–v4` (reti unrolled 1D/2D, 1 o 2 canali) |
| **Concepts C++20** | `LinearOperatorLike` permette `solve_static<Op>`: dispatch a tempo di compilazione invece di funzioni virtuali |

---

## 13. Risultati misurati, letti in modo onesto

### 13.1 Wine Quality: nostro motore vs PyTorch

| Modalità | PyTorch CPU | Nostro motore | Rapporto |
|---|---:|---:|---:|
| 1 vino alla volta | 41,2 µs | **0,495 µs** | ~83× |
| Batch da 306 | 0,287 µs/vino | **0,171 µs/vino** | ~1,7× |
| Ensemble Net1+Net2 (batch) | — | 0,366 µs/vino | — |
| Accuratezza ensemble | 87,91% | **87,91%** | identica |

**Come interpretarli correttamente:**

- Il confronto **single-sample** misura soprattutto l'**overhead di Python e del dispatcher di PyTorch** (creazione tensori, controlli). Un confronto più equo sarebbe contro **LibTorch C++** o **TorchScript/ONNX Runtime**, che avrebbero overhead molto minore. Il vantaggio reale resta, ma sarebbe più piccolo di 83×.
- Il salto del batch da 0,467 a **0,171 µs/vino** deriva da **due cambiamenti insieme**:
  1. Softmax vettoriale (`fast_exp_avx2`) e `hsum4_256_ps`;
  2. la soglia OpenMP della GEMM è scesa da 524.288 a **262.144** MAC: il primo layer del Wine (306×12×88 ≈ 323.000 MAC) ora viene eseguito **in parallelo** su più thread.
- PyTorch usava **4 thread**; il nostro motore usa il default OpenMP (**8 thread**) sul primo layer.

### 13.2 Benchmark end-to-end compressione → classificazione

La compressione SRHT dei vini riduce l'accuratezza (da 86,27% a 63–75%). È atteso: le 12 feature dei vini sono **dati tabellari non strutturati**, non hanno la regolarità spaziale che il compressed sensing sfrutta. Il test serve a validare la pipeline, non a dire che la compressione sia adatta a questo tipo di dato.

---

## 14. Limiti noti e prossimi passi

1. **`hw_profile.json` non viene ancora caricato automaticamente** dal motore C++: oggi il profilo viene scritto ma per usarlo bisogna chiamare `nn_set_hw_config()`. Serve un loader (es. `nn::load_hw_profile()` all'avvio).
2. **Roofline multi-core**: il profiler confronta kernel multi-thread con un tetto single-core (percentuali > 100%). Va aggiunta la misura del picco e della banda con tutti i thread.
3. **Rumore di misura**: il server condivide la CPU con `llama-server`; per risultati stabili servono più ripetizioni e la mediana.
4. **Confronto equo con PyTorch**: aggiungere un benchmark con LibTorch C++ o ONNX Runtime, e fissare lo stesso numero di thread.
5. **Cache tiling della GEMM**: per layer molto grandi (≥ 1024) servirebbe il *packing* dei pesi in blocchi da L1/L2 (stile **GotoBLAS/BLIS**).
6. **Dispatch a runtime delle istruzioni** (`__builtin_cpu_supports("avx2")`) per distribuire un binario che funzioni anche su CPU senza AVX2.
7. **Parallelismo nel ConstrainedSolver**: oggi i kernel sono paralleli singolarmente; si potrebbero elaborare più blocchi di segnale in parallelo.

---

## 15. Glossario A–Z

- **ABI**: regole binarie con cui funzioni compilate separatamente si chiamano a vicenda.
- **Accumulatore**: registro in cui si sommano progressivamente i prodotti di una riduzione.
- **ADMM**: *Alternating Direction Method of Multipliers*, algoritmo di ottimizzazione vincolata.
- **Aliasing**: due puntatori che indicano la stessa memoria.
- **Allineamento**: indirizzo multiplo di 32/64 byte, richiesto da alcune istruzioni e utile alle cache.
- **Amdahl (legge di)**: lo speedup totale è limitato dalla parte non ottimizzata.
- **Argmax**: indice del valore massimo (la classe scelta).
- **AVX / AVX2**: estensioni SIMD a 256 bit di Intel/AMD.
- **Bandwidth (banda)**: byte al secondo trasferibili tra RAM e CPU.
- **Batching**: elaborare più campioni insieme per riusare i pesi.
- **BatchNorm folding**: incorporare la BatchNorm nei pesi del layer precedente.
- **BMI2**: istruzioni di manipolazione dei bit (`PDEP`, `PEXT`).
- **Broadcast**: copiare uno scalare in tutte le corsie di un vettore.
- **Cache line**: blocco da 64 byte, unità di trasferimento della memoria.
- **Cache thrashing**: dati che si espellono a vicenda dalla cache.
- **Cody-Waite**: tecnica di riduzione d'intervallo con costanti divise in parte alta e bassa.
- **Collapse (OpenMP)**: fusione di loop annidati per distribuire più lavoro tra i thread.
- **Compute-bound**: limitato dalla potenza di calcolo.
- **Epilogue fusion**: applicare bias/attivazione nei registri prima della scrittura.
- **False sharing**: contesa su una cache line condivisa da variabili diverse.
- **FLOP**: operazione in virgola mobile.
- **FMA**: `a*b + c` in una sola istruzione e un solo arrotondamento.
- **Fork-join**: modello di parallelismo con divisione e ricongiungimento dei thread.
- **FWHT**: trasformata veloce di Walsh-Hadamard.
- **Gaussian Process**: modello probabilistico che fornisce media e incertezza delle predizioni.
- **GEMM / GEMV**: prodotto matrice-matrice / matrice-vettore.
- **Horner**: valutazione di un polinomio con moltiplicazioni-somme annidate.
- **Hyper-Threading (SMT)**: due thread logici sullo stesso core fisico.
- **Intensità aritmetica**: FLOP per byte di memoria spostato.
- **Intrinsics**: funzioni C che corrispondono a istruzioni macchina.
- **Latenza**: cicli prima che il risultato di un'istruzione sia disponibile.
- **Little (legge di)**: operazioni in volo = latenza × throughput.
- **Loop unrolling**: ripetere manualmente il corpo del loop per ridurre l'overhead.
- **MAC**: multiply-accumulate (2 FLOP).
- **Memory-bound**: limitato dalla banda di memoria.
- **MemoryArena**: allocatore a puntatore crescente, senza liberazioni singole.
- **mmap**: mappatura di un file nello spazio di memoria del processo.
- **Non-temporal store**: scrittura che salta la cache.
- **OpenMP**: standard per il parallelismo con direttive `#pragma`.
- **Out-of-order**: esecuzione delle istruzioni in ordine diverso da quello del programma.
- **PIC**: codice indipendente dalla posizione, necessario per le librerie condivise.
- **POCS**: proiezioni alternate su insiemi convessi.
- **Prefetcher**: unità che carica in anticipo i dati in cache.
- **Pseudo-inversa**: soluzione ai minimi quadrati di un sistema lineare.
- **RAII**: risorse legate alla vita di un oggetto C++ (acquisite nel costruttore, rilasciate nel distruttore).
- **RBF**: kernel gaussiano di similarità.
- **Register blocking / tiling**: tenere un blocco di risultati nei registri durante tutta la riduzione.
- **Register spill**: salvataggio in memoria di registri per mancanza di spazio.
- **`restrict`**: promessa di non-aliasing al compilatore.
- **Ridge point**: intensità aritmetica a cui RAM e CPU sono in equilibrio.
- **Roofline**: grafico che lega prestazione, intensità aritmetica, banda e picco.
- **Schedule static**: divisione uguale e predeterminata delle iterazioni tra i thread.
- **SIMD**: una istruzione su più dati.
- **Softmax**: trasforma punteggi in probabilità.
- **SRHT**: trasformata di Hadamard randomizzata e sottocampionata.
- **Superscalare**: capace di avviare più istruzioni per ciclo.
- **Tail (coda)**: elementi residui non multipli della larghezza del vettore.
- **TDP**: potenza termica di progetto (15 W per questa CPU).
- **Throughput**: istruzioni completabili per ciclo.
- **TLB**: cache delle traduzioni di indirizzi virtuali.
- **UCB**: criterio che bilancia esplorazione e sfruttamento.
- **Unrolled network**: rete costruita srotolando le iterazioni di un algoritmo.
- **YMM**: registro vettoriale da 256 bit (8 float32).
- **Zero-padding**: valori nulli fuori dai bordi dell'immagine.

---

## 16. Domande guida per NotebookLM

1. Perché un registro YMM da 256 bit permette di fare 8 moltiplicazioni in una sola istruzione?
2. Perché servono proprio 8 accumulatori indipendenti per saturare le unità FMA? (legge di Little)
3. Che differenza c'è tra GEMV e GEMM, e perché il batching rende la GEMM più efficiente?
4. Come funziona il micro-kernel 4×2 e quanti registri usa?
5. Cos'è l'intensità aritmetica e perché l'obiettivo è superare il ridge point, non raggiungere 1?
6. Come si legge un grafico Roofline? Cosa significa memory-bound e compute-bound?
7. Perché la percentuale "% Ceiling" supera il 100% dopo l'introduzione di OpenMP?
8. Cos'è la fusione dell'epilogo e quanto traffico di memoria fa risparmiare?
9. Come si calcola un esponenziale con soli polinomi e manipolazione dei bit IEEE-754?
10. Perché nella Softmax si sottrae il massimo?
11. Perché 4 thread possono essere più veloci di 8 su una CPU con Hyper-Threading?
12. Cosa succede se attivo il multithreading su un calcolo troppo piccolo?
13. Perché i risultati del nostro motore differiscono da PyTorch di circa un milionesimo, e perché non è un errore?
14. Come funziona un Gaussian Process e come UCB decide la prossima configurazione da provare?
15. Cosa sono MemoryArena e ArenaScope, e perché "zero allocazioni" è importante nei sistemi real-time?
16. Cos'è la decomposizione Range-Nullspace e come garantisce che la ricostruzione rispetti le misure?
17. Perché le curve di Hilbert e Morton migliorano l'uso della cache?
18. Quanto è equo il confronto "83× più veloce di PyTorch" e come lo renderemmo più rigoroso?
