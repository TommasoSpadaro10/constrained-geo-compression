#include "implicit_operators_kernels.h"
#if defined(__AVX2__) || defined(__BMI2__)
#include <immintrin.h>
#endif
#include <math.h>
#include <string.h>

/* ==========================================================================
 * 1. RADEMACHER SIGN FLIP ZERO-BRANCH IN IEEE 754
 * Genera 256 bit pseudo-casuali tramite Xorshift vettorizzato su 8 lane da 32-bit,
 * isola il bit 31 con 0x80000000u e applica _mm256_xor_ps in 1 ciclo di clock.
 * ========================================================================== */

static inline void init_xorshift_lanes(uint64_t seed, uint32_t lanes[8]) {
    uint64_t z = seed ^ 0x9E3779B97F4A7C15ULL;
    for (int i = 0; i < 8; ++i) {
        z += 0x9E3779B97F4A7C15ULL;
        uint64_t x = z;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        x = x ^ (x >> 31);
        uint32_t s = (uint32_t)(x & 0xFFFFFFFFu);
        lanes[i] = (s != 0u) ? s : (uint32_t)(0x6D2B79F5u + i);
    }
}

static inline uint32_t xorshift32_step(uint32_t x) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}

void rademacher_flip_scalar(const float* in, float* out, size_t n, uint64_t seed) {
    uint32_t state[8];
    init_xorshift_lanes(seed, state);
    size_t i = 0;
    for (; i + 7 < n; i += 8) {
        for (int k = 0; k < 8; ++k) {
            state[k] = xorshift32_step(state[k]);
            uint32_t sign_mask = state[k] & 0x80000000u;
            uint32_t bits;
            memcpy(&bits, &in[i + (size_t)k], sizeof(uint32_t));
            bits ^= sign_mask;
            memcpy(&out[i + (size_t)k], &bits, sizeof(uint32_t));
        }
    }
    for (; i < n; ++i) {
        int k = (int)(i & 7u);
        state[k] = xorshift32_step(state[k]);
        uint32_t sign_mask = state[k] & 0x80000000u;
        uint32_t bits;
        memcpy(&bits, &in[i], sizeof(uint32_t));
        bits ^= sign_mask;
        memcpy(&out[i], &bits, sizeof(uint32_t));
    }
}

void rademacher_flip_avx2(const float* in, float* out, size_t n, uint64_t seed) {
#ifdef __AVX2__
    uint32_t __attribute__((aligned(32))) state[8];
    init_xorshift_lanes(seed, state);
    __m256i vstate = _mm256_load_si256((const __m256i*)state);
    const __m256i vsign_bit = _mm256_set1_epi32((int)0x80000000u);

    size_t i = 0;
    for (; i + 7 < n; i += 8) {
        /* Xorshift32 vettorizzato in AVX2 */
        vstate = _mm256_xor_si256(vstate, _mm256_slli_epi32(vstate, 13));
        vstate = _mm256_xor_si256(vstate, _mm256_srli_epi32(vstate, 17));
        vstate = _mm256_xor_si256(vstate, _mm256_slli_epi32(vstate, 5));

        __m256 vmask = _mm256_castsi256_ps(_mm256_and_si256(vstate, vsign_bit));
        __m256 vin   = _mm256_loadu_ps(in + i);
        __m256 vout  = _mm256_xor_ps(vin, vmask);
        _mm256_storeu_ps(out + i, vout);
    }
    if (i < n) {
        _mm256_store_si256((__m256i*)state, vstate);
        for (; i < n; ++i) {
            int k = (int)(i & 7u);
            state[k] = xorshift32_step(state[k]);
            uint32_t sign_mask = state[k] & 0x80000000u;
            uint32_t bits;
            memcpy(&bits, &in[i], sizeof(uint32_t));
            bits ^= sign_mask;
            memcpy(&out[i], &bits, sizeof(uint32_t));
        }
    }
#else
    rademacher_flip_scalar(in, out, n, seed);
#endif
}

/* ==========================================================================
 * 2. FAST WALSH-HADAMARD TRANSFORM (FWHT)
 *    - Versione Scalar Reference
 *    - Versione Hardware-Optimized: Radix-8 In-Register AVX2
 *      (_mm256_permute_ps + _mm256_permute2f128_ps) + Cache Blocking in L1 (32KB)
 * ========================================================================== */

void fwht_inplace_scalar(float* data, size_t n) {
    if (n <= 1) return;
    for (size_t len = 1; len < n; len <<= 1) {
        size_t step = len << 1;
        for (size_t i = 0; i < n; i += step) {
            for (size_t j = 0; j < len; ++j) {
                float u = data[i + j];
                float v = data[i + len + j];
                data[i + j]       = u + v;
                data[i + len + j] = u - v;
            }
        }
    }
    float norm = 1.0f / sqrtf((float)n);
    for (size_t i = 0; i < n; ++i) {
        data[i] *= norm;
    }
}

#ifdef __AVX2__
/* Esegue i primi 3 stage della butterfly (len = 1, 2, 4 -> Radix-8)
 * interamente dentro un singolo registro YMM AVX2 usando _mm256_permute_ps
 * e _mm256_permute2f128_ps. */
static inline __m256 fwht_radix8_register_avx2(__m256 x) {
    const __m256 sign_s1 = _mm256_setr_ps(1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f);
    const __m256 sign_s2 = _mm256_setr_ps(1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f);
    const __m256 sign_s3 = _mm256_setr_ps(1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f);

    /* Stage 1 (len = 1): scambia elementi adiacenti (0<->1, 2<->3) */
    __m256 p1 = _mm256_permute_ps(x, _MM_SHUFFLE(2, 3, 0, 1));
    x = _mm256_fmadd_ps(x, sign_s1, p1);

    /* Stage 2 (len = 2): scambia coppie (0,1 <-> 2,3) */
    __m256 p2 = _mm256_permute_ps(x, _MM_SHUFFLE(1, 0, 3, 2));
    x = _mm256_fmadd_ps(x, sign_s2, p2);

    /* Stage 3 (len = 4): scambia metà da 128-bit (0..3 <-> 4..7) */
    __m256 p3 = _mm256_permute2f128_ps(x, x, 0x01);
    x = _mm256_fmadd_ps(x, sign_s3, p3);

    return x;
}
#endif

/* Costante L1 Block Size: 8192 float = 32 KB (entra interamente nella L1 Data Cache) */
#define FWHT_L1_BLOCK_FLOATS 8192u

static void fwht_unnormalized_radix8_avx2(float* data, size_t n) {
    if (n < 8) {
        for (size_t len = 1; len < n; len <<= 1) {
            size_t step = len << 1;
            for (size_t i = 0; i < n; i += step) {
                for (size_t j = 0; j < len; ++j) {
                    float u = data[i + j];
                    float v = data[i + len + j];
                    data[i + j]       = u + v;
                    data[i + len + j] = u - v;
                }
            }
        }
        return;
    }
#ifdef __AVX2__
    const size_t l1_block = (n < FWHT_L1_BLOCK_FLOATS) ? n : FWHT_L1_BLOCK_FLOATS;

    /* Fase 1: Cache-Blocked L1 loop.
     * Ogni blocco da <= 32KB viene caricato una sola volta in L1: eseguiamo
     * i primi 3 stage (Radix-8 in-register) e tutti gli stage fino a l1_block
     * senza mai uscire dalla cache L1! */
    for (size_t b = 0; b < n; b += l1_block) {
        float* blk = data + b;
        for (size_t i = 0; i < l1_block; i += 8) {
            __m256 v = _mm256_loadu_ps(blk + i);
            v = fwht_radix8_register_avx2(v);
            _mm256_storeu_ps(blk + i, v);
        }
        for (size_t len = 8; len < l1_block; len <<= 1) {
            size_t step = len << 1;
            for (size_t i = 0; i < l1_block; i += step) {
                for (size_t j = 0; j < len; j += 8) {
                    __m256 u = _mm256_loadu_ps(blk + i + j);
                    __m256 v = _mm256_loadu_ps(blk + i + len + j);
                    _mm256_storeu_ps(blk + i + j,       _mm256_add_ps(u, v));
                    _mm256_storeu_ps(blk + i + len + j, _mm256_sub_ps(u, v));
                }
            }
        }
    }

    /* Fase 2: Stage esterni oltre 32KB (se n > 8192) */
    for (size_t len = l1_block; len < n; len <<= 1) {
        size_t step = len << 1;
        for (size_t i = 0; i < n; i += step) {
            for (size_t j = 0; j < len; j += 8) {
                __m256 u = _mm256_loadu_ps(data + i + j);
                __m256 v = _mm256_loadu_ps(data + i + len + j);
                _mm256_storeu_ps(data + i + j,       _mm256_add_ps(u, v));
                _mm256_storeu_ps(data + i + len + j, _mm256_sub_ps(u, v));
            }
        }
    }
#else
    for (size_t len = 1; len < n; len <<= 1) {
        size_t step = len << 1;
        for (size_t i = 0; i < n; i += step) {
            for (size_t j = 0; j < len; ++j) {
                float u = data[i + j];
                float v = data[i + len + j];
                data[i + j]       = u + v;
                data[i + len + j] = u - v;
            }
        }
    }
#endif
}

void fwht_inplace_radix8_avx2(float* data, size_t n) {
    if (n <= 1) return;
    fwht_unnormalized_radix8_avx2(data, n);
    float norm = 1.0f / sqrtf((float)n);
#ifdef __AVX2__
    __m256 vnorm = _mm256_set1_ps(norm);
    size_t i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 v = _mm256_loadu_ps(data + i);
        _mm256_storeu_ps(data + i, _mm256_mul_ps(v, vnorm));
    }
    for (; i < n; ++i) {
        data[i] *= norm;
    }
#else
    for (size_t i = 0; i < n; ++i) {
        data[i] *= norm;
    }
#endif
}

/* ==========================================================================
 * 3. PERMUTAZIONE BIIETTIVA DA SEED A 64 BIT & OPERATORE SRHT (A, A^T, A^+)
 * ==========================================================================
 * Permutazione affine dispari su Z_n (n potenza di 2): idx(k) = (a * k + b) & (n - 1)
 * dove a è dispari (quindi coprimo con n -> biiezione esatta su [0..n-1]).
 */
static inline void srht_perm_params(size_t n, uint64_t seed, size_t* mul_odd, size_t* add_offset) {
    uint64_t z = seed ^ 0xD1B54A32D192ED03ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    *mul_odd    = ((size_t)(z | 1ULL)) & (n - 1u);
    *add_offset = ((size_t)(z >> 32)) & (n - 1u);
}

void srht_forward_scalar(const float* x, float* y, size_t n, size_t m, uint64_t seed, float* scratch) {
    rademacher_flip_scalar(x, scratch, n, seed);
    fwht_inplace_scalar(scratch, n);
    size_t a, b;
    srht_perm_params(n, seed, &a, &b);
    size_t mask = n - 1u;
    for (size_t k = 0; k < m; ++k) {
        size_t idx = (a * k + b) & mask;
        y[k] = scratch[idx];
    }
}

void srht_adjoint_scalar(const float* y, float* x, size_t n, size_t m, uint64_t seed, float* scratch) {
    memset(scratch, 0, n * sizeof(float));
    size_t a, b;
    srht_perm_params(n, seed, &a, &b);
    size_t mask = n - 1u;
    for (size_t k = 0; k < m; ++k) {
        size_t idx = (a * k + b) & mask;
        scratch[idx] = y[k];
    }
    fwht_inplace_scalar(scratch, n);
    rademacher_flip_scalar(scratch, x, n, seed);
}

void srht_forward_avx2(const float* x, float* y, size_t n, size_t m, uint64_t seed, float* scratch) {
    rademacher_flip_avx2(x, scratch, n, seed);
    fwht_inplace_radix8_avx2(scratch, n);
    size_t a, b;
    srht_perm_params(n, seed, &a, &b);
    size_t mask = n - 1u;
    for (size_t k = 0; k < m; ++k) {
        size_t idx = (a * k + b) & mask;
        y[k] = scratch[idx];
    }
}

void srht_adjoint_avx2(const float* y, float* x, size_t n, size_t m, uint64_t seed, float* scratch) {
    memset(scratch, 0, n * sizeof(float));
    size_t a, b;
    srht_perm_params(n, seed, &a, &b);
    size_t mask = n - 1u;
    for (size_t k = 0; k < m; ++k) {
        size_t idx = (a * k + b) & mask;
        scratch[idx] = y[k];
    }
    fwht_inplace_radix8_avx2(scratch, n);
    rademacher_flip_avx2(scratch, x, n, seed);
}

/* ==========================================================================
 * 4. EPILOGUE FUSION NEL LAYER DI NULL-SPACE
 *    Formula: x_out = x_range + f_y - A^+(A f_y)
 *    Per SRHT: A f_y = S * H * D * f_y.
 *    A^+(A f_y) = D * H * S^T * S * H * D * f_y.
 *    Nota inoltre che H * H = I (oppure (1/n) H_unnorm * H_unnorm = I).
 *    Quindi non serve nemmeno moltiplicare per 1/sqrt(n) due volte!
 *    E soprattutto, nell'ultimo stadio (epilogo) della farfalla inversa A^+
 *    (dove si eseguono l'ultimo stage di butterfly + normalizzazione 1/n +
 *    flip di Rademacher D), fondiamo direttamente:
 *       x_out = x_range + f_y - D * (1/n) * last_butterfly(scratch)
 *    mentre i dati sono ancora nei registri YMM della CPU, evitando di scrivere
 *    A^+(A f_y) in RAM e rileggerlo!
 * ========================================================================== */

void srht_nullspace_fused_scalar(
    const float* x_range,
    const float* f_y,
    float* x_out,
    size_t n,
    size_t m,
    uint64_t seed,
    float* scratch)
{
    /* 1. Forward A * f_y in scratch (senza buffer intermedi extra) */
    rademacher_flip_scalar(f_y, scratch, n, seed);
    fwht_inplace_scalar(scratch, n);

    /* 2. Maschera in-place nel dominio trasformato: mantieni solo i m campioni
     * misurati da S (equivale a S^T * S). Poiché m <= n, azzeriamo i complementari
     * o salviamo i campioni misurati. */
    size_t a, b;
    srht_perm_params(n, seed, &a, &b);
    size_t mask = n - 1u;

    /* Inverso moltiplicativo di `a` (dispari) modulo 2^64 via Newton-Raphson (5 step) */
    uint64_t a64 = (uint64_t)a | 1ULL;
    uint64_t inv_a = a64;
    inv_a *= 2ULL - a64 * inv_a;
    inv_a *= 2ULL - a64 * inv_a;
    inv_a *= 2ULL - a64 * inv_a;
    inv_a *= 2ULL - a64 * inv_a;
    inv_a *= 2ULL - a64 * inv_a;
    size_t a_inv = (size_t)inv_a & mask;

    for (size_t idx = 0; idx < n; ++idx) {
        size_t k = ((idx - b) * a_inv) & mask;
        if (k >= m) {
            scratch[idx] = 0.0f;
        }
    }

    /* 3. Farfalla inversa H e Epilogo fuso: x_out[i] = x_range[i] + f_y[i] - D(H(scratch))[i] */
    fwht_inplace_scalar(scratch, n);
    rademacher_flip_scalar(scratch, scratch, n, seed);
    for (size_t i = 0; i < n; ++i) {
        x_out[i] = x_range[i] + (f_y[i] - scratch[i]);
    }
}

void srht_nullspace_fused_avx2(
    const float* x_range,
    const float* f_y,
    float* x_out,
    size_t n,
    size_t m,
    uint64_t seed,
    float* scratch)
{
#ifdef __AVX2__
    if (n < 16) {
        srht_nullspace_fused_scalar(x_range, f_y, x_out, n, m, seed, scratch);
        return;
    }

    /* Passo 1: D * f_y + FWHT non normalizzata (risparmiamo la normalizzazione intermedia!) */
    rademacher_flip_avx2(f_y, scratch, n, seed);
    fwht_unnormalized_radix8_avx2(scratch, n);

    /* Passo 2: Proiezione diagonale S^T * S nel dominio di Walsh-Hadamard in O(n) zero-alloc */
    size_t a, b;
    srht_perm_params(n, seed, &a, &b);
    size_t mask = n - 1u;
    uint64_t a64 = (uint64_t)a | 1ULL;
    uint64_t inv_a = a64;
    inv_a *= 2ULL - a64 * inv_a;
    inv_a *= 2ULL - a64 * inv_a;
    inv_a *= 2ULL - a64 * inv_a;
    inv_a *= 2ULL - a64 * inv_a;
    inv_a *= 2ULL - a64 * inv_a;
    size_t a_inv = (size_t)inv_a & mask;

    for (size_t idx = 0; idx < n; ++idx) {
        size_t k = ((idx - b) * a_inv) & mask;
        if (k >= m) {
            scratch[idx] = 0.0f;
        }
    }

    /* Passo 3: Farfalla inversa A^+ fino al PENULTIMO stadio (len < n/2),
     * lasciando l'ULTIMO stadio (len = n/2) per l'Epilogue Fusion nei registri YMM! */
    const size_t half_n = n >> 1;
    const size_t l1_block = (half_n < FWHT_L1_BLOCK_FLOATS) ? half_n : FWHT_L1_BLOCK_FLOATS;

    for (size_t blk_offset = 0; blk_offset < n; blk_offset += l1_block) {
        float* blk = scratch + blk_offset;
        for (size_t i = 0; i < l1_block; i += 8) {
            __m256 v = _mm256_loadu_ps(blk + i);
            v = fwht_radix8_register_avx2(v);
            _mm256_storeu_ps(blk + i, v);
        }
        for (size_t len = 8; len < l1_block; len <<= 1) {
            size_t step = len << 1;
            for (size_t i = 0; i < l1_block; i += step) {
                for (size_t j = 0; j < len; j += 8) {
                    __m256 u = _mm256_loadu_ps(blk + i + j);
                    __m256 v = _mm256_loadu_ps(blk + i + len + j);
                    _mm256_storeu_ps(blk + i + j,       _mm256_add_ps(u, v));
                    _mm256_storeu_ps(blk + i + len + j, _mm256_sub_ps(u, v));
                }
            }
        }
    }
    for (size_t len = l1_block; len < half_n; len <<= 1) {
        size_t step = len << 1;
        for (size_t i = 0; i < n; i += step) {
            for (size_t j = 0; j < len; j += 8) {
                __m256 u = _mm256_loadu_ps(scratch + i + j);
                __m256 v = _mm256_loadu_ps(scratch + i + len + j);
                _mm256_storeu_ps(scratch + i + j,       _mm256_add_ps(u, v));
                _mm256_storeu_ps(scratch + i + len + j, _mm256_sub_ps(u, v));
            }
        }
    }

    /* Passo 4: EPILOGUE FUSION nell'ultimo stadio della farfalla (len = half_n)!
     * Avendo due stati Xorshift indipendenti per la prima metà [0 .. half_n) e
     * la seconda metà [half_n .. n), oppure avanzando lo stato, calcoliamo
     * l'ultimo butterfly (u+v, u-v), la scalatura 1/n, il flip di Rademacher
     * e la combinazione x_range + f_y - proj tutto nei registri YMM senza scrivere
     * A^+(A f_y) in RAM! */
    uint32_t __attribute__((aligned(32))) state_lo[8];
    init_xorshift_lanes(seed, state_lo);
    __m256i vstate_lo = _mm256_load_si256((const __m256i*)state_lo);

    /* Pre-avanza una copia dello stato Xorshift di (half_n / 8) step per la metà alta */
    __m256i vstate_hi = vstate_lo;
    size_t half_steps = half_n >> 3;
    for (size_t s = 0; s < half_steps; ++s) {
        vstate_hi = _mm256_xor_si256(vstate_hi, _mm256_slli_epi32(vstate_hi, 13));
        vstate_hi = _mm256_xor_si256(vstate_hi, _mm256_srli_epi32(vstate_hi, 17));
        vstate_hi = _mm256_xor_si256(vstate_hi, _mm256_slli_epi32(vstate_hi, 5));
    }

    const __m256i vsign_bit = _mm256_set1_epi32((int)0x80000000u);
    const __m256  vinv_n    = _mm256_set1_ps(1.0f / (float)n);

    for (size_t j = 0; j < half_n; j += 8) {
        /* Avanza PRNG per metà bassa e metà alta */
        vstate_lo = _mm256_xor_si256(vstate_lo, _mm256_slli_epi32(vstate_lo, 13));
        vstate_lo = _mm256_xor_si256(vstate_lo, _mm256_srli_epi32(vstate_lo, 17));
        vstate_lo = _mm256_xor_si256(vstate_lo, _mm256_slli_epi32(vstate_lo, 5));

        vstate_hi = _mm256_xor_si256(vstate_hi, _mm256_slli_epi32(vstate_hi, 13));
        vstate_hi = _mm256_xor_si256(vstate_hi, _mm256_srli_epi32(vstate_hi, 17));
        vstate_hi = _mm256_xor_si256(vstate_hi, _mm256_slli_epi32(vstate_hi, 5));

        __m256 mask_lo = _mm256_castsi256_ps(_mm256_and_si256(vstate_lo, vsign_bit));
        __m256 mask_hi = _mm256_castsi256_ps(_mm256_and_si256(vstate_hi, vsign_bit));

        /* Ultimo stage butterfly in-register */
        __m256 u = _mm256_loadu_ps(scratch + j);
        __m256 v = _mm256_loadu_ps(scratch + half_n + j);
        __m256 bf_lo = _mm256_mul_ps(_mm256_add_ps(u, v), vinv_n);
        __m256 bf_hi = _mm256_mul_ps(_mm256_sub_ps(u, v), vinv_n);

        /* Rademacher flip in-register */
        __m256 proj_lo = _mm256_xor_ps(bf_lo, mask_lo);
        __m256 proj_hi = _mm256_xor_ps(bf_hi, mask_hi);

        /* Fusione algebrica finale: x_out = x_range + (f_y - proj) */
        __m256 xr_lo = _mm256_loadu_ps(x_range + j);
        __m256 fy_lo = _mm256_loadu_ps(f_y + j);
        __m256 out_lo = _mm256_add_ps(xr_lo, _mm256_sub_ps(fy_lo, proj_lo));
        _mm256_storeu_ps(x_out + j, out_lo);

        __m256 xr_hi = _mm256_loadu_ps(x_range + half_n + j);
        __m256 fy_hi = _mm256_loadu_ps(f_y + half_n + j);
        __m256 out_hi = _mm256_add_ps(xr_hi, _mm256_sub_ps(fy_hi, proj_hi));
        _mm256_storeu_ps(x_out + half_n + j, out_hi);
    }
#else
    srht_nullspace_fused_scalar(x_range, f_y, x_out, n, m, seed, scratch);
#endif
}

/* ==========================================================================
 * 5. RAY-TRACING FIXED-POINT (Q16.16) PER TRASFORMATA DI RADON DISCRETA
 *    E NON-TEMPORAL STORES
 * ==========================================================================
 * Per garantire l'identità algebrica esatta del Dot-Product Test
 * <A x, y> = <x, A^T y>, sia il forward che l'adjoint percorrono esattamente
 * gli stessi raggi discreti in aritmetica intera Q16.16.
 */

void radon2d_forward_q16_16(
    const float* image,
    float* sinogram,
    size_t img_dim,
    size_t num_angles,
    size_t num_rays,
    const int32_t* cos_q16,
    const int32_t* sin_q16)
{
    if (img_dim == 0 || num_angles == 0 || num_rays == 0) return;

    const int64_t dim64        = (int64_t)img_dim;
    const int64_t rays64       = (int64_t)num_rays;
    const int32_t half_dim_q16 = (int32_t)(dim64 * 32768LL);
    const int32_t dim_i32      = (int32_t)img_dim;
    const int32_t t0_q16       = -half_dim_q16 + 32768;

    for (size_t a = 0; a < num_angles; ++a) {
        const int32_t c = cos_q16[a];
        const int32_t s = sin_q16[a];
        const int64_t step_x_q32 = -((int64_t)s * 65536LL);
        const int64_t step_y_q32 =  ((int64_t)c * 65536LL);

        for (size_t r = 0; r < num_rays; ++r) {
            const int32_t rho_q16 = (int32_t)((((2LL * (int64_t)r + 1LL) * dim64 * 32768LL) / rays64) - (dim64 * 32768LL));
            int64_t x_q32 = ((int64_t)rho_q16 * c) - ((int64_t)t0_q16 * s);
            int64_t y_q32 = ((int64_t)rho_q16 * s) + ((int64_t)t0_q16 * c);
            float acc = 0.0f;

            /* Strength-reduced Q16.16 DDA: solo somme intere e shift >> 16, bit-identical a rho*c - t*s */
            for (size_t step = 0; step < img_dim; ++step) {
                int32_t ix = (int32_t)(((x_q32 >> 16) + (int64_t)half_dim_q16) >> 16);
                int32_t iy = (int32_t)(((y_q32 >> 16) + (int64_t)half_dim_q16) >> 16);
                if ((uint32_t)ix < (uint32_t)dim_i32 && (uint32_t)iy < (uint32_t)dim_i32) {
                    acc += image[(size_t)iy * img_dim + (size_t)ix];
                }
                x_q32 += step_x_q32;
                y_q32 += step_y_q32;
            }
            sinogram[a * num_rays + r] = acc;
        }
    }
}

void radon2d_adjoint_q16_16(
    const float* sinogram,
    float* backproj,
    size_t img_dim,
    size_t num_angles,
    size_t num_rays,
    const int32_t* cos_q16,
    const int32_t* sin_q16)
{
    if (img_dim == 0) return;
    memset(backproj, 0, img_dim * img_dim * sizeof(float));
    if (num_angles == 0 || num_rays == 0) return;

    const int64_t dim64        = (int64_t)img_dim;
    const int64_t rays64       = (int64_t)num_rays;
    const int32_t half_dim_q16 = (int32_t)(dim64 * 32768LL);
    const int32_t dim_i32      = (int32_t)img_dim;
    const int32_t t0_q16       = -half_dim_q16 + 32768;

    for (size_t a = 0; a < num_angles; ++a) {
        const int32_t c = cos_q16[a];
        const int32_t s = sin_q16[a];
        const int64_t step_x_q32 = -((int64_t)s * 65536LL);
        const int64_t step_y_q32 =  ((int64_t)c * 65536LL);

        for (size_t r = 0; r < num_rays; ++r) {
            const float val = sinogram[a * num_rays + r];
            const int32_t rho_q16 = (int32_t)((((2LL * (int64_t)r + 1LL) * dim64 * 32768LL) / rays64) - (dim64 * 32768LL));
            int64_t x_q32 = ((int64_t)rho_q16 * c) - ((int64_t)t0_q16 * s);
            int64_t y_q32 = ((int64_t)rho_q16 * s) + ((int64_t)t0_q16 * c);

            for (size_t step = 0; step < img_dim; ++step) {
                int32_t ix = (int32_t)(((x_q32 >> 16) + (int64_t)half_dim_q16) >> 16);
                int32_t iy = (int32_t)(((y_q32 >> 16) + (int64_t)half_dim_q16) >> 16);
                if ((uint32_t)ix < (uint32_t)dim_i32 && (uint32_t)iy < (uint32_t)dim_i32) {
                    backproj[(size_t)iy * img_dim + (size_t)ix] += val;
                }
                x_q32 += step_x_q32;
                y_q32 += step_y_q32;
            }
        }
    }
}

void radon2d_pinv_cg_q16_16(
    const float* sinogram,
    float* x_pinv,
    size_t img_dim,
    size_t num_angles,
    size_t num_rays,
    const int32_t* cos_q16,
    const int32_t* sin_q16,
    size_t max_iters,
    float* scratch_arena)
{
    const size_t M = num_angles * num_rays;
    const size_t N = img_dim * img_dim;
    if (N == 0) return;

    memset(x_pinv, 0, N * sizeof(float));
    if (M == 0 || max_iters == 0) return;

    /* Primal Paige-Saunders CGLS solving min_x ||A x - y||_2^2 + eps_reg ||x||_2^2:
     * Annihilates inconsistent y_perp in ker(A^T) immediately at r_0 = A^T y and
     * accumulates inner products in fp64 without premature float32 casts. */
    float* s = scratch_arena;
    float* q = s + M;
    float* r = q + M;
    float* p = r + N;

    memcpy(s, sinogram, M * sizeof(float));
    radon2d_adjoint_q16_16(s, r, img_dim, num_angles, num_rays, cos_q16, sin_q16);
    memcpy(p, r, N * sizeof(float));

    double gamma_0 = 0.0;
    for (size_t j = 0; j < N; ++j) {
        gamma_0 += (double)r[j] * (double)r[j];
    }
    if (gamma_0 <= 1e-30) return;

    const double eps_reg   = 1e-7;
    const double tol_gamma = 1e-12 * gamma_0;
    double gamma = gamma_0;

    for (size_t it = 0; it < max_iters && gamma > tol_gamma; ++it) {
        radon2d_forward_q16_16(p, q, img_dim, num_angles, num_rays, cos_q16, sin_q16);

        double q_norm2 = 0.0;
        for (size_t i = 0; i < M; ++i) {
            q_norm2 += (double)q[i] * (double)q[i];
        }
        double p_norm2 = 0.0;
        for (size_t j = 0; j < N; ++j) {
            p_norm2 += (double)p[j] * (double)p[j];
        }

        const double xi = q_norm2 + eps_reg * p_norm2;
        if (xi <= 1e-30) break;

        const double alpha   = gamma / xi;
        const float  alpha_f = (float)alpha;

        for (size_t j = 0; j < N; ++j) {
            x_pinv[j] += alpha_f * p[j];
        }
        for (size_t i = 0; i < M; ++i) {
            s[i] -= alpha_f * q[i];
        }

        radon2d_adjoint_q16_16(s, r, img_dim, num_angles, num_rays, cos_q16, sin_q16);

        double gamma_new = 0.0;
        for (size_t j = 0; j < N; ++j) {
            float rj = (float)((double)r[j] - eps_reg * (double)x_pinv[j]);
            r[j] = rj;
            gamma_new += (double)rj * (double)rj;
        }
        if (gamma_new <= tol_gamma) break;

        const double beta   = gamma_new / gamma;
        const float  beta_f = (float)beta;
        for (size_t j = 0; j < N; ++j) {
            p[j] = r[j] + beta_f * p[j];
        }
        gamma = gamma_new;
    }
}

/* Filtered Back-Projection (FBP) con filtro analitico di Shepp-Logan / Ram-Lak finestrato sinc 1D:
 *   h[k] = -2 / (pi^2 * (4 * k^2 - 1)) per ogni intero k (h[0] = 2/pi^2, serie telescopica a somma zero)
 * seguito da retro-proiezione Q16.16 con quadratura esatta (pi / num_angles) * (img_dim / num_rays). */
void radon2d_fbp_q16_16(
    const float* sinogram,
    float* x_fbp,
    size_t img_dim,
    size_t num_angles,
    size_t num_rays,
    const int32_t* cos_q16,
    const int32_t* sin_q16,
    float* scratch_arena)
{
    if (img_dim == 0) return;
    if (num_angles == 0 || num_rays == 0) {
        memset(x_fbp, 0, img_dim * img_dim * sizeof(float));
        return;
    }

    float* filtered = scratch_arena;
    const double two_over_pi2 = 2.0 / (3.14159265358979323846 * 3.14159265358979323846);
    const float norm_scale = (float)((3.14159265358979323846 / (double)num_angles) * ((double)img_dim / (double)num_rays));

    for (size_t a = 0; a < num_angles; ++a) {
        const float* row_in = sinogram + a * num_rays;
        float* row_out = filtered + a * num_rays;
        for (size_t r = 0; r < num_rays; ++r) {
            double acc = 0.0;
            for (size_t rp = 0; rp < num_rays; ++rp) {
                int64_t k = (int64_t)r - (int64_t)rp;
                double denom = (double)(4LL * k * k - 1LL);
                acc -= (double)row_in[rp] * (two_over_pi2 / denom);
            }
            row_out[r] = (float)(acc * (double)norm_scale);
        }
    }

    radon2d_adjoint_q16_16(filtered, x_fbp, img_dim, num_angles, num_rays, cos_q16, sin_q16);
}

void stream_copy_avx2(const float* src, float* dst, size_t n) {
#ifdef __AVX2__
    /* Non-temporal streaming store (_mm256_stream_ps) richiede dst allineato a 32 byte */
    if (((uintptr_t)dst & 31u) == 0u) {
        size_t i = 0;
        for (; i + 7 < n; i += 8) {
            __m256 v = _mm256_loadu_ps(src + i);
            _mm256_stream_ps(dst + i, v);
        }
        _mm_sfence();
        for (; i < n; ++i) {
            dst[i] = src[i];
        }
        return;
    }
#endif
    memcpy(dst, src, n * sizeof(float));
}

/* ==========================================================================
 * 5. SEPARABLE ORTHONORMAL 3D-DCT-II (16x16x16 = 4096) — DUAL SCALAR + AVX2
 * ========================================================================== */

static float g_dct16_fwd[16][16];
static float g_dct16_inv[16][16];
static uint16_t g_dct3d_mode_order[4096];
static int g_dct16_initialized = 0;

static void init_dct16_tables(void) {
    if (g_dct16_initialized) return;
    const double pi = 3.14159265358979323846;
    const double s_norm = sqrt(2.0 / 16.0);
    const double s_dc   = sqrt(1.0 / 16.0);
    for (int k = 0; k < 16; ++k) {
        const double scale = (k == 0) ? s_dc : s_norm;
        for (int i = 0; i < 16; ++i) {
            float v = (float)(scale * cos(pi * ((double)i + 0.5) * (double)k / 16.0));
            g_dct16_fwd[k][i] = v;
            g_dct16_inv[i][k] = v;
        }
    }

    /* Deterministic 3D frequency ordering sorted by (r2, l1, kz, ky, kx) */
    uint32_t keys[4096];
    uint16_t idxs[4096];
    for (uint32_t kz = 0; kz < 16; ++kz) {
        for (uint32_t ky = 0; ky < 16; ++ky) {
            for (uint32_t kx = 0; kx < 16; ++kx) {
                uint32_t id = (kz << 8) | (ky << 4) | kx;
                uint32_t r2 = kz * kz + ky * ky + kx * kx;
                uint32_t l1 = kz + ky + kx;
                keys[id] = (r2 << 18) | (l1 << 12) | id;
                idxs[id] = (uint16_t)id;
            }
        }
    }
    /* Simple in-place shell sort (4096 elements, runs once in < 0.1 ms) */
    for (size_t gap = 2048; gap > 0; gap >>= 1) {
        for (size_t i = gap; i < 4096; ++i) {
            uint32_t tk = keys[i];
            uint16_t ti = idxs[i];
            size_t j = i;
            while (j >= gap && keys[j - gap] > tk) {
                keys[j] = keys[j - gap];
                idxs[j] = idxs[j - gap];
                j -= gap;
            }
            keys[j] = tk;
            idxs[j] = ti;
        }
    }
    memcpy(g_dct3d_mode_order, idxs, sizeof(g_dct3d_mode_order));
    g_dct16_initialized = 1;
}

void dct3d_16_get_mode_order(uint16_t* out_order_4096) {
    init_dct16_tables();
    if (out_order_4096) {
        memcpy(out_order_4096, g_dct3d_mode_order, 4096 * sizeof(uint16_t));
    }
}

static void dct3d_16_exec_scalar(const float* in, float* out, float* scratch, const float M[16][16]) {
    /* Stage 1: Z axis -> scratch */
    for (size_t y = 0; y < 16; ++y) {
        for (size_t kz = 0; kz < 16; ++kz) {
            float* dst = scratch + (kz * 16 + y) * 16;
            for (size_t x = 0; x < 16; ++x) {
                float acc = 0.0f;
                for (size_t z = 0; z < 16; ++z) {
                    acc += M[kz][z] * in[(z * 16 + y) * 16 + x];
                }
                dst[x] = acc;
            }
        }
    }
    /* Stage 2: Y axis -> out */
    for (size_t kz = 0; kz < 16; ++kz) {
        for (size_t ky = 0; ky < 16; ++ky) {
            float* dst = out + (kz * 16 + ky) * 16;
            for (size_t x = 0; x < 16; ++x) {
                float acc = 0.0f;
                for (size_t y = 0; y < 16; ++y) {
                    acc += M[ky][y] * scratch[(kz * 16 + y) * 16 + x];
                }
                dst[x] = acc;
            }
        }
    }
    /* Stage 3: X axis in-place per 16-float row */
    for (size_t row = 0; row < 256; ++row) {
        float* ptr = out + row * 16;
        float tmp_row[16];
        for (size_t kx = 0; kx < 16; ++kx) {
            float acc = 0.0f;
            for (size_t x = 0; x < 16; ++x) {
                acc += M[kx][x] * ptr[x];
            }
            tmp_row[kx] = acc;
        }
        memcpy(ptr, tmp_row, 16 * sizeof(float));
    }
}

void dct3d_16_forward_scalar(const float* in, float* out, float* scratch) {
    init_dct16_tables();
    dct3d_16_exec_scalar(in, out, scratch, g_dct16_fwd);
}

void dct3d_16_inverse_scalar(const float* in, float* out, float* scratch) {
    init_dct16_tables();
    dct3d_16_exec_scalar(in, out, scratch, g_dct16_inv);
}

static void dct3d_16_exec_avx2(
    const float* in,
    float* out,
    float* scratch,
    const float M[16][16],
    const float MT[16][16])
{
#ifdef __AVX2__
    /* Stage 1: Z axis -> scratch (4 kz rows tiled x 2 YMM vectors = 8 YMM accumulators) */
    for (size_t y = 0; y < 16; ++y) {
        for (size_t kz = 0; kz < 16; kz += 4) {
            __m256 a0_lo = _mm256_setzero_ps(), a0_hi = _mm256_setzero_ps();
            __m256 a1_lo = _mm256_setzero_ps(), a1_hi = _mm256_setzero_ps();
            __m256 a2_lo = _mm256_setzero_ps(), a2_hi = _mm256_setzero_ps();
            __m256 a3_lo = _mm256_setzero_ps(), a3_hi = _mm256_setzero_ps();
            for (size_t z = 0; z < 16; ++z) {
                const float* src = in + (z * 16 + y) * 16;
                __m256 v_lo = _mm256_loadu_ps(src);
                __m256 v_hi = _mm256_loadu_ps(src + 8);
                __m256 w;
                w = _mm256_set1_ps(M[kz + 0][z]); a0_lo = _mm256_fmadd_ps(w, v_lo, a0_lo); a0_hi = _mm256_fmadd_ps(w, v_hi, a0_hi);
                w = _mm256_set1_ps(M[kz + 1][z]); a1_lo = _mm256_fmadd_ps(w, v_lo, a1_lo); a1_hi = _mm256_fmadd_ps(w, v_hi, a1_hi);
                w = _mm256_set1_ps(M[kz + 2][z]); a2_lo = _mm256_fmadd_ps(w, v_lo, a2_lo); a2_hi = _mm256_fmadd_ps(w, v_hi, a2_hi);
                w = _mm256_set1_ps(M[kz + 3][z]); a3_lo = _mm256_fmadd_ps(w, v_lo, a3_lo); a3_hi = _mm256_fmadd_ps(w, v_hi, a3_hi);
            }
            _mm256_storeu_ps(scratch + ((kz + 0) * 16 + y) * 16, a0_lo);
            _mm256_storeu_ps(scratch + ((kz + 0) * 16 + y) * 16 + 8, a0_hi);
            _mm256_storeu_ps(scratch + ((kz + 1) * 16 + y) * 16, a1_lo);
            _mm256_storeu_ps(scratch + ((kz + 1) * 16 + y) * 16 + 8, a1_hi);
            _mm256_storeu_ps(scratch + ((kz + 2) * 16 + y) * 16, a2_lo);
            _mm256_storeu_ps(scratch + ((kz + 2) * 16 + y) * 16 + 8, a2_hi);
            _mm256_storeu_ps(scratch + ((kz + 3) * 16 + y) * 16, a3_lo);
            _mm256_storeu_ps(scratch + ((kz + 3) * 16 + y) * 16 + 8, a3_hi);
        }
    }
    /* Stage 2: Y axis -> out (4 ky rows tiled x 2 YMM vectors) */
    for (size_t kz = 0; kz < 16; ++kz) {
        const float* slab_in = scratch + kz * 256;
        float* slab_out = out + kz * 256;
        for (size_t ky = 0; ky < 16; ky += 4) {
            __m256 a0_lo = _mm256_setzero_ps(), a0_hi = _mm256_setzero_ps();
            __m256 a1_lo = _mm256_setzero_ps(), a1_hi = _mm256_setzero_ps();
            __m256 a2_lo = _mm256_setzero_ps(), a2_hi = _mm256_setzero_ps();
            __m256 a3_lo = _mm256_setzero_ps(), a3_hi = _mm256_setzero_ps();
            for (size_t y = 0; y < 16; ++y) {
                const float* src = slab_in + y * 16;
                __m256 v_lo = _mm256_loadu_ps(src);
                __m256 v_hi = _mm256_loadu_ps(src + 8);
                __m256 w;
                w = _mm256_set1_ps(M[ky + 0][y]); a0_lo = _mm256_fmadd_ps(w, v_lo, a0_lo); a0_hi = _mm256_fmadd_ps(w, v_hi, a0_hi);
                w = _mm256_set1_ps(M[ky + 1][y]); a1_lo = _mm256_fmadd_ps(w, v_lo, a1_lo); a1_hi = _mm256_fmadd_ps(w, v_hi, a1_hi);
                w = _mm256_set1_ps(M[ky + 2][y]); a2_lo = _mm256_fmadd_ps(w, v_lo, a2_lo); a2_hi = _mm256_fmadd_ps(w, v_hi, a2_hi);
                w = _mm256_set1_ps(M[ky + 3][y]); a3_lo = _mm256_fmadd_ps(w, v_lo, a3_lo); a3_hi = _mm256_fmadd_ps(w, v_hi, a3_hi);
            }
            _mm256_storeu_ps(slab_out + (ky + 0) * 16, a0_lo);
            _mm256_storeu_ps(slab_out + (ky + 0) * 16 + 8, a0_hi);
            _mm256_storeu_ps(slab_out + (ky + 1) * 16, a1_lo);
            _mm256_storeu_ps(slab_out + (ky + 1) * 16 + 8, a1_hi);
            _mm256_storeu_ps(slab_out + (ky + 2) * 16, a2_lo);
            _mm256_storeu_ps(slab_out + (ky + 2) * 16 + 8, a2_hi);
            _mm256_storeu_ps(slab_out + (ky + 3) * 16, a3_lo);
            _mm256_storeu_ps(slab_out + (ky + 3) * 16 + 8, a3_hi);
        }
    }
    /* Stage 3: X axis in-place (4 rows tiled x 2 YMM vectors via MT[x][kx] = M[kx][x], zero vhaddps / zero stack stalls!) */
    for (size_t row = 0; row < 256; row += 4) {
        float* p0 = out + (row + 0) * 16;
        float* p1 = out + (row + 1) * 16;
        float* p2 = out + (row + 2) * 16;
        float* p3 = out + (row + 3) * 16;
        __m256 a0_lo = _mm256_setzero_ps(), a0_hi = _mm256_setzero_ps();
        __m256 a1_lo = _mm256_setzero_ps(), a1_hi = _mm256_setzero_ps();
        __m256 a2_lo = _mm256_setzero_ps(), a2_hi = _mm256_setzero_ps();
        __m256 a3_lo = _mm256_setzero_ps(), a3_hi = _mm256_setzero_ps();
        for (size_t x = 0; x < 16; ++x) {
            __m256 m_lo = _mm256_loadu_ps(MT[x]);
            __m256 m_hi = _mm256_loadu_ps(MT[x] + 8);
            __m256 v0 = _mm256_set1_ps(p0[x]); a0_lo = _mm256_fmadd_ps(v0, m_lo, a0_lo); a0_hi = _mm256_fmadd_ps(v0, m_hi, a0_hi);
            __m256 v1 = _mm256_set1_ps(p1[x]); a1_lo = _mm256_fmadd_ps(v1, m_lo, a1_lo); a1_hi = _mm256_fmadd_ps(v1, m_hi, a1_hi);
            __m256 v2 = _mm256_set1_ps(p2[x]); a2_lo = _mm256_fmadd_ps(v2, m_lo, a2_lo); a2_hi = _mm256_fmadd_ps(v2, m_hi, a2_hi);
            __m256 v3 = _mm256_set1_ps(p3[x]); a3_lo = _mm256_fmadd_ps(v3, m_lo, a3_lo); a3_hi = _mm256_fmadd_ps(v3, m_hi, a3_hi);
        }
        _mm256_storeu_ps(p0, a0_lo); _mm256_storeu_ps(p0 + 8, a0_hi);
        _mm256_storeu_ps(p1, a1_lo); _mm256_storeu_ps(p1 + 8, a1_hi);
        _mm256_storeu_ps(p2, a2_lo); _mm256_storeu_ps(p2 + 8, a2_hi);
        _mm256_storeu_ps(p3, a3_lo); _mm256_storeu_ps(p3 + 8, a3_hi);
    }
#else
    (void)MT;
    dct3d_16_exec_scalar(in, out, scratch, M);
#endif
}

void dct3d_16_forward_avx2(const float* in, float* out, float* scratch) {
    init_dct16_tables();
    dct3d_16_exec_avx2(in, out, scratch, g_dct16_fwd, g_dct16_inv);
}

void dct3d_16_inverse_avx2(const float* in, float* out, float* scratch) {
    init_dct16_tables();
    dct3d_16_exec_avx2(in, out, scratch, g_dct16_inv, g_dct16_fwd);
}

void dct3d_16_subsampled_forward_avx2(
    const float* in_3d,
    float* y_out,
    const uint16_t* mode_indices,
    size_t m,
    float* scratch)
{
    /* scratch needs >= 8192 floats: [0..4095] full spectrum, [4096..8191] stage scratch */
    float* spec = scratch;
    float* tmp  = scratch + 4096;
    dct3d_16_forward_avx2(in_3d, spec, tmp);
    for (size_t i = 0; i < m; ++i) {
        y_out[i] = spec[mode_indices[i]];
    }
}

void dct3d_16_subsampled_adjoint_avx2(
    const float* y_in,
    float* out_3d,
    const uint16_t* mode_indices,
    size_t m,
    float* scratch)
{
    /* scratch needs >= 8192 floats: [0..4095] sparse spectrum, [4096..8191] stage scratch */
    float* spec = scratch;
    float* tmp  = scratch + 4096;
    memset(spec, 0, 4096 * sizeof(float));
    for (size_t i = 0; i < m; ++i) {
        spec[mode_indices[i]] = y_in[i];
    }
    dct3d_16_inverse_avx2(spec, out_3d, tmp);
}

void dct3d_16_nullspace_compose_scalar(
    const float* x_range,
    const float* f_y,
    float* x_out,
    const uint16_t* mode_indices,
    size_t m,
    float* scratch)
{
    float* spec = scratch;
    float* tmp  = scratch + 4096;
    dct3d_16_forward_scalar(f_y, spec, tmp);
    for (size_t i = 0; i < m; ++i) {
        spec[mode_indices[i]] = 0.0f;
    }
    dct3d_16_inverse_scalar(spec, x_out, tmp);
    for (size_t i = 0; i < 4096u; ++i) {
        x_out[i] += x_range[i];
    }
}

void dct3d_16_nullspace_compose_avx2(
    const float* x_range,
    const float* f_y,
    float* x_out,
    const uint16_t* mode_indices,
    size_t m,
    float* scratch)
{
#ifdef __AVX2__
    float* spec = scratch;
    float* tmp  = scratch + 4096;
    dct3d_16_forward_avx2(f_y, spec, tmp);
    for (size_t i = 0; i < m; ++i) {
        spec[mode_indices[i]] = 0.0f;
    }
    dct3d_16_inverse_avx2(spec, x_out, tmp);
    size_t i = 0;
    for (; i + 8 <= 4096u; i += 8) {
        __m256 vo = _mm256_loadu_ps(x_out + i);
        __m256 vr = _mm256_loadu_ps(x_range + i);
        _mm256_storeu_ps(x_out + i, _mm256_add_ps(vo, vr));
    }
    for (; i < 4096u; ++i) {
        x_out[i] += x_range[i];
    }
#else
    dct3d_16_nullspace_compose_scalar(x_range, f_y, x_out, mode_indices, m, scratch);
#endif
}

/* ==========================================================================
 * Unitary Orthonormal 2D Complex FFT & Subsampled MRI k-Space Kernels
 * Dual Implementation: Scalar Reference + 8-Column Vectorized AVX2/FMA
 * ========================================================================== */

#define CGC_FFT_MAX_DIM 1024u

static inline int cgc_is_pow2_fft(size_t n) {
    return (n >= 2u) && (n <= CGC_FFT_MAX_DIM) && ((n & (n - 1u)) == 0u);
}

static inline uint32_t cgc_log2_pow2(size_t n) {
    uint32_t b = 0u;
    while ((size_t)(1u << b) < n) ++b;
    return b;
}

static void cgc_build_fft_tables(size_t n, float sign, uint16_t* bitrev, float* tw_re, float* tw_im) {
    const uint32_t bits = cgc_log2_pow2(n);
    for (size_t i = 0; i < n; ++i) {
        size_t x = i;
        size_t r = 0u;
        for (uint32_t b = 0u; b < bits; ++b) {
            r = (r << 1u) | (x & 1u);
            x >>= 1u;
        }
        bitrev[i] = (uint16_t)r;
    }
    const size_t half_n = n >> 1u;
    const double base = (double)sign * (2.0 * 3.1415926535897932384626433832795) / (double)n;
    for (size_t q = 0; q < half_n; ++q) {
        const double ang = base * (double)q;
        tw_re[q] = (float)cos(ang);
        tw_im[q] = (float)sin(ang);
    }
}

static void cgc_transpose_2d_scalar(const float* src, float* dst, size_t rows, size_t cols) {
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
}

static void fft2d_complex_exec_scalar(
    const float* in_re,
    const float* in_im,
    float* out_re,
    float* out_im,
    size_t height,
    size_t width,
    float sign,
    float* scratch)
{
    if (!cgc_is_pow2_fft(height) || !cgc_is_pow2_fft(width)) return;

    const size_t total = height * width;
    float* buf_re = scratch;
    float* buf_im = scratch + total;

    uint16_t bitrev[CGC_FFT_MAX_DIM];
    float tw_re[CGC_FFT_MAX_DIM / 2u];
    float tw_im[CGC_FFT_MAX_DIM / 2u];

    /* Pass 1: 1D FFT along Y (length = height) for each of `width` columns */
    cgc_build_fft_tables(height, sign, bitrev, tw_re, tw_im);
    const float scale_y = 1.0f / sqrtf((float)height);
    for (size_t y = 0; y < height; ++y) {
        const size_t sy = bitrev[y];
        memcpy(buf_re + y * width, in_re + sy * width, width * sizeof(float));
        memcpy(buf_im + y * width, in_im + sy * width, width * sizeof(float));
    }
    for (size_t half = 1u; half < height; half <<= 1u) {
        const size_t len = half << 1u;
        const size_t stride = (height >> 1u) / half;
        for (size_t base = 0; base < height; base += len) {
            for (size_t j = 0; j < half; ++j) {
                const float wr = tw_re[j * stride];
                const float wi = tw_im[j * stride];
                float* ur = buf_re + (base + j) * width;
                float* ui = buf_im + (base + j) * width;
                float* vr = buf_re + (base + j + half) * width;
                float* vi = buf_im + (base + j + half) * width;
                for (size_t x = 0; x < width; ++x) {
                    const float br = vr[x];
                    const float bi = vi[x];
                    const float tr = wr * br - wi * bi;
                    const float ti = wr * bi + wi * br;
                    const float ar = ur[x];
                    const float ai = ui[x];
                    ur[x] = ar + tr;
                    ui[x] = ai + ti;
                    vr[x] = ar - tr;
                    vi[x] = ai - ti;
                }
            }
        }
    }
    for (size_t i = 0; i < total; ++i) {
        buf_re[i] *= scale_y;
        buf_im[i] *= scale_y;
    }

    /* Transpose (height, width) -> (width, height) into (out_re, out_im) */
    cgc_transpose_2d_scalar(buf_re, out_re, height, width);
    cgc_transpose_2d_scalar(buf_im, out_im, height, width);

    /* Pass 2: 1D FFT along X (now rows of length = width, across `height` columns) */
    cgc_build_fft_tables(width, sign, bitrev, tw_re, tw_im);
    const float scale_x = 1.0f / sqrtf((float)width);
    for (size_t x = 0; x < width; ++x) {
        const size_t sx = bitrev[x];
        memcpy(buf_re + x * height, out_re + sx * height, height * sizeof(float));
        memcpy(buf_im + x * height, out_im + sx * height, height * sizeof(float));
    }
    for (size_t half = 1u; half < width; half <<= 1u) {
        const size_t len = half << 1u;
        const size_t stride = (width >> 1u) / half;
        for (size_t base = 0; base < width; base += len) {
            for (size_t j = 0; j < half; ++j) {
                const float wr = tw_re[j * stride];
                const float wi = tw_im[j * stride];
                float* ur = buf_re + (base + j) * height;
                float* ui = buf_im + (base + j) * height;
                float* vr = buf_re + (base + j + half) * height;
                float* vi = buf_im + (base + j + half) * height;
                for (size_t y = 0; y < height; ++y) {
                    const float br = vr[y];
                    const float bi = vi[y];
                    const float tr = wr * br - wi * bi;
                    const float ti = wr * bi + wi * br;
                    const float ar = ur[y];
                    const float ai = ui[y];
                    ur[y] = ar + tr;
                    ui[y] = ai + ti;
                    vr[y] = ar - tr;
                    vi[y] = ai - ti;
                }
            }
        }
    }
    for (size_t i = 0; i < total; ++i) {
        buf_re[i] *= scale_x;
        buf_im[i] *= scale_x;
    }

    /* Transpose (width, height) -> (height, width) back into (out_re, out_im) */
    cgc_transpose_2d_scalar(buf_re, out_re, width, height);
    cgc_transpose_2d_scalar(buf_im, out_im, width, height);
}

void fft2d_complex_forward_scalar(
    const float* in_re,
    const float* in_im,
    float* out_re,
    float* out_im,
    size_t height,
    size_t width,
    float* scratch)
{
    fft2d_complex_exec_scalar(in_re, in_im, out_re, out_im, height, width, -1.0f, scratch);
}

void fft2d_complex_inverse_scalar(
    const float* in_re,
    const float* in_im,
    float* out_re,
    float* out_im,
    size_t height,
    size_t width,
    float* scratch)
{
    fft2d_complex_exec_scalar(in_re, in_im, out_re, out_im, height, width, +1.0f, scratch);
}

#ifdef __AVX2__
static void cgc_transpose_2d_avx2(const float* src, float* dst, size_t rows, size_t cols) {
    size_t r = 0u;
    for (; r + 8u <= rows; r += 8u) {
        size_t c = 0u;
        for (; c + 8u <= cols; c += 8u) {
            __m256 r0 = _mm256_loadu_ps(src + (r + 0u) * cols + c);
            __m256 r1 = _mm256_loadu_ps(src + (r + 1u) * cols + c);
            __m256 r2 = _mm256_loadu_ps(src + (r + 2u) * cols + c);
            __m256 r3 = _mm256_loadu_ps(src + (r + 3u) * cols + c);
            __m256 r4 = _mm256_loadu_ps(src + (r + 4u) * cols + c);
            __m256 r5 = _mm256_loadu_ps(src + (r + 5u) * cols + c);
            __m256 r6 = _mm256_loadu_ps(src + (r + 6u) * cols + c);
            __m256 r7 = _mm256_loadu_ps(src + (r + 7u) * cols + c);

            __m256 t0 = _mm256_unpacklo_ps(r0, r1);
            __m256 t1 = _mm256_unpackhi_ps(r0, r1);
            __m256 t2 = _mm256_unpacklo_ps(r2, r3);
            __m256 t3 = _mm256_unpackhi_ps(r2, r3);
            __m256 t4 = _mm256_unpacklo_ps(r4, r5);
            __m256 t5 = _mm256_unpackhi_ps(r4, r5);
            __m256 t6 = _mm256_unpacklo_ps(r6, r7);
            __m256 t7 = _mm256_unpackhi_ps(r6, r7);

            __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
            __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
            __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
            __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
            __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
            __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
            __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
            __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

            _mm256_storeu_ps(dst + (c + 0u) * rows + r, _mm256_permute2f128_ps(s0, s4, 0x20));
            _mm256_storeu_ps(dst + (c + 1u) * rows + r, _mm256_permute2f128_ps(s1, s5, 0x20));
            _mm256_storeu_ps(dst + (c + 2u) * rows + r, _mm256_permute2f128_ps(s2, s6, 0x20));
            _mm256_storeu_ps(dst + (c + 3u) * rows + r, _mm256_permute2f128_ps(s3, s7, 0x20));
            _mm256_storeu_ps(dst + (c + 4u) * rows + r, _mm256_permute2f128_ps(s0, s4, 0x31));
            _mm256_storeu_ps(dst + (c + 5u) * rows + r, _mm256_permute2f128_ps(s1, s5, 0x31));
            _mm256_storeu_ps(dst + (c + 6u) * rows + r, _mm256_permute2f128_ps(s2, s6, 0x31));
            _mm256_storeu_ps(dst + (c + 7u) * rows + r, _mm256_permute2f128_ps(s3, s7, 0x31));
        }
        for (; c < cols; ++c) {
            for (size_t dr = 0; dr < 8u; ++dr) {
                dst[c * rows + (r + dr)] = src[(r + dr) * cols + c];
            }
        }
    }
    for (; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
}

static void cgc_fft1d_cols_avx2(
    const float* src_re,
    const float* src_im,
    float* dst_re,
    float* dst_im,
    size_t n_fft,
    size_t n_cols,
    float sign)
{
    uint16_t bitrev[CGC_FFT_MAX_DIM];
    float tw_re[CGC_FFT_MAX_DIM / 2u];
    float tw_im[CGC_FFT_MAX_DIM / 2u];
    cgc_build_fft_tables(n_fft, sign, bitrev, tw_re, tw_im);

    for (size_t r = 0; r < n_fft; ++r) {
        const size_t sr = bitrev[r];
        memcpy(dst_re + r * n_cols, src_re + sr * n_cols, n_cols * sizeof(float));
        memcpy(dst_im + r * n_cols, src_im + sr * n_cols, n_cols * sizeof(float));
    }

    for (size_t half = 1u; half < n_fft; half <<= 1u) {
        const size_t len = half << 1u;
        const size_t stride = (n_fft >> 1u) / half;
        for (size_t base = 0; base < n_fft; base += len) {
            for (size_t j = 0; j < half; ++j) {
                const float wr_s = tw_re[j * stride];
                const float wi_s = tw_im[j * stride];
                const __m256 vwr = _mm256_set1_ps(wr_s);
                const __m256 vwi = _mm256_set1_ps(wi_s);
                float* ur = dst_re + (base + j) * n_cols;
                float* ui = dst_im + (base + j) * n_cols;
                float* vr = dst_re + (base + j + half) * n_cols;
                float* vi = dst_im + (base + j + half) * n_cols;

                size_t c = 0u;
                for (; c + 8u <= n_cols; c += 8u) {
                    const __m256 ar = _mm256_loadu_ps(ur + c);
                    const __m256 ai = _mm256_loadu_ps(ui + c);
                    const __m256 br = _mm256_loadu_ps(vr + c);
                    const __m256 bi = _mm256_loadu_ps(vi + c);
                    const __m256 tr = _mm256_fnmadd_ps(vwi, bi, _mm256_mul_ps(vwr, br));
                    const __m256 ti = _mm256_fmadd_ps(vwi, br, _mm256_mul_ps(vwr, bi));
                    _mm256_storeu_ps(ur + c, _mm256_add_ps(ar, tr));
                    _mm256_storeu_ps(ui + c, _mm256_add_ps(ai, ti));
                    _mm256_storeu_ps(vr + c, _mm256_sub_ps(ar, tr));
                    _mm256_storeu_ps(vi + c, _mm256_sub_ps(ai, ti));
                }
                for (; c < n_cols; ++c) {
                    const float br = vr[c], bi = vi[c];
                    const float tr = wr_s * br - wi_s * bi;
                    const float ti = wr_s * bi + wi_s * br;
                    const float ar = ur[c], ai = ui[c];
                    ur[c] = ar + tr;
                    ui[c] = ai + ti;
                    vr[c] = ar - tr;
                    vi[c] = ai - ti;
                }
            }
        }
    }

    const size_t total = n_fft * n_cols;
    const float sc = 1.0f / sqrtf((float)n_fft);
    const __m256 vsc = _mm256_set1_ps(sc);
    size_t i = 0u;
    for (; i + 8u <= total; i += 8u) {
        _mm256_storeu_ps(dst_re + i, _mm256_mul_ps(_mm256_loadu_ps(dst_re + i), vsc));
        _mm256_storeu_ps(dst_im + i, _mm256_mul_ps(_mm256_loadu_ps(dst_im + i), vsc));
    }
    for (; i < total; ++i) {
        dst_re[i] *= sc;
        dst_im[i] *= sc;
    }
}
#endif

static void fft2d_complex_exec_avx2(
    const float* in_re,
    const float* in_im,
    float* out_re,
    float* out_im,
    size_t height,
    size_t width,
    float sign,
    float* scratch)
{
    if (!cgc_is_pow2_fft(height) || !cgc_is_pow2_fft(width)) return;
#ifdef __AVX2__
    if (height < 8u || width < 8u) {
        fft2d_complex_exec_scalar(in_re, in_im, out_re, out_im, height, width, sign, scratch);
        return;
    }
    const size_t total = height * width;
    float* buf_re = scratch;
    float* buf_im = scratch + total;

    cgc_fft1d_cols_avx2(in_re, in_im, buf_re, buf_im, height, width, sign);
    cgc_transpose_2d_avx2(buf_re, out_re, height, width);
    cgc_transpose_2d_avx2(buf_im, out_im, height, width);

    cgc_fft1d_cols_avx2(out_re, out_im, buf_re, buf_im, width, height, sign);
    cgc_transpose_2d_avx2(buf_re, out_re, width, height);
    cgc_transpose_2d_avx2(buf_im, out_im, width, height);
#else
    fft2d_complex_exec_scalar(in_re, in_im, out_re, out_im, height, width, sign, scratch);
#endif
}

void fft2d_complex_forward_avx2(
    const float* in_re,
    const float* in_im,
    float* out_re,
    float* out_im,
    size_t height,
    size_t width,
    float* scratch)
{
    fft2d_complex_exec_avx2(in_re, in_im, out_re, out_im, height, width, -1.0f, scratch);
}

void fft2d_complex_inverse_avx2(
    const float* in_re,
    const float* in_im,
    float* out_re,
    float* out_im,
    size_t height,
    size_t width,
    float* scratch)
{
    fft2d_complex_exec_avx2(in_re, in_im, out_re, out_im, height, width, +1.0f, scratch);
}

void kspace2d_subsampled_forward_scalar(
    const float* x_complex,
    float* y_complex,
    size_t height,
    size_t width,
    const uint32_t* sample_indices,
    size_t m_samples,
    float* scratch)
{
    const size_t p = height * width;
    float* spec_re = scratch;
    float* spec_im = scratch + p;
    float* tmp     = scratch + 2u * p;
    fft2d_complex_forward_scalar(x_complex, x_complex + p, spec_re, spec_im, height, width, tmp);
    float* y_re = y_complex;
    float* y_im = y_complex + m_samples;
    for (size_t i = 0; i < m_samples; ++i) {
        const uint32_t idx = sample_indices[i];
        y_re[i] = spec_re[idx];
        y_im[i] = spec_im[idx];
    }
}

void kspace2d_subsampled_adjoint_scalar(
    const float* y_complex,
    float* x_complex,
    size_t height,
    size_t width,
    const uint32_t* sample_indices,
    size_t m_samples,
    float* scratch)
{
    const size_t p = height * width;
    float* spec_re = scratch;
    float* spec_im = scratch + p;
    float* tmp     = scratch + 2u * p;
    memset(spec_re, 0, 2u * p * sizeof(float));
    const float* y_re = y_complex;
    const float* y_im = y_complex + m_samples;
    for (size_t i = 0; i < m_samples; ++i) {
        const uint32_t idx = sample_indices[i];
        spec_re[idx] = y_re[i];
        spec_im[idx] = y_im[i];
    }
    fft2d_complex_inverse_scalar(spec_re, spec_im, x_complex, x_complex + p, height, width, tmp);
}

void kspace2d_subsampled_forward_avx2(
    const float* x_complex,
    float* y_complex,
    size_t height,
    size_t width,
    const uint32_t* sample_indices,
    size_t m_samples,
    float* scratch)
{
    const size_t p = height * width;
    float* spec_re = scratch;
    float* spec_im = scratch + p;
    float* tmp     = scratch + 2u * p;
    fft2d_complex_forward_avx2(x_complex, x_complex + p, spec_re, spec_im, height, width, tmp);
    float* y_re = y_complex;
    float* y_im = y_complex + m_samples;
    for (size_t i = 0; i < m_samples; ++i) {
        const uint32_t idx = sample_indices[i];
        y_re[i] = spec_re[idx];
        y_im[i] = spec_im[idx];
    }
}

void kspace2d_subsampled_adjoint_avx2(
    const float* y_complex,
    float* x_complex,
    size_t height,
    size_t width,
    const uint32_t* sample_indices,
    size_t m_samples,
    float* scratch)
{
    const size_t p = height * width;
    float* spec_re = scratch;
    float* spec_im = scratch + p;
    float* tmp     = scratch + 2u * p;
    memset(spec_re, 0, 2u * p * sizeof(float));
    const float* y_re = y_complex;
    const float* y_im = y_complex + m_samples;
    for (size_t i = 0; i < m_samples; ++i) {
        const uint32_t idx = sample_indices[i];
        spec_re[idx] = y_re[i];
        spec_im[idx] = y_im[i];
    }
    fft2d_complex_inverse_avx2(spec_re, spec_im, x_complex, x_complex + p, height, width, tmp);
}

void kspace2d_nullspace_compose_scalar(
    const float* x_range,
    const float* f_y,
    float* x_out,
    size_t height,
    size_t width,
    const uint32_t* sample_indices,
    size_t m_samples,
    float* scratch)
{
    const size_t p = height * width;
    float* spec_re = scratch;
    float* spec_im = scratch + p;
    float* tmp     = scratch + 2u * p;
    fft2d_complex_forward_scalar(f_y, f_y + p, spec_re, spec_im, height, width, tmp);
    for (size_t i = 0; i < m_samples; ++i) {
        const uint32_t idx = sample_indices[i];
        spec_re[idx] = 0.0f;
        spec_im[idx] = 0.0f;
    }
    fft2d_complex_inverse_scalar(spec_re, spec_im, x_out, x_out + p, height, width, tmp);
    const size_t n = 2u * p;
    for (size_t i = 0; i < n; ++i) {
        x_out[i] += x_range[i];
    }
}

void kspace2d_nullspace_compose_avx2(
    const float* x_range,
    const float* f_y,
    float* x_out,
    size_t height,
    size_t width,
    const uint32_t* sample_indices,
    size_t m_samples,
    float* scratch)
{
#ifdef __AVX2__
    const size_t p = height * width;
    float* spec_re = scratch;
    float* spec_im = scratch + p;
    float* tmp     = scratch + 2u * p;
    fft2d_complex_forward_avx2(f_y, f_y + p, spec_re, spec_im, height, width, tmp);
    for (size_t i = 0; i < m_samples; ++i) {
        const uint32_t idx = sample_indices[i];
        spec_re[idx] = 0.0f;
        spec_im[idx] = 0.0f;
    }
    fft2d_complex_inverse_avx2(spec_re, spec_im, x_out, x_out + p, height, width, tmp);
    const size_t n = 2u * p;
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        __m256 vo = _mm256_loadu_ps(x_out + i);
        __m256 vr = _mm256_loadu_ps(x_range + i);
        _mm256_storeu_ps(x_out + i, _mm256_add_ps(vo, vr));
    }
    for (; i < n; ++i) {
        x_out[i] += x_range[i];
    }
#else
    kspace2d_nullspace_compose_scalar(x_range, f_y, x_out, height, width, sample_indices, m_samples, scratch);
#endif
}
