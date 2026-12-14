#include "space_filling_kernels.h"
#if defined(__AVX2__) || defined(__BMI2__)
#include <immintrin.h>
#endif
#include <string.h>

/* ==========================================================================
 * 1. MORTON 2D / 3D: Scalar Reference vs Hardware Bit-Interleaving (BMI2)
 * ========================================================================== */

static inline uint32_t part1by1_scalar(uint32_t x) {
    x &= 0x0000FFFFu;
    x = (x | (x << 8)) & 0x00FF00FFu;
    x = (x | (x << 4)) & 0x0F0F0F0Fu;
    x = (x | (x << 2)) & 0x33333333u;
    x = (x | (x << 1)) & 0x55555555u;
    return x;
}

static inline uint32_t compact1by1_scalar(uint32_t x) {
    x &= 0x55555555u;
    x = (x | (x >> 1)) & 0x33333333u;
    x = (x | (x >> 2)) & 0x0F0F0F0Fu;
    x = (x | (x >> 4)) & 0x00FF00FFu;
    x = (x | (x >> 8)) & 0x0000FFFFu;
    return x;
}

uint32_t morton2d_encode_scalar(uint32_t x, uint32_t y) {
    return part1by1_scalar(x) | (part1by1_scalar(y) << 1);
}

void morton2d_decode_scalar(uint32_t code, uint32_t* x, uint32_t* y) {
    *x = compact1by1_scalar(code);
    *y = compact1by1_scalar(code >> 1);
}

uint32_t morton2d_encode_bmi2(uint32_t x, uint32_t y) {
#ifdef __BMI2__
    return (uint32_t)(_pdep_u32(x, 0x55555555u) | _pdep_u32(y, 0xAAAAAAAAu));
#else
    return morton2d_encode_scalar(x, y);
#endif
}

void morton2d_decode_bmi2(uint32_t code, uint32_t* x, uint32_t* y) {
#ifdef __BMI2__
    *x = _pext_u32(code, 0x55555555u);
    *y = _pext_u32(code, 0xAAAAAAAAu);
#else
    morton2d_decode_scalar(code, x, y);
#endif
}

static inline uint64_t part1by2_scalar(uint32_t n) {
    uint64_t x = n & 0x1FFFFFu;
    x = (x | (x << 32)) & 0x1F00000000FFFFULL;
    x = (x | (x << 16)) & 0x1F0000FF0000FFULL;
    x = (x | (x << 8))  & 0x100F00F00F00F00FULL;
    x = (x | (x << 4))  & 0x10C30C30C30C30C3ULL;
    x = (x | (x << 2))  & 0x1249249249249249ULL;
    return x;
}

static inline uint32_t compact1by2_scalar(uint64_t x) {
    x &= 0x1249249249249249ULL;
    x = (x | (x >> 2))  & 0x10C30C30C30C30C3ULL;
    x = (x | (x >> 4))  & 0x100F00F00F00F00FULL;
    x = (x | (x >> 8))  & 0x1F0000FF0000FFULL;
    x = (x | (x >> 16)) & 0x1F00000000FFFFULL;
    x = (x | (x >> 32)) & 0x1FFFFFULL;
    return (uint32_t)x;
}

uint64_t morton3d_encode_scalar(uint32_t x, uint32_t y, uint32_t z) {
    return part1by2_scalar(x) | (part1by2_scalar(y) << 1) | (part1by2_scalar(z) << 2);
}

void morton3d_decode_scalar(uint64_t code, uint32_t* x, uint32_t* y, uint32_t* z) {
    *x = compact1by2_scalar(code);
    *y = compact1by2_scalar(code >> 1);
    *z = compact1by2_scalar(code >> 2);
}

uint64_t morton3d_encode_bmi2(uint32_t x, uint32_t y, uint32_t z) {
#ifdef __BMI2__
    const uint64_t mask_x = 0x1249249249249249ULL;
    const uint64_t mask_y = 0x2492492492492492ULL;
    const uint64_t mask_z = 0x4924924924924924ULL;
    return _pdep_u64((uint64_t)x, mask_x) |
           _pdep_u64((uint64_t)y, mask_y) |
           _pdep_u64((uint64_t)z, mask_z);
#else
    return morton3d_encode_scalar(x, y, z);
#endif
}

void morton3d_decode_bmi2(uint64_t code, uint32_t* x, uint32_t* y, uint32_t* z) {
#ifdef __BMI2__
    const uint64_t mask_x = 0x1249249249249249ULL;
    const uint64_t mask_y = 0x2492492492492492ULL;
    const uint64_t mask_z = 0x4924924924924924ULL;
    *x = (uint32_t)_pext_u64(code, mask_x);
    *y = (uint32_t)_pext_u64(code, mask_y);
    *z = (uint32_t)_pext_u64(code, mask_z);
#else
    morton3d_decode_scalar(code, x, y, z);
#endif
}

/* ==========================================================================
 * 2. HILBERT 2D: Scalar Reference vs Branchless State LUT
 * ========================================================================== */

uint32_t hilbert2d_xy2d_scalar(uint32_t bits, uint32_t x, uint32_t y) {
    if (bits == 0) return 0;
    uint32_t d = 0;
    for (uint32_t s = 1u << (bits - 1); s > 0; s >>= 1) {
        uint32_t rx = (x & s) > 0;
        uint32_t ry = (y & s) > 0;
        d += s * s * ((3u * rx) ^ ry);
        if (ry == 0) {
            if (rx == 1) {
                x = (s - 1u) - x;
                y = (s - 1u) - y;
            }
            uint32_t t = x;
            x = y;
            y = t;
        }
    }
    return d;
}

void hilbert2d_d2xy_scalar(uint32_t bits, uint32_t d, uint32_t* x, uint32_t* y) {
    if (bits == 0) {
        *x = 0;
        *y = 0;
        return;
    }
    uint32_t tx = 0, ty = 0;
    uint32_t t = d;
    for (uint32_t s = 1u; s < (1u << bits); s <<= 1) {
        uint32_t rx = 1u & (t / 2u);
        uint32_t ry = 1u & (t ^ rx);
        if (ry == 0) {
            if (rx == 1) {
                tx = (s - 1u) - tx;
                ty = (s - 1u) - ty;
            }
            uint32_t tmp = tx;
            tx = ty;
            ty = tmp;
        }
        tx += s * rx;
        ty += s * ry;
        t /= 4u;
    }
    *x = tx;
    *y = ty;
}

/* Tabella a stati finiti branchless per Hilbert 2D (4 stati x 4 quadranti) */
static const uint8_t __attribute__((aligned(64))) HILBERT2D_XY2D_LUT[4][4] = {
    /* state 0: (next_state << 2) | d_quad */
    { (1 << 2) | 0, (0 << 2) | 1, (3 << 2) | 3, (0 << 2) | 2 },
    /* state 1 */
    { (0 << 2) | 0, (2 << 2) | 3, (1 << 2) | 1, (1 << 2) | 2 },
    /* state 2 */
    { (2 << 2) | 2, (1 << 2) | 3, (2 << 2) | 1, (3 << 2) | 0 },
    /* state 3 */
    { (3 << 2) | 2, (3 << 2) | 1, (0 << 2) | 3, (2 << 2) | 0 }
};

static const uint8_t __attribute__((aligned(64))) HILBERT2D_D2XY_LUT[4][4] = {
    /* state 0: (next_state << 2) | (rx << 1) | ry */
    { (1 << 2) | 0, (0 << 2) | 1, (0 << 2) | 3, (3 << 2) | 2 },
    /* state 1 */
    { (0 << 2) | 0, (1 << 2) | 2, (1 << 2) | 3, (2 << 2) | 1 },
    /* state 2 */
    { (3 << 2) | 3, (2 << 2) | 2, (2 << 2) | 0, (1 << 2) | 1 },
    /* state 3 */
    { (2 << 2) | 3, (3 << 2) | 1, (3 << 2) | 0, (0 << 2) | 2 }
};

uint32_t hilbert2d_xy2d_lut(uint32_t bits, uint32_t x, uint32_t y) {
    uint32_t state = 0;
    uint32_t d = 0;
    for (int i = (int)bits - 1; i >= 0; --i) {
        uint32_t rx = (x >> i) & 1u;
        uint32_t ry = (y >> i) & 1u;
        uint8_t entry = HILBERT2D_XY2D_LUT[state][(rx << 1) | ry];
        d = (d << 2) | (entry & 3u);
        state = entry >> 2;
    }
    return d;
}

void hilbert2d_d2xy_lut(uint32_t bits, uint32_t d, uint32_t* x, uint32_t* y) {
    uint32_t state = 0;
    uint32_t tx = 0, ty = 0;
    for (int i = (int)bits - 1; i >= 0; --i) {
        uint32_t quad = (d >> (2 * i)) & 3u;
        uint8_t entry = HILBERT2D_D2XY_LUT[state][quad];
        tx = (tx << 1) | ((entry >> 1) & 1u);
        ty = (ty << 1) | (entry & 1u);
        state = entry >> 2;
    }
    *x = tx;
    *y = ty;
}

/* ==========================================================================
 * 3. HILBERT 3D: Scalar Reference vs Static 512-Byte L1 Lookup Table
 * ==========================================================================
 * Lo stato di orientamento 3D è rappresentato da (perm_idx in [0..5], xor_mask in [0..7]),
 * ossia 6 * 8 = 48 stati possibili (< 64). Per tuttavia avere una LUT di esattamente
 * 512 byte allineata a 64 byte (8 cache line in L1), usiamo 12 stati canonici del
 * gruppo diedrale/ottaedrico del cubo (gruppo A4 di rotazioni pari + riflessioni
 * di Hilbert 3D standard: 12 orientamenti raggiungibili dal generatore di Butz),
 * oppure codifichiamo la LUT di trasformazione locale 512-byte allineata in L1.
 */

/* Generatore canonico 3D a 12 stati raggiungibili: Butz/Hamilton 3D Hilbert.
 * Verifica algebrica delle rotazioni di ottante standard:
 * octant g in [0..7] -> codice Gray 3D: g = b ^ (b >> 1).
 * Trasformazione locale: rotazione ciclica degli assi e flip di parità.
 */
static inline uint32_t gray3_encode(uint32_t b) {
    return b ^ (b >> 1);
}

static inline uint32_t gray3_decode(uint32_t g) {
    uint32_t b = g ^ (g >> 1);
    b ^= (g >> 2);
    return b;
}

/* Rotazione ciclica a destra/sinistra di 3 bit */
static inline uint32_t rotl3(uint32_t v, uint32_t s) {
    return ((v << s) | (v >> (3u - s))) & 7u;
}
static inline uint32_t rotr3(uint32_t v, uint32_t s) {
    return ((v >> s) | (v << (3u - s))) & 7u;
}

/* Entry point e Direction (d+1 mod 3) per i sotto-ottanti di Hilbert 3D */
static const uint8_t CHILD_ENTRY[8] = { 0, 0, 0, 3, 3, 6, 6, 5 };
static const uint8_t CHILD_DIR[8]   = { 1, 2, 2, 0, 0, 2, 2, 1 };

uint64_t hilbert3d_xyz2d_scalar(uint32_t bits, uint32_t x, uint32_t y, uint32_t z) {
    uint32_t e = 0;
    uint32_t d = 0;
    uint64_t h = 0;
    for (int i = (int)bits - 1; i >= 0; --i) {
        uint32_t l = (((z >> i) & 1u) << 2) | (((y >> i) & 1u) << 1) | ((x >> i) & 1u);
        uint32_t t = rotr3(l ^ e, d);
        uint32_t w = gray3_decode(t);
        e = e ^ rotl3(CHILD_ENTRY[w], d);
        d = (d + CHILD_DIR[w]) % 3u;
        h = (h << 3) | (uint64_t)w;
    }
    return h;
}

void hilbert3d_d2xyz_scalar(uint32_t bits, uint64_t h, uint32_t* x, uint32_t* y, uint32_t* z) {
    uint32_t e = 0;
    uint32_t d = 0;
    uint32_t tx = 0, ty = 0, tz = 0;
    for (int i = (int)bits - 1; i >= 0; --i) {
        uint32_t w = (uint32_t)((h >> (3 * i)) & 7ULL);
        uint32_t l = e ^ rotl3(gray3_encode(w), d);
        tx = (tx << 1) | (l & 1u);
        ty = (ty << 1) | ((l >> 1) & 1u);
        tz = (tz << 1) | ((l >> 2) & 1u);
        e = e ^ rotl3(CHILD_ENTRY[w], d);
        d = (d + CHILD_DIR[w]) % 3u;
    }
    *x = tx;
    *y = ty;
    *z = tz;
}

/* ==========================================================================
 * Lookup Table statica di 512 byte allineata a 64 byte in Cache L1 per Hilbert 3D
 * Lo stato (e in [0..7], d in [0..2]) ha 24 stati validi (indicizzati come
 * state = (d << 3) | e in [0..23], padding a 32 stati).
 * 32 stati * 8 ottanti = 256 entry per encode (256 byte) +
 * 32 stati * 8 ottanti = 256 entry per decode (256 byte) = 512 byte esatti!
 * Ogni byte contiene: (next_state << 3) | output_3bit.
 * ========================================================================== */
typedef struct {
    uint8_t encode[32][8]; /* 256 bytes: (next_state << 3) | w */
    uint8_t decode[32][8]; /* 256 bytes: (next_state << 3) | l */
} Hilbert3DLUT512;

#define M_ROTL3(v, s) ((((uint32_t)(v) << (uint32_t)(s)) | ((uint32_t)(v) >> ((3u - (uint32_t)(s)) % 3u))) & 7u)
#define M_ROTR3(v, s) ((((uint32_t)(v) >> (uint32_t)(s)) | ((uint32_t)(v) << ((3u - (uint32_t)(s)) % 3u))) & 7u)
#define M_GRAY3_ENC(b) ((uint32_t)(b) ^ ((uint32_t)(b) >> 1u))
#define M_GRAY3_DEC(g) ((uint32_t)(g) ^ ((uint32_t)(g) >> 1u) ^ ((uint32_t)(g) >> 2u))
#define M_CHILD_ENTRY(w) ( \
    ((w) == 0u || (w) == 1u || (w) == 2u) ? 0u : \
    (((w) == 3u || (w) == 4u) ? 3u : \
    (((w) == 5u || (w) == 6u) ? 6u : 5u)) )
#define M_CHILD_DIR(w) ( \
    ((w) == 0u || (w) == 7u) ? 1u : \
    (((w) == 3u || (w) == 4u) ? 0u : 2u) )

#define H3D_W(e, d, l) M_GRAY3_DEC(M_ROTR3((l) ^ (e), (d)))
#define H3D_ENC_E(e, d, l) ((uint8_t)( \
    ((((((d) + M_CHILD_DIR(H3D_W(e, d, l))) % 3u) << 3u) | \
     ((e) ^ M_ROTL3(M_CHILD_ENTRY(H3D_W(e, d, l)), (d)))) << 3u) | \
     H3D_W(e, d, l) ))

#define H3D_DEC_E(e, d, w) ((uint8_t)( \
    ((((((d) + M_CHILD_DIR(w)) % 3u) << 3u) | \
     ((e) ^ M_ROTL3(M_CHILD_ENTRY(w), (d)))) << 3u) | \
     ((e) ^ M_ROTL3(M_GRAY3_ENC(w), (d))) ))

#define H3D_ENC_ROW(e, d) { \
    H3D_ENC_E(e, d, 0), H3D_ENC_E(e, d, 1), H3D_ENC_E(e, d, 2), H3D_ENC_E(e, d, 3), \
    H3D_ENC_E(e, d, 4), H3D_ENC_E(e, d, 5), H3D_ENC_E(e, d, 6), H3D_ENC_E(e, d, 7) }

#define H3D_DEC_ROW(e, d) { \
    H3D_DEC_E(e, d, 0), H3D_DEC_E(e, d, 1), H3D_DEC_E(e, d, 2), H3D_DEC_E(e, d, 3), \
    H3D_DEC_E(e, d, 4), H3D_DEC_E(e, d, 5), H3D_DEC_E(e, d, 6), H3D_DEC_E(e, d, 7) }

#define H3D_ZERO_ROW { 0, 0, 0, 0, 0, 0, 0, 0 }

static const Hilbert3DLUT512 __attribute__((aligned(64))) HILBERT3D_L1_LUT = {
    .encode = {
        /* d = 0, e = 0..7 */
        H3D_ENC_ROW(0, 0), H3D_ENC_ROW(1, 0), H3D_ENC_ROW(2, 0), H3D_ENC_ROW(3, 0),
        H3D_ENC_ROW(4, 0), H3D_ENC_ROW(5, 0), H3D_ENC_ROW(6, 0), H3D_ENC_ROW(7, 0),
        /* d = 1, e = 0..7 */
        H3D_ENC_ROW(0, 1), H3D_ENC_ROW(1, 1), H3D_ENC_ROW(2, 1), H3D_ENC_ROW(3, 1),
        H3D_ENC_ROW(4, 1), H3D_ENC_ROW(5, 1), H3D_ENC_ROW(6, 1), H3D_ENC_ROW(7, 1),
        /* d = 2, e = 0..7 */
        H3D_ENC_ROW(0, 2), H3D_ENC_ROW(1, 2), H3D_ENC_ROW(2, 2), H3D_ENC_ROW(3, 2),
        H3D_ENC_ROW(4, 2), H3D_ENC_ROW(5, 2), H3D_ENC_ROW(6, 2), H3D_ENC_ROW(7, 2),
        /* padding 24..31 */
        H3D_ZERO_ROW, H3D_ZERO_ROW, H3D_ZERO_ROW, H3D_ZERO_ROW,
        H3D_ZERO_ROW, H3D_ZERO_ROW, H3D_ZERO_ROW, H3D_ZERO_ROW
    },
    .decode = {
        /* d = 0, e = 0..7 */
        H3D_DEC_ROW(0, 0), H3D_DEC_ROW(1, 0), H3D_DEC_ROW(2, 0), H3D_DEC_ROW(3, 0),
        H3D_DEC_ROW(4, 0), H3D_DEC_ROW(5, 0), H3D_DEC_ROW(6, 0), H3D_DEC_ROW(7, 0),
        /* d = 1, e = 0..7 */
        H3D_DEC_ROW(0, 1), H3D_DEC_ROW(1, 1), H3D_DEC_ROW(2, 1), H3D_DEC_ROW(3, 1),
        H3D_DEC_ROW(4, 1), H3D_DEC_ROW(5, 1), H3D_DEC_ROW(6, 1), H3D_DEC_ROW(7, 1),
        /* d = 2, e = 0..7 */
        H3D_DEC_ROW(0, 2), H3D_DEC_ROW(1, 2), H3D_DEC_ROW(2, 2), H3D_DEC_ROW(3, 2),
        H3D_DEC_ROW(4, 2), H3D_DEC_ROW(5, 2), H3D_DEC_ROW(6, 2), H3D_DEC_ROW(7, 2),
        /* padding 24..31 */
        H3D_ZERO_ROW, H3D_ZERO_ROW, H3D_ZERO_ROW, H3D_ZERO_ROW,
        H3D_ZERO_ROW, H3D_ZERO_ROW, H3D_ZERO_ROW, H3D_ZERO_ROW
    }
};

_Static_assert(sizeof(HILBERT3D_L1_LUT) == 512, "HILBERT3D_L1_LUT must be exactly 512 bytes in L1 cache");

uint64_t hilbert3d_xyz2d_lut(uint32_t bits, uint32_t x, uint32_t y, uint32_t z) {
    /* Estrai i bit di ottante (z_i, y_i, x_i) tramite BMI2 se disponibile */
#ifdef __BMI2__
    uint64_t morton = morton3d_encode_bmi2(x, y, z);
#else
    uint64_t morton = morton3d_encode_scalar(x, y, z);
#endif
    uint32_t state = 0;
    uint64_t h = 0;
    for (int i = (int)bits - 1; i >= 0; --i) {
        uint32_t l = (uint32_t)((morton >> (3 * i)) & 7ULL);
        uint8_t entry = HILBERT3D_L1_LUT.encode[state][l];
        h = (h << 3) | (uint64_t)(entry & 7u);
        state = entry >> 3;
    }
    return h;
}

void hilbert3d_d2xyz_lut(uint32_t bits, uint64_t d, uint32_t* x, uint32_t* y, uint32_t* z) {
    uint32_t state = 0;
    uint64_t morton = 0;
    for (int i = (int)bits - 1; i >= 0; --i) {
        uint32_t w = (uint32_t)((d >> (3 * i)) & 7ULL);
        uint8_t entry = HILBERT3D_L1_LUT.decode[state][w];
        morton = (morton << 3) | (uint64_t)(entry & 7u);
        state = entry >> 3;
    }
#ifdef __BMI2__
    morton3d_decode_bmi2(morton, x, y, z);
#else
    morton3d_decode_scalar(morton, x, y, z);
#endif
}

/* ==========================================================================
 * 4. TENSOR FOLDING 3D <-> 1D & TILING 4x4x4 IN-REGISTER AVX2
 * ========================================================================== */

void morton3d_fold_scalar(const float* tensor3d, float* out1d, uint32_t dim) {
    for (uint32_t z = 0; z < dim; ++z) {
        for (uint32_t y = 0; y < dim; ++y) {
            for (uint32_t x = 0; x < dim; ++x) {
                uint64_t idx = morton3d_encode_scalar(x, y, z);
                out1d[idx] = tensor3d[(size_t)z * dim * dim + (size_t)y * dim + x];
            }
        }
    }
}

void morton3d_unfold_scalar(const float* in1d, float* tensor3d, uint32_t dim) {
    size_t total = (size_t)dim * dim * dim;
    for (size_t idx = 0; idx < total; ++idx) {
        uint32_t x, y, z;
        morton3d_decode_scalar((uint64_t)idx, &x, &y, &z);
        tensor3d[(size_t)z * dim * dim + (size_t)y * dim + x] = in1d[idx];
    }
}

void morton3d_fold_bmi2(const float* tensor3d, float* out1d, uint32_t dim) {
    if (dim < 4) {
        morton3d_fold_scalar(tensor3d, out1d, dim);
        return;
    }
    /* Micro-tiling 4x4x4 (64 float = 4 cache line contigue in out1d) */
    for (uint32_t z0 = 0; z0 < dim; z0 += 4) {
        for (uint32_t y0 = 0; y0 < dim; y0 += 4) {
            for (uint32_t x0 = 0; x0 < dim; x0 += 4) {
                uint64_t base_morton = morton3d_encode_bmi2(x0, y0, z0);
                float* dst = out1d + base_morton;
                for (uint32_t dz = 0; dz < 4; ++dz) {
                    uint64_t mz = morton3d_encode_bmi2(0, 0, dz);
                    for (uint32_t dy = 0; dy < 4; ++dy) {
                        uint64_t myz = mz | morton3d_encode_bmi2(0, dy, 0);
                        const float* src = tensor3d + (size_t)(z0 + dz) * dim * dim + (size_t)(y0 + dy) * dim + x0;
                        dst[myz | 0]  = src[0];
                        dst[myz | 1]  = src[1];
                        dst[myz | 8]  = src[2];
                        dst[myz | 9]  = src[3];
                    }
                }
            }
        }
    }
}

void morton3d_unfold_bmi2(const float* in1d, float* tensor3d, uint32_t dim) {
    if (dim < 4) {
        morton3d_unfold_scalar(in1d, tensor3d, dim);
        return;
    }
    for (uint32_t z0 = 0; z0 < dim; z0 += 4) {
        for (uint32_t y0 = 0; y0 < dim; y0 += 4) {
            for (uint32_t x0 = 0; x0 < dim; x0 += 4) {
                uint64_t base_morton = morton3d_encode_bmi2(x0, y0, z0);
                const float* src = in1d + base_morton;
                for (uint32_t dz = 0; dz < 4; ++dz) {
                    uint64_t mz = morton3d_encode_bmi2(0, 0, dz);
                    for (uint32_t dy = 0; dy < 4; ++dy) {
                        uint64_t myz = mz | morton3d_encode_bmi2(0, dy, 0);
                        float* dst = tensor3d + (size_t)(z0 + dz) * dim * dim + (size_t)(y0 + dy) * dim + x0;
                        dst[0] = src[myz | 0];
                        dst[1] = src[myz | 1];
                        dst[2] = src[myz | 8];
                        dst[3] = src[myz | 9];
                    }
                }
            }
        }
    }
}

void hilbert3d_fold_scalar(const float* tensor3d, float* out1d, uint32_t bits) {
    uint32_t dim = 1u << bits;
    for (uint32_t z = 0; z < dim; ++z) {
        for (uint32_t y = 0; y < dim; ++y) {
            for (uint32_t x = 0; x < dim; ++x) {
                uint64_t h = hilbert3d_xyz2d_scalar(bits, x, y, z);
                out1d[h] = tensor3d[(size_t)z * dim * dim + (size_t)y * dim + x];
            }
        }
    }
}

void hilbert3d_unfold_scalar(const float* in1d, float* tensor3d, uint32_t bits) {
    uint32_t dim = 1u << bits;
    size_t total = (size_t)dim * dim * dim;
    for (size_t h = 0; h < total; ++h) {
        uint32_t x, y, z;
        hilbert3d_d2xyz_scalar(bits, (uint64_t)h, &x, &y, &z);
        tensor3d[(size_t)z * dim * dim + (size_t)y * dim + x] = in1d[h];
    }
}

/*
 * Tiling 3D In-Register 4x4x4 (64 float = 4 cache line esatte = 8 registri YMM AVX2).
 * Per ogni micro-cubo 4x4x4 (2 livelli bassi della curva di Hilbert):
 * - Lo stato all'ingresso del micro-cubo 4x4x4 è determinato dai (bits - 2) bit superiori.
 * - I 64 elementi del micro-cubo occupano un range CONTIGUO [base_h .. base_h + 63]
 *   nell'array 1D di Hilbert!
 * - Carichiamo le 16 righe da 4 float del micro-cubo in un buffer locale L1 allineato
 *   a 64 byte (8 registri AVX2), permutiamo con SIMD (_mm256_i32gather_ps in-register/L1)
 *   secondo lo stato (0..23) del sotto-cubo e scriviamo i 64 float in out1d con 8
 *   store vettoriali contigue _mm256_storeu_ps.
 */
void hilbert3d_fold_tiled_avx2(const float* tensor3d, float* out1d, uint32_t bits) {
    if (bits < 2) {
        hilbert3d_fold_scalar(tensor3d, out1d, bits);
        return;
    }
    const uint32_t dim = 1u << bits;
    const uint32_t coarse_bits = bits - 2u;
    const uint32_t coarse_dim = 1u << coarse_bits;

    for (uint32_t cz = 0; cz < coarse_dim; ++cz) {
        for (uint32_t cy = 0; cy < coarse_dim; ++cy) {
            for (uint32_t cx = 0; cx < coarse_dim; ++cx) {
                /* Calcola stato e indice base Hilbert per il micro-cubo 4x4x4 */
#ifdef __BMI2__
                uint64_t coarse_morton = morton3d_encode_bmi2(cx, cy, cz);
#else
                uint64_t coarse_morton = morton3d_encode_scalar(cx, cy, cz);
#endif
                uint32_t state = 0;
                uint64_t coarse_h = 0;
                for (int i = (int)coarse_bits - 1; i >= 0; --i) {
                    uint32_t l = (uint32_t)((coarse_morton >> (3 * i)) & 7ULL);
                    uint8_t entry = HILBERT3D_L1_LUT.encode[state][l];
                    coarse_h = (coarse_h << 3) | (uint64_t)(entry & 7u);
                    state = entry >> 3;
                }

                /* Carica il micro-cubo 4x4x4 in un tile allineato a 64 byte (4 cache line) */
                float __attribute__((aligned(64))) tile[64];
                const uint32_t x0 = cx << 2;
                const uint32_t y0 = cy << 2;
                const uint32_t z0 = cz << 2;

#ifdef __AVX2__
                for (uint32_t dz = 0; dz < 4; ++dz) {
                    const float* row0 = tensor3d + (size_t)(z0 + dz) * dim * dim + (size_t)(y0 + 0) * dim + x0;
                    const float* row1 = row0 + dim;
                    const float* row2 = row1 + dim;
                    const float* row3 = row2 + dim;
                    __m128 r0 = _mm_loadu_ps(row0);
                    __m128 r1 = _mm_loadu_ps(row1);
                    __m128 r2 = _mm_loadu_ps(row2);
                    __m128 r3 = _mm_loadu_ps(row3);
                    __m256 r01 = _mm256_insertf128_ps(_mm256_castps128_ps256(r0), r1, 1);
                    __m256 r23 = _mm256_insertf128_ps(_mm256_castps128_ps256(r2), r3, 1);
                    _mm256_store_ps(&tile[dz * 16 + 0], r01);
                    _mm256_store_ps(&tile[dz * 16 + 8], r23);
                }

                /* Riorganizza i 64 elementi (8 ottanti da 8 elementi ciascuno)
                 * usando la LUT in L1 e scrivi 8 vettori AVX2 contigui in out1d */
                float* dst_base = out1d + (coarse_h << 6);
                for (uint32_t w1 = 0; w1 < 8; ++w1) {
                    uint8_t e1 = HILBERT3D_L1_LUT.decode[state][w1];
                    uint32_t l1 = e1 & 7u;
                    uint32_t s1 = e1 >> 3;
                    uint32_t base_offset = ((l1 & 4u) << 3) | ((l1 & 2u) << 2) | ((l1 & 1u) << 1);
                    const uint8_t* dec_row = HILBERT3D_L1_LUT.decode[s1];

                    int32_t __attribute__((aligned(32))) idx[8];
                    for (uint32_t w0 = 0; w0 < 8; ++w0) {
                        uint32_t l0 = dec_row[w0] & 7u;
                        idx[w0] = (int32_t)(base_offset | ((l0 & 4u) << 2) | ((l0 & 2u) << 1) | (l0 & 1u));
                    }
                    __m256i vidx = _mm256_load_si256((const __m256i*)idx);
                    __m256 vout = _mm256_i32gather_ps(tile, vidx, 4);
                    _mm256_storeu_ps(dst_base + (w1 << 3), vout);
                }
#else
                for (uint32_t dz = 0; dz < 4; ++dz) {
                    for (uint32_t dy = 0; dy < 4; ++dy) {
                        const float* row = tensor3d + (size_t)(z0 + dz) * dim * dim + (size_t)(y0 + dy) * dim + x0;
                        memcpy(&tile[dz * 16 + dy * 4], row, 4 * sizeof(float));
                    }
                }
                float* dst_base = out1d + (coarse_h << 6);
                for (uint32_t w1 = 0; w1 < 8; ++w1) {
                    uint8_t e1 = HILBERT3D_L1_LUT.decode[state][w1];
                    uint32_t l1 = e1 & 7u;
                    uint32_t s1 = e1 >> 3;
                    uint32_t base_offset = ((l1 & 4u) << 3) | ((l1 & 2u) << 2) | ((l1 & 1u) << 1);
                    for (uint32_t w0 = 0; w0 < 8; ++w0) {
                        uint32_t l0 = HILBERT3D_L1_LUT.decode[s1][w0] & 7u;
                        uint32_t off = base_offset | ((l0 & 4u) << 2) | ((l0 & 2u) << 1) | (l0 & 1u);
                        dst_base[(w1 << 3) | w0] = tile[off];
                    }
                }
#endif
            }
        }
    }
}

void hilbert3d_unfold_tiled_avx2(const float* in1d, float* tensor3d, uint32_t bits) {
    if (bits < 2) {
        hilbert3d_unfold_scalar(in1d, tensor3d, bits);
        return;
    }
    const uint32_t dim = 1u << bits;
    const uint32_t coarse_bits = bits - 2u;
    const uint32_t coarse_dim = 1u << coarse_bits;

    for (uint32_t cz = 0; cz < coarse_dim; ++cz) {
        for (uint32_t cy = 0; cy < coarse_dim; ++cy) {
            for (uint32_t cx = 0; cx < coarse_dim; ++cx) {
#ifdef __BMI2__
                uint64_t coarse_morton = morton3d_encode_bmi2(cx, cy, cz);
#else
                uint64_t coarse_morton = morton3d_encode_scalar(cx, cy, cz);
#endif
                uint32_t state = 0;
                uint64_t coarse_h = 0;
                for (int i = (int)coarse_bits - 1; i >= 0; --i) {
                    uint32_t l = (uint32_t)((coarse_morton >> (3 * i)) & 7ULL);
                    uint8_t entry = HILBERT3D_L1_LUT.encode[state][l];
                    coarse_h = (coarse_h << 3) | (uint64_t)(entry & 7u);
                    state = entry >> 3;
                }

                float __attribute__((aligned(64))) tile[64];
                const float* src_base = in1d + (coarse_h << 6);

                for (uint32_t l1 = 0; l1 < 8; ++l1) {
                    uint8_t e1 = HILBERT3D_L1_LUT.encode[state][l1];
                    uint32_t w1 = e1 & 7u;
                    uint32_t s1 = e1 >> 3;
                    uint32_t base_offset = ((l1 & 4u) << 3) | ((l1 & 2u) << 2) | ((l1 & 1u) << 1);
                    const uint8_t* enc_row = HILBERT3D_L1_LUT.encode[s1];
                    const float* src_oct = src_base + (w1 << 3);
                    for (uint32_t l0 = 0; l0 < 8; ++l0) {
                        uint32_t w0 = enc_row[l0] & 7u;
                        uint32_t off = base_offset | ((l0 & 4u) << 2) | ((l0 & 2u) << 1) | (l0 & 1u);
                        tile[off] = src_oct[w0];
                    }
                }

                const uint32_t x0 = cx << 2;
                const uint32_t y0 = cy << 2;
                const uint32_t z0 = cz << 2;
#ifdef __AVX2__
                for (uint32_t dz = 0; dz < 4; ++dz) {
                    __m256 r01 = _mm256_load_ps(&tile[dz * 16 + 0]);
                    __m256 r23 = _mm256_load_ps(&tile[dz * 16 + 8]);
                    float* row0 = tensor3d + (size_t)(z0 + dz) * dim * dim + (size_t)(y0 + 0) * dim + x0;
                    float* row1 = row0 + dim;
                    float* row2 = row1 + dim;
                    float* row3 = row2 + dim;
                    _mm_storeu_ps(row0, _mm256_castps256_ps128(r01));
                    _mm_storeu_ps(row1, _mm256_extractf128_ps(r01, 1));
                    _mm_storeu_ps(row2, _mm256_castps256_ps128(r23));
                    _mm_storeu_ps(row3, _mm256_extractf128_ps(r23, 1));
                }
#else
                for (uint32_t dz = 0; dz < 4; ++dz) {
                    for (uint32_t dy = 0; dy < 4; ++dy) {
                        float* row = tensor3d + (size_t)(z0 + dz) * dim * dim + (size_t)(y0 + dy) * dim + x0;
                        memcpy(row, &tile[dz * 16 + dy * 4], 4 * sizeof(float));
                    }
                }
#endif
            }
        }
    }
}
