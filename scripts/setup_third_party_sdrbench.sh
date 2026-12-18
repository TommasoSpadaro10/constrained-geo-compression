#!/usr/bin/env bash
# Reproducible bootstrap for Official Third-Party DOE Lossy Compressors (LLNL ZFP + Argonne SZ3)
# and Official SDRBench Hurricane-ISABEL 3D Atmospheric Fields (100x500x500 float32).
# Respects hyperuranion-dev RAM policy (-j2 max parallelism).

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TP_DIR="${ROOT_DIR}/third_party"
PREFIX_DIR="${TP_DIR}/install"
DATA_DIR="${ROOT_DIR}/datasets/sdrbench_isabel"

mkdir -p "${TP_DIR}" "${PREFIX_DIR}" "${DATA_DIR}"

# 1. Official Lawrence Livermore National Laboratory ZFP (https://github.com/LLNL/zfp)
if [ ! -f "${PREFIX_DIR}/include/zfp.h" ]; then
    echo "[third_party] Cloning & building official LLNL/zfp (-j2) ..."
    if [ ! -d "${TP_DIR}/zfp" ]; then
        git clone --depth 1 https://github.com/LLNL/zfp.git "${TP_DIR}/zfp"
    fi
    cmake -S "${TP_DIR}/zfp" -B "${TP_DIR}/zfp/build" \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=OFF \
        -DBUILD_UTILITIES=OFF \
        -DBUILD_TESTING=OFF \
        -DZFP_WITH_OPENMP=ON \
        -DCMAKE_INSTALL_PREFIX="${PREFIX_DIR}"
    cmake --build "${TP_DIR}/zfp/build" -j2
    cmake --install "${TP_DIR}/zfp/build"
fi

# 2. Official Argonne National Laboratory SZ3 (https://github.com/szcompressor/SZ3)
if [ ! -f "${PREFIX_DIR}/include/SZ3/api/sz.hpp" ]; then
    echo "[third_party] Cloning & installing official szcompressor/SZ3 (-j2) ..."
    if [ ! -d "${TP_DIR}/SZ3" ]; then
        git clone --depth 1 https://github.com/szcompressor/SZ3.git "${TP_DIR}/SZ3"
    fi
    cmake -S "${TP_DIR}/SZ3" -B "${TP_DIR}/SZ3/build" \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_H5Z_FILTER=OFF \
        -DBUILD_SZ3_BINARY=OFF \
        -DBUILD_TESTING=OFF \
        -DCMAKE_INSTALL_PREFIX="${PREFIX_DIR}"
    cmake --build "${TP_DIR}/SZ3/build" -j2
    cmake --install "${TP_DIR}/SZ3/build"
fi

# 3. Official SDRBench Hurricane-ISABEL 100x500x500 float32 fields (Hugging Face official sdrbench mirror)
#     Note: Hurricane-ISABEL raw files have rare land-mask sentinel values (-99999 / 1e35) in Pf48/TCf48;
#    SDRBench provides both raw & cleaned/standard fields; we fetch official raw 100x500x500 .bin.f32 files.
HF_BASE="https://huggingface.co/datasets/sdrbench/hurricane-isabel/resolve/main/100x500x500"
FIELDS=(
    "Uf48.bin.f32"
    "Vf48.bin.f32"
    "QCLOUDf48.bin.f32"
    "TCf48.bin.f32"
    "QVAPORf48.bin.f32"
    "CLOUDf48.bin.f32"
)

for f in "${FIELDS[@]}"; do
    dst="${DATA_DIR}/${f}"
    if [ ! -f "${dst}" ] || [ "$(stat -c%s "${dst}")" -lt 99000000 ]; then
        echo "[sdrbench] Downloading official Hurricane-ISABEL 3D field: ${f} (100 MB) ..."
        curl -sL --fail "${HF_BASE}/${f}" -o "${dst}"
    fi
done

echo "[setup] Official ZFP + SZ3 + SDRBench Hurricane-ISABEL ready in ${PREFIX_DIR} and ${DATA_DIR}"
ls -lh "${PREFIX_DIR}/include/zfp.h" "${PREFIX_DIR}/include/SZ3/api/sz.hpp" "${DATA_DIR}"
