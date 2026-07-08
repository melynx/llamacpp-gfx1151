#!/usr/bin/env bash
set -uo pipefail
ts(){ date -u +%H:%M:%S; }
export DEBIAN_FRONTEND=noninteractive
echo "=== [$(ts)] START multiarch llama.cpp build (gfx1151;gfx1200;gfx1201) ==="

echo "=== [$(ts)] apt deps ==="
apt-get update -qq && apt-get install -y -qq cmake ninja-build git curl wget unzip python3 ca-certificates build-essential file || { echo FATAL apt; exit 1; }

cd /work
echo "=== [$(ts)] resolve latest ROCm multiarch tarball ==="
TB=$(curl -s https://rocm.nightlies.amd.com/tarball-multi-arch/ | grep -oE 'therock-dist-linux-multiarch-[0-9][^"<> ]*\.tar\.gz' | grep -v tests | sort -u | tail -1)
echo "tarball: $TB"; [ -n "$TB" ] || { echo FATAL no-tarball; exit 1; }
if [ ! -f "$TB" ]; then echo "=== [$(ts)] downloading ROCm SDK ==="; curl -L --retry 3 --retry-delay 5 -o "$TB" "https://rocm.nightlies.amd.com/tarball-multi-arch/$TB" || { echo FATAL download; exit 1; }; fi
ls -lh "$TB"

echo "=== [$(ts)] extract ROCm ==="
rm -rf /work/rocm && mkdir -p /work/rocm
tar -xzf "$TB" -C /work/rocm --strip-components=1 || { echo FATAL extract; exit 1; }
ln -sfn /work/rocm /opt/rocm
export HIP_PATH=/opt/rocm ROCM_PATH=/opt/rocm HIP_PLATFORM=amd
export PATH=/opt/rocm/bin:/opt/rocm/llvm/bin:$PATH
export LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib64:/opt/rocm/llvm/lib
echo "clang: $(/opt/rocm/llvm/bin/clang --version 2>&1 | head -1)"
echo "=== rocBLAS kernels present for our archs (sanity) ==="
ls /opt/rocm/lib/rocblas/library/ 2>/dev/null | grep -oE 'gfx(1151|1200|1201)' | sort | uniq -c || echo "WARN no arch-tagged rocblas files"

echo "=== [$(ts)] clone llama.cpp master ==="
rm -rf /work/llama.cpp
git clone --depth 1 https://github.com/ggml-org/llama.cpp /work/llama.cpp || { echo FATAL clone; exit 1; }
cd /work/llama.cpp
echo "llama.cpp commit: $(git rev-parse --short HEAD)  $(git log -1 --format=%s)"
mkdir build && cd build

echo "=== [$(ts)] cmake configure ==="
cmake .. -G Ninja \
  -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_CXX_FLAGS="-I/opt/rocm/include" -DCMAKE_BUILD_TYPE=Release \
  -DGPU_TARGETS="gfx1151;gfx1200;gfx1201" \
  -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=OFF -DGGML_HIP=ON -DGGML_OPENMP=OFF \
  -DGGML_CUDA_FORCE_CUBLAS=OFF -DGGML_RPC=ON -DGGML_HIP_ROCWMMA_FATTN=OFF \
  -DGGML_NATIVE=OFF -DGGML_STATIC=OFF -DCMAKE_SYSTEM_NAME=Linux || { echo FATAL cmake; exit 1; }

echo "=== [$(ts)] BUILD (long) ==="
cmake --build . -j"$(nproc)" || { echo FATAL build; exit 1; }
BIN=/work/llama.cpp/build/bin
test -f "$BIN/llama-server" || { echo FATAL no-llama-server; exit 1; }
echo "=== [$(ts)] build complete ==="

echo "=== bundle rocblas/hipblaslt tensile libraries ==="
mkdir -p "$BIN/rocblas" && cp -r /opt/rocm/lib/rocblas/library "$BIN/rocblas/library"
mkdir -p "$BIN/hipblaslt" && cp -r /opt/rocm/lib/hipblaslt/library "$BIN/hipblaslt/library"

echo "=== [$(ts)] gather shared libs (self-contained) ==="
cd "$BIN"
for i in $(seq 1 100); do
  err=$(LD_LIBRARY_PATH="$BIN" ./llama-server --version 2>&1 >/dev/null || true)
  miss=$(echo "$err" | grep -oE 'error while loading shared libraries: [^:]+' | sed 's/.*: //' | head -1)
  [ -z "$miss" ] && { echo "libs resolved after $((i-1)) copies"; break; }
  src=$(find /opt/rocm -name "$miss" -print -quit 2>/dev/null)
  [ -z "$src" ] && { echo "FATAL missing $miss"; exit 1; }
  cp "$src" "$BIN/"; echo "  + $miss"
done
echo "=== llama-server --version ==="; LD_LIBRARY_PATH="$BIN" ./llama-server --version 2>&1 | head -4 || true

echo "=== [$(ts)] package artifact ==="
cd "$BIN"; ART=/work/llama-multiarch-gfx1151-gfx120X.tar.gz
tar -czf "$ART" .
ls -lh "$ART"
echo "binaries:"; ls -1 "$BIN" | grep -E '^llama-' | tr '\n' ' '; echo
echo "so count: $(ls -1 "$BIN"/*.so* 2>/dev/null | wc -l)"
echo "=== [$(ts)] ALL DONE ==="
