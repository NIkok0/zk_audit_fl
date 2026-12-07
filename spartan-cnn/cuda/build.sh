#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
build="$root/target/cuda-msm"
mkdir -p "$build"
nvcc=${NVCC:-nvcc}
if ! command -v "$nvcc" >/dev/null; then
  echo "Set NVCC or add the CUDA toolkit bin directory to PATH." >&2
  exit 1
fi

checkout() {
  local directory=$1 repository=$2 revision=$3
  if [[ ! -d "$directory/.git" ]]; then
    git init -q "$directory"
  fi
  if [[ $(git -C "$directory" rev-parse HEAD 2>/dev/null || true) != "$revision" ]]; then
    git -C "$directory" fetch --depth 1 "$repository" "$revision"
    git -C "$directory" checkout -q --detach FETCH_HEAD
  fi
  [[ $(git -C "$directory" rev-parse HEAD) == "$revision" ]]
}

sppark="$build/sppark"
blst="$build/blst"
checkout "$sppark" https://github.com/zz-sol/sppark.git a05f76c07b36069b003036ce843d5b7aabb2e055
checkout "$blst" https://github.com/supranational/blst.git 6d960cd05d6fe2b5bc9ba161edf0c1a131b87c4c
(cd "$blst" && ./build.sh)
"$nvcc" -std=c++17 -arch="${CUDA_ARCH:-native}" -shared -Xcompiler -fPIC -D__ADX__ \
  -I"$sppark" -I"$blst/src" "$root/cuda/msm.cu" \
  "$blst/libblst.a" -o "$build/libspartan_cuda.tmp.so"
mv "$build/libspartan_cuda.tmp.so" "$build/libspartan_cuda.so"
printf '%s\n' "$build/libspartan_cuda.so"
