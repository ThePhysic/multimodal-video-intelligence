#!/usr/bin/env bash
# Run with the GPU environment (or onnxruntime==1.22.0 CPU) active.
set -euo pipefail
cd "$(dirname "$0")/.."
vendor=work/native/vendor
mkdir -p "$vendor/include" "$vendor/lib"
for header in onnxruntime_c_api.h onnxruntime_cxx_api.h onnxruntime_cxx_inline.h onnxruntime_float16.h; do
    curl -fsSL --retry 3 "https://cdn.jsdelivr.net/gh/microsoft/onnxruntime@v1.22.0/include/onnxruntime/core/session/$header" -o "$vendor/include/$header"
done
headers_digest="$PWD/native/headers.sha256"
(cd "$vendor/include" && sha256sum --check "$headers_digest")
ort_dir=$(python -c 'import onnxruntime as ort; from pathlib import Path; assert ort.__version__ == "1.22.0"; print(Path(ort.__file__).parent / "capi")')
# The pip wheel ships the versioned DSO but omits its SONAME symlink.
ln -sf "$ort_dir/libonnxruntime.so.1.22.0" "$vendor/lib/libonnxruntime.so.1"
cmake -S native -B work/native/build -DCMAKE_BUILD_TYPE=Release \
    -DORT_INCLUDE="$PWD/$vendor/include" -DORT_LIBRARY="$ort_dir/libonnxruntime.so.1.22.0" \
    -DCMAKE_BUILD_RPATH="$PWD/$vendor/lib;$ort_dir"
cmake --build work/native/build --parallel 2
ctest --test-dir work/native/build --output-on-failure
