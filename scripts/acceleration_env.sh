# Source after activating the project Python environment under Linux.
# CUDA toolkit shared libraries supplied by the project's NVIDIA wheels.
p3_site=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
for p3_lib in "$p3_site"/nvidia/*/lib "$p3_site"/tensorrt_libs "$p3_site"/onnxruntime/capi; do
    if [ -d "$p3_lib" ]; then export LD_LIBRARY_PATH="$p3_lib:${LD_LIBRARY_PATH:-}"; fi
done
if [ -d "$p3_site/nvidia/cuda_runtime" ]; then export CUDA_PATH="$p3_site/nvidia/cuda_runtime"; fi
unset p3_site p3_lib
