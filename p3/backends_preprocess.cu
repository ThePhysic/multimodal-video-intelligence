// Packed THWC RGB to T,H,W normalized grayscale, with T used as model channels.
// CUDA C++ compiled for the device's compute capability with NVRTC.
__device__ __forceinline__ float gray(unsigned char r, unsigned char g, unsigned char b) {
    return (r + g + b) / 765.0f;
}
extern "C" __global__ void gray_scalar(const unsigned char* __restrict__ rgb,
                                      float* __restrict__ dst, unsigned long long n) {
    const unsigned long long i = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = gray(rgb[3*i], rgb[3*i+1], rgb[3*i+2]);
}
extern "C" __global__ void gray_four(const unsigned char* __restrict__ rgb,
                                    float* __restrict__ dst, unsigned long long n) {
    const unsigned long long i = 4 * (static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x);
    if (i + 4 <= n) {
        // Four RGB pixels span three aligned 32-bit packed words and one float4 output.
        const uchar4* words = reinterpret_cast<const uchar4*>(rgb + 3*i);
        const uchar4 a = words[0], b = words[1], c = words[2];
        *reinterpret_cast<float4*>(dst+i) = make_float4(gray(a.x,a.y,a.z), gray(a.w,b.x,b.y),
                                                        gray(b.z,b.w,c.x), gray(c.y,c.z,c.w));
    } else {
        for (unsigned long long p = i; p < n; ++p)
            dst[p] = gray(rgb[3*p], rgb[3*p+1], rgb[3*p+2]);
    }
}
