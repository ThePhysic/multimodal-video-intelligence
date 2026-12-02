// Exercise precisely the CUDA indexing and arithmetic implementation under
// host address/undefined-behavior sanitizers with hardware scheduling emulated.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#define __device__
#define __global__
#define __forceinline__ inline
struct Dim { unsigned x; };
static Dim blockIdx, blockDim, threadIdx;
struct alignas(4) uchar4 { unsigned char x,y,z,w; };
struct alignas(16) float4 { float x,y,z,w; };
static float4 make_float4(float x, float y, float z, float w) { return {x,y,z,w}; }
#include "../../p3/backends_preprocess.cu"

int main() {
    for (unsigned n : {1U, 2U, 3U, 4U, 5U, 255U, 256U, 257U, 1023U, 1024U, 1025U, 32768U, 524288U}) {
        std::vector<unsigned char> rgb(3*n);
        for (unsigned i = 0; i < rgb.size(); ++i) rgb[i] = (17*i+3) % 256;
        for (unsigned width : {1U, 4U}) {
            std::vector<float> output(n, -1);
            blockDim.x = 256;
            for (blockIdx.x = 0; blockIdx.x < (n+256*width-1)/(256*width); ++blockIdx.x)
                for (threadIdx.x = 0; threadIdx.x < blockDim.x; ++threadIdx.x)
                    (width == 4 ? gray_four : gray_scalar)(rgb.data(), output.data(), n);
            for (unsigned i = 0; i < n; ++i) {
                const double expected = (rgb[3*i] + rgb[3*i+1] + rgb[3*i+2]) / 765.0;
                if (std::abs(output[i]-expected) > 1e-7) return 1;
            }
        }
    }
    std::puts("26 kernel shape/variant combinations passed");
}
