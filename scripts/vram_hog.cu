// usage: vram_hog <MiB>   holds that much VRAM until killed
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <cuda_runtime.h>
int main(int argc, char** argv) {
    size_t mib = argc > 1 ? atol(argv[1]) : 2048;
    void* p = nullptr;
    if (cudaMalloc(&p, mib << 20) != cudaSuccess) { fprintf(stderr, "cudaMalloc failed\n"); return 1; }
    cudaMemset(p, 1, mib << 20); cudaDeviceSynchronize();
    printf("holding %zu MiB\n", mib); fflush(stdout);
    for (;;) pause();
}
