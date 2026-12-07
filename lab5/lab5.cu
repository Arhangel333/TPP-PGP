#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256
#define NUM_BLOCKS 1024
#define HIST_SIZE 256
#define SCAN_SIZE 256
#define PAD_SIZE (SCAN_SIZE / 32)

#define CSC(call)                                                       \
do {                                                                    \
    cudaError_t res = call;                                             \
    if (res != cudaSuccess) {                                           \
        fprintf(stderr, "ERROR in %s:%d. Message: %s\n",                \
                __FILE__, __LINE__, cudaGetErrorString(res));           \
        exit(0);                                                        \
    }                                                                   \
} while(0)

__global__ void histogram_kernel(const unsigned char* input, int* global_hist, int n) {
    __shared__ int shared_hist[HIST_SIZE];

    for (int i = threadIdx.x; i < HIST_SIZE; i += BLOCK_SIZE) {
        shared_hist[i] = 0;
    }
    __syncthreads();

    int idx = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    int stride = gridDim.x * BLOCK_SIZE;

    for (int i = idx; i < n; i += stride) {
        atomicAdd(&shared_hist[input[i]], 1);
    }
    __syncthreads();

    for (int i = threadIdx.x; i < HIST_SIZE; i += BLOCK_SIZE) {
        atomicAdd(&global_hist[i], shared_hist[i]);
    }
}

__global__ void blelloch_scan_kernel(int* data) {
    __shared__ int sdata[SCAN_SIZE + PAD_SIZE];

    int tid = threadIdx.x;

    if (tid < SCAN_SIZE) {
        sdata[tid + tid / 32] = data[tid];
    }
    __syncthreads();

    for (int stride = 1; stride < SCAN_SIZE; stride *= 2) {
        if (tid < SCAN_SIZE / (2 * stride)) {
            int ai = (2 * tid + 1) * stride - 1;
            int bi = (2 * tid + 2) * stride - 1;
            sdata[bi + bi / 32] += sdata[ai + ai / 32];
        }
        __syncthreads();
    }

    if (tid == 0) {
        int last = SCAN_SIZE - 1;
        sdata[last + last / 32] = 0;
    }
    __syncthreads();

    for (int stride = SCAN_SIZE / 2; stride > 0; stride /= 2) {
        if (tid < SCAN_SIZE / (2 * stride)) {
            int ai = (2 * tid + 1) * stride - 1;
            int bi = (2 * tid + 2) * stride - 1;
            int ai_idx = ai + ai / 32;
            int bi_idx = bi + bi / 32;
            int temp = sdata[ai_idx];
            sdata[ai_idx] = sdata[bi_idx];
            sdata[bi_idx] += temp;
        }
        __syncthreads();
    }

    if (tid < SCAN_SIZE) {
        data[tid] = sdata[tid + tid / 32];
    }
}

__global__ void scatter_kernel(const unsigned char* input, unsigned char* output,
                               int* offsets, int n) {
    int idx = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    int stride = gridDim.x * BLOCK_SIZE;

    for (int i = idx; i < n; i += stride) {
        unsigned char val = input[i];
        int pos = atomicAdd(&offsets[val], 1);
        output[pos] = val;
    }
}

int main() {
    int n;
    fread(&n, sizeof(int), 1, stdin);

    unsigned char* h_input = (unsigned char*)malloc(n);
    fread(h_input, sizeof(unsigned char), n, stdin);

    unsigned char *d_input, *d_output;
    int *d_hist;

    CSC(cudaMalloc(&d_input, n * sizeof(unsigned char)));
    CSC(cudaMalloc(&d_output, n * sizeof(unsigned char)));
    CSC(cudaMalloc(&d_hist, HIST_SIZE * sizeof(int)));
    CSC(cudaMemset(d_hist, 0, HIST_SIZE * sizeof(int)));

    CSC(cudaMemcpy(d_input, h_input, n * sizeof(unsigned char), cudaMemcpyHostToDevice));

    histogram_kernel<<<NUM_BLOCKS, BLOCK_SIZE>>>(d_input, d_hist, n);
    CSC(cudaGetLastError());
    CSC(cudaDeviceSynchronize());

    blelloch_scan_kernel<<<1, SCAN_SIZE>>>(d_hist);
    CSC(cudaGetLastError());
    CSC(cudaDeviceSynchronize());

    scatter_kernel<<<NUM_BLOCKS, BLOCK_SIZE>>>(d_input, d_output, d_hist, n);
    CSC(cudaGetLastError());
    CSC(cudaDeviceSynchronize());

    unsigned char* h_output = (unsigned char*)malloc(n);
    CSC(cudaMemcpy(h_output, d_output, n * sizeof(unsigned char), cudaMemcpyDeviceToHost));

    fwrite(h_output, sizeof(unsigned char), n, stdout);

    free(h_input);
    free(h_output);
    CSC(cudaFree(d_input));
    CSC(cudaFree(d_output));
    CSC(cudaFree(d_hist));

    return 0;
}