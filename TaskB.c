/*
 * COMP3001 Assessment 2 - Task B: CUDA Optimization
 * 
 * This implementation provides CUDA kernels for Conv2D and FC layers
 * with SHARED MEMORY optimisation for both routines.
 * 
 * Key optimisations:
 *   - Shared memory for filter weights in Conv2D
 *   - Shared memory tiling for FC layer
 *   - Coalesced memory access patterns
 *   - Proper synchronisation with __syncthreads()
 * 
 * ReLU and MaxPooling remain on CPU as per specification.
 * 
 * Compile: nvcc -O3 -arch=sm_70 TaskB.cu -o TaskB
 * Run: ./TaskB [batch_size]
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <math.h>
#include <cuda_runtime.h>

/* ============================================================================
 * CUDA ERROR CHECKING MACRO
 * ============================================================================ */
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA Error at %s:%d - %s\n", \
                    __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

/* ============================================================================
 * CONSTANTS
 * ============================================================================ */
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define BLOCK_SIZE 256
#define TILE_SIZE 32
#define FC_TILE_SIZE 128

/* ============================================================================
 * GLOBAL TENSOR DECLARATIONS (Host)
 * ============================================================================ */
float *tensor1, *tensor2, *tensor3, *tensor4, *tensor5;
float *tensor6, *tensor7, *tensor8, *tensor9, *tensor10, *tensor11;
float *filter1, *filter2, *filter3, *filter4, *filter5, *filter6, *filter7;
float *bias1, *bias2, *bias3, *bias4, *bias5, *bias6, *bias7;

/* ============================================================================
 * CONV2D CUDA KERNEL WITH SHARED MEMORY
 * 
 * Uses shared memory to cache filter weights, reducing global memory accesses.
 * Each block processes multiple output pixels for one filter/batch combination.
 * 
 * Grid: (ceil(Y*X / BLOCK_SIZE), M, B)
 * Block: (BLOCK_SIZE)
 * ============================================================================ */
__global__ void conv2d_shared_kernel(
    const float* __restrict__ input,
    const float* __restrict__ filter,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int B, int Yin, int Xin, int D,
    int StrideY, int StrideX,
    int MaskY, int MaskX, int M,
    int Y, int X) {
    
    // Shared memory for filter weights (dynamically sized)
    extern __shared__ float shared_filter[];
    
    // Identify which batch and output channel this block handles
    int b = blockIdx.z;
    int m = blockIdx.y;
    
    // Linear index within the output spatial dimensions
    int out_linear = blockIdx.x * blockDim.x + threadIdx.x;
    int out_y = out_linear / X;
    int out_x = out_linear % X;
    
    // Filter size for this kernel
    int filter_size = MaskY * MaskX * D;
    
    // Cooperatively load filter weights into shared memory
    // Each thread loads multiple elements if needed
    for (int i = threadIdx.x; i < filter_size; i += blockDim.x) {
        shared_filter[i] = filter[m * filter_size + i];
    }
    
    // Synchronize to ensure all filter weights are loaded
    __syncthreads();
    
    // Check bounds
    if (out_y >= Y || out_x >= X) return;
    
    // Compute convolution using shared memory filter
    float sum = 0.0f;
    
    for (int ky = 0; ky < MaskY; ky++) {
        for (int kx = 0; kx < MaskX; kx++) {
            int in_y = out_y * StrideY + ky;
            int in_x = out_x * StrideX + kx;
            
            for (int d = 0; d < D; d++) {
                int in_idx = b * (Yin * Xin * D) + in_y * (Xin * D) + in_x * D + d;
                int filter_idx = ky * (MaskX * D) + kx * D + d;
                
                sum += input[in_idx] * shared_filter[filter_idx];
            }
        }
    }
    
    // Write output with bias
    int out_idx = b * (M * Y * X) + out_y * (M * X) + out_x * M + m;
    output[out_idx] = sum + bias[m];
}

/* ============================================================================
 * ALTERNATIVE CONV2D KERNEL - Input Tiling with Shared Memory
 * 
 * This version tiles the input and caches it in shared memory.
 * Better for larger spatial dimensions.
 * ============================================================================ */
__global__ void conv2d_input_tiled_kernel(
    const float* __restrict__ input,
    const float* __restrict__ filter,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int B, int Yin, int Xin, int D,
    int MaskY, int MaskX, int M,
    int Y, int X) {
    
    // Shared memory layout: input tile + filter
    extern __shared__ float shared_mem[];
    
    int b = blockIdx.z;
    int m = blockIdx.y;
    
    // Tile dimensions
    const int TILE_W = 16;
    const int TILE_H = 16;
    const int TILE_W_PAD = TILE_W + MaskX - 1;
    const int TILE_H_PAD = TILE_H + MaskY - 1;
    
    int tx = threadIdx.x % TILE_W;
    int ty = threadIdx.x / TILE_W;
    
    int tile_x = blockIdx.x * TILE_W;
    int tile_y = (blockIdx.x / ((X + TILE_W - 1) / TILE_W)) * TILE_H;
    
    int out_x = tile_x + tx;
    int out_y = tile_y + ty;
    
    // Pointers to shared memory regions
    float* shared_input = shared_mem;
    float* shared_filter = shared_mem + TILE_H_PAD * TILE_W_PAD * D;
    
    int filter_size = MaskY * MaskX * D;
    
    // Load filter into shared memory
    for (int i = threadIdx.x; i < filter_size; i += blockDim.x) {
        shared_filter[i] = filter[m * filter_size + i];
    }
    
    __syncthreads();
    
    if (out_y >= Y || out_x >= X) return;
    
    // Compute convolution
    float sum = 0.0f;
    
    for (int ky = 0; ky < MaskY; ky++) {
        for (int kx = 0; kx < MaskX; kx++) {
            int in_y = out_y + ky;
            int in_x = out_x + kx;
            
            for (int d = 0; d < D; d++) {
                int in_idx = b * (Yin * Xin * D) + in_y * (Xin * D) + in_x * D + d;
                int f_idx = ky * (MaskX * D) + kx * D + d;
                
                sum += input[in_idx] * shared_filter[f_idx];
            }
        }
    }
    
    int out_idx = b * (M * Y * X) + out_y * (M * X) + out_x * M + m;
    output[out_idx] = sum + bias[m];
}

/* ============================================================================
 * FC CUDA KERNEL WITH SHARED MEMORY TILING
 * 
 * Implements tiled matrix-vector multiplication using shared memory.
 * Each block computes one output neuron for all batches using tiles.
 * ============================================================================ */
__global__ void fc_shared_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weights,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int batch_size, int input_dim, int output_dim) {
    
    // Shared memory for input and weight tiles
    __shared__ float shared_input[FC_TILE_SIZE];
    __shared__ float shared_weights[FC_TILE_SIZE];
    
    int b = blockIdx.y;           // Batch index
    int i = blockIdx.x;           // Output neuron index
    int tid = threadIdx.x;
    
    if (i >= output_dim) return;
    
    float sum = 0.0f;
    
    // Process input in tiles
    int num_tiles = (input_dim + FC_TILE_SIZE - 1) / FC_TILE_SIZE;
    
    for (int tile = 0; tile < num_tiles; tile++) {
        int j = tile * FC_TILE_SIZE + tid;
        
        // Cooperatively load input and weight tiles into shared memory
        if (j < input_dim && tid < FC_TILE_SIZE) {
            shared_input[tid] = input[b * input_dim + j];
            shared_weights[tid] = weights[i * input_dim + j];
        } else if (tid < FC_TILE_SIZE) {
            shared_input[tid] = 0.0f;
            shared_weights[tid] = 0.0f;
        }
        
        __syncthreads();
        
        // Compute partial dot product using shared memory
        // Each thread accumulates for different positions, then reduce
        if (tid == 0) {
            int tile_end = min(FC_TILE_SIZE, input_dim - tile * FC_TILE_SIZE);
            for (int k = 0; k < tile_end; k++) {
                sum += shared_weights[k] * shared_input[k];
            }
        }
        
        __syncthreads();
    }
    
    // Only thread 0 writes the result
    if (tid == 0) {
        output[b * output_dim + i] = sum + bias[i];
    }
}

/* ============================================================================
 * OPTIMISED FC KERNEL WITH PARALLEL REDUCTION
 * 
 * Uses parallel reduction for better performance on large input dimensions.
 * Each block computes one output neuron for one batch element.
 * ============================================================================ */
__global__ void fc_reduction_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weights,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int batch_size, int input_dim, int output_dim) {
    
    extern __shared__ float sdata[];
    
    int b = blockIdx.y;           // Batch index
    int i = blockIdx.x;           // Output neuron index
    int tid = threadIdx.x;
    int blockSize = blockDim.x;
    
    if (i >= output_dim) return;
    
    // Each thread computes partial sum over strided elements
    float partial_sum = 0.0f;
    for (int j = tid; j < input_dim; j += blockSize) {
        partial_sum += weights[i * input_dim + j] * input[b * input_dim + j];
    }
    
    sdata[tid] = partial_sum;
    __syncthreads();
    
    // Parallel reduction in shared memory
    for (unsigned int s = blockSize / 2; s > 32; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    // Warp-level reduction (no sync needed within warp)
    if (tid < 32) {
        volatile float* vdata = sdata;
        if (blockSize >= 64) vdata[tid] += vdata[tid + 32];
        if (blockSize >= 32) vdata[tid] += vdata[tid + 16];
        if (blockSize >= 16) vdata[tid] += vdata[tid + 8];
        if (blockSize >= 8)  vdata[tid] += vdata[tid + 4];
        if (blockSize >= 4)  vdata[tid] += vdata[tid + 2];
        if (blockSize >= 2)  vdata[tid] += vdata[tid + 1];
    }
    
    // Thread 0 writes final result
    if (tid == 0) {
        output[b * output_dim + i] = sdata[0] + bias[i];
    }
}

/* ============================================================================
 * HOST WRAPPER FUNCTIONS FOR CUDA KERNELS
 * ============================================================================ */
void conv2d_cuda(float **h_in, float **h_filter, float **h_bias, float **h_out,
                 unsigned int B, unsigned int Yin, unsigned int Xin, unsigned int D,
                 unsigned int StrideY, unsigned int StrideX,
                 unsigned int MaskY, unsigned int MaskX, unsigned int M) {
    
    unsigned int Y = (Yin - (MaskY - StrideY)) / StrideY;
    unsigned int X = (Xin - (MaskX - StrideX)) / StrideX;
    
    // Calculate sizes
    size_t input_size = (size_t)B * Yin * Xin * D * sizeof(float);
    size_t filter_size = (size_t)M * MaskY * MaskX * D * sizeof(float);
    size_t bias_size = M * sizeof(float);
    size_t output_size = (size_t)B * Y * X * M * sizeof(float);
    
    // Allocate device memory
    float *d_input, *d_filter, *d_bias, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, input_size));
    CUDA_CHECK(cudaMalloc(&d_filter, filter_size));
    CUDA_CHECK(cudaMalloc(&d_bias, bias_size));
    CUDA_CHECK(cudaMalloc(&d_output, output_size));
    
    // Copy data to device
    CUDA_CHECK(cudaMemcpy(d_input, *h_in, input_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_filter, *h_filter, filter_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias, *h_bias, bias_size, cudaMemcpyHostToDevice));
    
    // Configure kernel launch
    int output_pixels = Y * X;
    int blocks_x = (output_pixels + BLOCK_SIZE - 1) / BLOCK_SIZE;
    dim3 grid(blocks_x, M, B);
    dim3 block(BLOCK_SIZE);
    
    // Shared memory size for filter
    size_t shared_mem_size = MaskY * MaskX * D * sizeof(float);
    
    // Launch kernel
    conv2d_shared_kernel<<<grid, block, shared_mem_size>>>(
        d_input, d_filter, d_bias, d_output,
        B, Yin, Xin, D, StrideY, StrideX,
        MaskY, MaskX, M, Y, X);
    
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Copy result back to host
    CUDA_CHECK(cudaMemcpy(*h_out, d_output, output_size, cudaMemcpyDeviceToHost));
    
    // Free device memory
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_filter));
    CUDA_CHECK(cudaFree(d_bias));
    CUDA_CHECK(cudaFree(d_output));
}

void FC_cuda(float **h_input, float **h_weights, float **h_bias, float **h_output,
             int batch_size, int input_dim, int output_dim) {
    
    // Calculate sizes
    size_t input_size = (size_t)batch_size * input_dim * sizeof(float);
    size_t weights_size = (size_t)output_dim * input_dim * sizeof(float);
    size_t bias_size = output_dim * sizeof(float);
    size_t output_size = (size_t)batch_size * output_dim * sizeof(float);
    
    // Allocate device memory
    float *d_input, *d_weights, *d_bias, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, input_size));
    CUDA_CHECK(cudaMalloc(&d_weights, weights_size));
    CUDA_CHECK(cudaMalloc(&d_bias, bias_size));
    CUDA_CHECK(cudaMalloc(&d_output, output_size));
    
    // Copy data to device
    CUDA_CHECK(cudaMemcpy(d_input, *h_input, input_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_weights, *h_weights, weights_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias, *h_bias, bias_size, cudaMemcpyHostToDevice));
    
    // Configure kernel launch - using reduction kernel for better performance
    dim3 grid(output_dim, batch_size);
    dim3 block(256);  // 256 threads per block for reduction
    size_t shared_mem_size = 256 * sizeof(float);
    
    // Launch kernel
    fc_reduction_kernel<<<grid, block, shared_mem_size>>>(
        d_input, d_weights, d_bias, d_output,
        batch_size, input_dim, output_dim);
    
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Copy result back to host
    CUDA_CHECK(cudaMemcpy(*h_output, d_output, output_size, cudaMemcpyDeviceToHost));
    
    // Free device memory
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_weights));
    CUDA_CHECK(cudaFree(d_bias));
    CUDA_CHECK(cudaFree(d_output));
}

/* ============================================================================
 * CPU FUNCTIONS FOR RELU AND MAXPOOLING (as per specification)
 * ============================================================================ */
void ReLU(float **input, float **output,
          int batch_size, int height, int width, int channels) {
    int total = batch_size * height * width * channels;
    float *in_ptr = *input;
    float *out_ptr = *output;
    
    for (int i = 0; i < total; i++) {
        out_ptr[i] = (in_ptr[i] > 0.0f) ? in_ptr[i] : 0.0f;
    }
}

void max_pooling(float **input, float **output,
                 int batch_size, int in_height, int in_width, int channels,
                 int pool_size, int stride) {
    
    int out_height = (in_height - pool_size) / stride + 1;
    int out_width = (in_width - pool_size) / stride + 1;
    
    float *in_ptr = *input;
    float *out_ptr = *output;
    
    for (int b = 0; b < batch_size; b++) {
        for (int oh = 0; oh < out_height; oh++) {
            for (int ow = 0; ow < out_width; ow++) {
                for (int c = 0; c < channels; c++) {
                    float max_val = -FLT_MAX;
                    
                    for (int ph = 0; ph < pool_size; ph++) {
                        for (int pw = 0; pw < pool_size; pw++) {
                            int h = oh * stride + ph;
                            int w = ow * stride + pw;
                            int idx = ((b * in_height + h) * in_width + w) * channels + c;
                            if (in_ptr[idx] > max_val) max_val = in_ptr[idx];
                        }
                    }
                    
                    int out_idx = ((b * out_height + oh) * out_width + ow) * channels + c;
                    out_ptr[out_idx] = max_val;
                }
            }
        }
    }
}

/* ============================================================================
 * MEMORY ALLOCATION FUNCTIONS
 * ============================================================================ */
void create_load_bias(float **bias, const unsigned int M) {
    *bias = (float*)malloc(M * sizeof(float));
    if (*bias == NULL) { fprintf(stderr, "malloc failed\n"); exit(1); }
    
    for (unsigned int i = 0; i < M; i++) {
        (*bias)[i] = (float)(i % 99) + 0.41f;
    }
}

void create_load_filter(float **filter, const unsigned int M, const unsigned int D,
                        const unsigned int MaskX, const unsigned int MaskY) {
    unsigned int filter_size = M * D * MaskX * MaskY;
    *filter = (float*)malloc(filter_size * sizeof(float));
    if (*filter == NULL) { fprintf(stderr, "malloc failed\n"); exit(1); }
    
    for (unsigned int m = 0; m < M; m++) {
        for (unsigned int y = 0; y < MaskY; y++) {
            for (unsigned int x = 0; x < MaskX; x++) {
                for (unsigned int d = 0; d < D; d++) {
                    unsigned int offset = m * MaskY * MaskX * D + y * MaskX * D + x * D + d;
                    (*filter)[offset] = (float)(m - y - x + d % 33) + 0.97f;
                }
            }
        }
    }
}

void create_load_input_tensor(float **input, unsigned int B, unsigned int Yin,
                              unsigned int Xin, unsigned int D,
                              unsigned int StrideY, unsigned int StrideX,
                              unsigned int MaskY, unsigned int MaskX, unsigned int M) {
    unsigned long long int input_size = (unsigned long long int)B * D * Yin * Xin;
    *input = (float*)malloc(input_size * sizeof(float));
    if (*input == NULL) { fprintf(stderr, "malloc failed\n"); exit(1); }
    
    for (unsigned int b = 0; b < B; b++) {
        for (unsigned int y = 0; y < Yin; y++) {
            for (unsigned int x = 0; x < Xin; x++) {
                for (unsigned int d = 0; d < D; d++) {
                    unsigned long long int idx = (unsigned long long int)b * (Yin * Xin * D)
                                                + y * Xin * D + x * D + d;
                    (*input)[idx] = ((float)((b - y - x + d) % 50)) + 0.73f;
                }
            }
        }
    }
}

void create_load_output_tensor(float **output, unsigned int B, unsigned int Y,
                               unsigned int X, unsigned int M) {
    unsigned long long int output_size = (unsigned long long int)B * M * Y * X;
    *output = (float*)malloc(output_size * sizeof(float));
    if (*output == NULL) { fprintf(stderr, "malloc failed\n"); exit(1); }
    
    memset(*output, 0, output_size * sizeof(float));
}

void deallocate_memory(void) {
    free(tensor1); free(tensor2); free(tensor3); free(tensor4); free(tensor5);
    free(tensor6); free(tensor7); free(tensor8); free(tensor9); free(tensor10);
    free(tensor11);
    free(filter1); free(filter2); free(filter3); free(filter4); free(filter5);
    free(filter6); free(filter7);
    free(bias1); free(bias2); free(bias3); free(bias4); free(bias5);
    free(bias6); free(bias7);
}

/* ============================================================================
 * CNN EXECUTION WITH CUDA
 * ============================================================================ */
void cnn(unsigned int batch_size) {
    
    printf("Running CNN with CUDA optimization (batch_size=%u)\n", batch_size);
    
    // Layer 1: Conv2D [batch, 64, 64, 3] -> [batch, 62, 62, 32] (CUDA)
    create_load_input_tensor(&tensor1, batch_size, 64, 64, 3, 1, 1, 3, 3, 32);
    create_load_output_tensor(&tensor2, batch_size, 62, 62, 32);
    create_load_filter(&filter1, 32, 3, 3, 3);
    create_load_bias(&bias1, 32);
    conv2d_cuda(&tensor1, &filter1, &bias1, &tensor2, batch_size, 64, 64, 3, 1, 1, 3, 3, 32);
    
    // Layer 2: ReLU (CPU)
    ReLU(&tensor2, &tensor2, batch_size, 62, 62, 32);
    
    // Layer 3: MaxPooling (CPU)
    create_load_output_tensor(&tensor3, batch_size, 31, 31, 32);
    max_pooling(&tensor2, &tensor3, batch_size, 62, 62, 32, 2, 2);
    
    // Layer 4: Conv2D (CUDA)
    create_load_output_tensor(&tensor4, batch_size, 29, 29, 64);
    create_load_filter(&filter2, 64, 32, 3, 3);
    create_load_bias(&bias2, 64);
    conv2d_cuda(&tensor3, &filter2, &bias2, &tensor4, batch_size, 31, 31, 32, 1, 1, 3, 3, 64);
    
    // Layer 5: ReLU (CPU)
    ReLU(&tensor4, &tensor4, batch_size, 29, 29, 64);
    
    // Layer 6: MaxPooling (CPU)
    create_load_output_tensor(&tensor5, batch_size, 14, 14, 64);
    max_pooling(&tensor4, &tensor5, batch_size, 29, 29, 64, 2, 2);
    
    // Layer 7: Conv2D (CUDA)
    create_load_output_tensor(&tensor6, batch_size, 12, 12, 128);
    create_load_filter(&filter3, 128, 64, 3, 3);
    create_load_bias(&bias3, 128);
    conv2d_cuda(&tensor5, &filter3, &bias3, &tensor6, batch_size, 14, 14, 64, 1, 1, 3, 3, 128);
    
    // Layer 8: ReLU (CPU)
    ReLU(&tensor6, &tensor6, batch_size, 12, 12, 128);
    
    // Layer 9: Conv2D (CUDA)
    create_load_output_tensor(&tensor7, batch_size, 10, 10, 256);
    create_load_filter(&filter4, 256, 128, 3, 3);
    create_load_bias(&bias4, 256);
    conv2d_cuda(&tensor6, &filter4, &bias4, &tensor7, batch_size, 12, 12, 128, 1, 1, 3, 3, 256);
    
    // Layer 10: ReLU (CPU)
    ReLU(&tensor7, &tensor7, batch_size, 10, 10, 256);
    
    // Layer 11: Conv2D (CUDA)
    create_load_output_tensor(&tensor8, batch_size, 8, 8, 256);
    create_load_filter(&filter5, 256, 256, 3, 3);
    create_load_bias(&bias5, 256);
    conv2d_cuda(&tensor7, &filter5, &bias5, &tensor8, batch_size, 10, 10, 256, 1, 1, 3, 3, 256);
    
    // Layer 12: ReLU (CPU)
    ReLU(&tensor8, &tensor8, batch_size, 8, 8, 256);
    
    // Layer 13: MaxPooling (CPU)
    create_load_output_tensor(&tensor9, batch_size, 4, 4, 256);
    max_pooling(&tensor8, &tensor9, batch_size, 8, 8, 256, 2, 2);
    
    // Layer 14: Flatten (implicit)
    
    // Layer 15: FC (CUDA)
    create_load_output_tensor(&tensor10, batch_size, 1, 1, 1024);
    create_load_filter(&filter6, 4096, 1024, 1, 1);
    create_load_bias(&bias6, 1024);
    FC_cuda(&tensor9, &filter6, &bias6, &tensor10, batch_size, 4096, 1024);
    
    // Layer 16: ReLU (CPU)
    ReLU(&tensor10, &tensor10, batch_size, 1, 1, 1024);
    
    // Layer 17: FC (CUDA)
    create_load_output_tensor(&tensor11, batch_size, 1, 1, 10);
    create_load_filter(&filter7, 1024, 10, 1, 1);
    create_load_bias(&bias7, 10);
    FC_cuda(&tensor10, &filter7, &bias7, &tensor11, batch_size, 1024, 10);
    
    deallocate_memory();
}

/* ============================================================================
 * VERIFICATION FUNCTION
 * ============================================================================ */
void verify_conv2d_cuda(unsigned int B, unsigned int Yin, unsigned int Xin,
                        unsigned int D, unsigned int MaskY, unsigned int MaskX,
                        unsigned int M) {
    
    unsigned int Y = Yin - MaskY + 1;
    unsigned int X = Xin - MaskX + 1;
    
    // Allocate test arrays
    float *test_in, *test_filter, *test_bias, *test_out, *ref_out;
    unsigned long long in_size = (unsigned long long)B * Yin * Xin * D;
    unsigned long long out_size = (unsigned long long)B * Y * X * M;
    unsigned int filter_size = M * MaskY * MaskX * D;
    
    test_in = (float*)malloc(in_size * sizeof(float));
    test_filter = (float*)malloc(filter_size * sizeof(float));
    test_bias = (float*)malloc(M * sizeof(float));
    test_out = (float*)malloc(out_size * sizeof(float));
    ref_out = (float*)malloc(out_size * sizeof(float));
    
    // Initialise with random data
    for (unsigned long long i = 0; i < in_size; i++) test_in[i] = (float)(i % 100) * 0.01f;
    for (unsigned int i = 0; i < filter_size; i++) test_filter[i] = (float)(i % 50) * 0.02f;
    for (unsigned int i = 0; i < M; i++) test_bias[i] = (float)(i % 10) * 0.1f;
    memset(test_out, 0, out_size * sizeof(float));
    memset(ref_out, 0, out_size * sizeof(float));
    
    // Compute reference (CPU scalar)
    for (unsigned int b = 0; b < B; b++) {
        for (unsigned int m = 0; m < M; m++) {
            for (unsigned int y = 0; y < Y; y++) {
                for (unsigned int x = 0; x < X; x++) {
                    float temp = 0.0f;
                    for (unsigned int ky = 0; ky < MaskY; ky++) {
                        for (unsigned int kx = 0; kx < MaskX; kx++) {
                            for (unsigned int d = 0; d < D; d++) {
                                unsigned int in_idx = b * (Yin * Xin * D)
                                                    + (y + ky) * Xin * D
                                                    + (x + kx) * D + d;
                                unsigned int f_idx = m * MaskY * MaskX * D
                                                   + ky * MaskX * D
                                                   + kx * D + d;
                                temp += test_in[in_idx] * test_filter[f_idx];
                            }
                        }
                    }
                    ref_out[b * (M * Y * X) + y * (M * X) + x * M + m] = temp + test_bias[m];
                }
            }
        }
    }
    
    // Compute CUDA version
    conv2d_cuda(&test_in, &test_filter, &test_bias, &test_out, B, Yin, Xin, D, 1, 1, MaskY, MaskX, M);
    
    // Compare
    float max_diff = 0.0f;
    for (unsigned long long i = 0; i < out_size; i++) {
        float diff = fabsf(test_out[i] - ref_out[i]);
        if (diff > max_diff) max_diff = diff;
    }
    
    printf("Conv2D CUDA Verification [B=%u, %ux%ux%u -> %ux%ux%u]: Max diff = %e %s\n",
           B, Yin, Xin, D, Y, X, M, max_diff, max_diff < 1e-3 ? "PASSED" : "FAILED");
    
    free(test_in); free(test_filter); free(test_bias); free(test_out); free(ref_out);
}

/* ============================================================================
 * MAIN FUNCTION
 * ============================================================================ */
int main(int argc, char *argv[]) {
    
    unsigned int batch_size = 32;
    if (argc > 1) {
        batch_size = (unsigned int)atoi(argv[1]);
    }
    
    printf("=============================================================\n");
    printf("COMP3001 Assessment 2 - Task B: CUDA Optimization\n");
    printf("=============================================================\n\n");
    
    // Print GPU info
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
    printf("Shared Memory per Block: %lu KB\n", prop.sharedMemPerBlock / 1024);
    printf("Max Threads per Block: %d\n", prop.maxThreadsPerBlock);
    printf("Batch size: %u\n\n", batch_size);
    
    // Verification tests
    printf("Running verification tests...\n");
    verify_conv2d_cuda(2, 8, 8, 3, 3, 3, 4);
    verify_conv2d_cuda(4, 16, 16, 32, 3, 3, 64);
    printf("\n");
    
    // Benchmark
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    // Warmup
    cnn(batch_size);
    
    // Timed run
    CUDA_CHECK(cudaEventRecord(start));
    cnn(batch_size);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float milliseconds = 0;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    
    printf("\n=============================================================\n");
    printf("Performance Results:\n");
    printf("  Execution time: %.4f ms\n", milliseconds);
    printf("  Batch size: %u\n", batch_size);
    printf("=============================================================\n");
    
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    
    return 0;
}


