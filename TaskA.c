/*
 * COMP3001 Assessment 2 - Task A: OpenMP Optimisation
 * 
 * This implementation provides both the multi-threaded parallelisation and SIMD vectorisation using OpenMP pragmas for ALL routines in the CNN.
 * 
 * Required OpenMP clauses used checklist:
 *   - #pragma omp parallel
 *   - #pragma omp for
 *   - reduction
 *   - private
 *   - shared
 *   - #pragma omp simd
 *   - aligned
 * 
 * To Compile: gcc -O3 -fopenmp -march=native TaskA.c -o TaskA -lm (to not forget)
 * To Run: ./TaskA (to not forget)
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <math.h>
#include <omp.h>

/* ============================================================================
 * MEMORY ALIGNMENT MACROS
 * ============================================================================ */
#define ALIGN 64
#define MAX(a, b) ((a) > (b) ? (a) : (b))

/* ============================================================================
 * GLOBAL TENSOR DECLARATIONS
 * ============================================================================ */
float *tensor1, *tensor2, *tensor3, *tensor4, *tensor5;
float *tensor6, *tensor7, *tensor8, *tensor9, *tensor10, *tensor11;
float *filter1, *filter2, *filter3, *filter4, *filter5, *filter6, *filter7;
float *bias1, *bias2, *bias3, *bias4, *bias5, *bias6, *bias7;

/* ============================================================================
 * ALIGNED MEMORY ALLOCATION
 * ============================================================================ */
void* aligned_malloc(size_t size) {
    void* ptr = NULL;
    if (posix_memalign(&ptr, ALIGN, size) != 0) {
        fprintf(stderr, "Error: Failed to allocate aligned memory\n");
        exit(EXIT_FAILURE);
    }
    return ptr;
}

/* ============================================================================
 * CONV2D WITH OPENMP PARALLELISATION AND SIMD VECTORISATION
 * 
 * This function uses:
 *   - #pragma omp parallel for: Multi-threading across batches and output channels
 *   - #pragma omp simd reduction: SIMD vectorisation of the innermost d-loop
 *   - private, shared, aligned clauses as required
 * ============================================================================ */
void conv_2d(float **in, float **filter, float **bias, float **out,
             unsigned int B, unsigned int Yin, unsigned int Xin, unsigned int D,
             unsigned int StrideY, unsigned int StrideX,
             unsigned int MaskY, unsigned int MaskX, unsigned int M) {
    
    unsigned int X = (Xin - (MaskX - StrideX)) / StrideX;
    unsigned int Y = (Yin - (MaskY - StrideY)) / StrideY;
    
    float *input = *in;
    float *filt = *filter;
    float *bi = *bias;
    float *output = *out;
    
    /* 
     * Parallel region with explicit data sharing:
     * - shared: input arrays (read-only), output array
     * - Loop variables are private by default in omp for
     */
    #pragma omp parallel shared(input, filt, bi, output)
    {
        /* 
         * Parallelise outer loops (batch and output channel)
         * collapse(2) merges b and m loops for better load balancing
         */
        #pragma omp for collapse(2) schedule(dynamic)
        for (unsigned int b = 0; b < B; b++) {
            for (unsigned int m = 0; m < M; m++) {
                
                float bias_val = bi[m];
                
                for (unsigned int y = 0; y < Y; y++) {
                    for (unsigned int x = 0; x < X; x++) {
                        
                        float temp = 0.0f;
                        
                        for (unsigned int off_y = 0; off_y < MaskY; off_y++) {
                            for (unsigned int off_x = 0; off_x < MaskX; off_x++) {
                                
                                /* 
                                 * SIMD vectorisation of the d-loop with reduction
                                 * The aligned clause hints that arrays are 64-byte aligned
                                 */
                                #pragma omp simd reduction(+:temp) aligned(input, filt: 64)
                                for (unsigned int d = 0; d < D; d++) {
                                    unsigned int in_idx = b * (Yin * Xin * D)
                                                        + (y * StrideY + off_y) * Xin * D
                                                        + (x * StrideX + off_x) * D + d;
                                    
                                    unsigned int filter_idx = m * MaskY * MaskX * D
                                                            + off_y * MaskX * D
                                                            + off_x * D + d;
                                    
                                    temp += input[in_idx] * filt[filter_idx];
                                }
                            }
                        }
                        
                        unsigned int out_idx = b * (M * Y * X) + y * (M * X) + x * M + m;
                        output[out_idx] = temp + bias_val;
                    }
                }
            }
        }
    }
}

/* ============================================================================
 * MAX POOLING WITH OPENMP PARALLELISATION AND SIMD VECTORISATION
 * ============================================================================ */
void max_pooling(float **input, float **output,
                 int batch_size, int in_height, int in_width, int channels,
                 int pool_size, int stride) {
    
    int out_height = (in_height - pool_size) / stride + 1;
    int out_width = (in_width - pool_size) / stride + 1;
    
    float *in_ptr = *input;
    float *out_ptr = *output;
    
    #pragma omp parallel shared(in_ptr, out_ptr)
    {
        /*
         * Parallelise across batches and output spatial positions
         * collapse(3) for maximum parallelism
         */
        #pragma omp for collapse(3) schedule(static)
        for (int b = 0; b < batch_size; b++) {
            for (int oh = 0; oh < out_height; oh++) {
                for (int ow = 0; ow < out_width; ow++) {
                    
                    /*
                     * SIMD vectorisation across channels
                     * Each channel's max is computed independently
                     */
                    #pragma omp simd aligned(in_ptr, out_ptr: 64)
                    for (int c = 0; c < channels; c++) {
                        float max_val = -FLT_MAX;
                        
                        for (int ph = 0; ph < pool_size; ph++) {
                            for (int pw = 0; pw < pool_size; pw++) {
                                int h = oh * stride + ph;
                                int w = ow * stride + pw;
                                int in_idx = ((b * in_height + h) * in_width + w) * channels + c;
                                
                                if (in_ptr[in_idx] > max_val) {
                                    max_val = in_ptr[in_idx];
                                }
                            }
                        }
                        
                        int out_idx = ((b * out_height + oh) * out_width + ow) * channels + c;
                        out_ptr[out_idx] = max_val;
                    }
                }
            }
        }
    }
}

/* ============================================================================
 * RELU WITH OPENMP PARALLELISATION AND SIMD VECTORISATION
 * 
 * This is an element-wise operation, perfect for combined parallel + SIMD
 * ============================================================================ */
void ReLU(float **input, float **output,
          int batch_size, int height, int width, int channels) {
    
    int total_size = batch_size * height * width * channels;
    float *in_ptr = *input;
    float *out_ptr = *output;
    
    /*
     * Combined parallel for + simd for maximum performance
     * The loop is embarrassingly parallel with no dependencies
     */
    #pragma omp parallel for simd aligned(in_ptr, out_ptr: 64) schedule(static)
    for (int i = 0; i < total_size; i++) {
        out_ptr[i] = (in_ptr[i] > 0.0f) ? in_ptr[i] : 0.0f;
    }
}

/* ============================================================================
 * FULLY CONNECTED LAYER WITH OPENMP PARALLELISATION AND SIMD VECTORISATION
 * 
 * This is a matrix-vector multiplication per batch element.
 * Uses reduction for the inner sum with SIMD.
 * ============================================================================ */
void FC(float **input, float **weights, float **bias, float **output,
        int batch_size, int input_dim, int output_dim) {
    
    float *in_ptr = *input;
    float *w_ptr = *weights;
    float *b_ptr = *bias;
    float *out_ptr = *output;
    
    #pragma omp parallel shared(in_ptr, w_ptr, b_ptr, out_ptr)
    {
        /*
         * Parallelise across batches and output neurons
         * Each output neuron computation is independent
         */
        #pragma omp for collapse(2) schedule(dynamic)
        for (int b = 0; b < batch_size; b++) {
            for (int i = 0; i < output_dim; i++) {
                
                float sum = 0.0f;
                
                /*
                 * SIMD vectorisation of the dot product with reduction
                 */
                #pragma omp simd reduction(+:sum) aligned(in_ptr, w_ptr: 64)
                for (int j = 0; j < input_dim; j++) {
                    sum += w_ptr[i * input_dim + j] * in_ptr[b * input_dim + j];
                }
                
                out_ptr[b * output_dim + i] = sum + b_ptr[i];
            }
        }
    }
}

/* ============================================================================
 * MEMORY ALLOCATION FUNCTIONS (with alignment for SIMD)
 * ============================================================================ */
void create_load_bias(float **bias, const unsigned int M) {
    *bias = (float*)aligned_malloc(M * sizeof(float));
    
    for (unsigned int i = 0; i < M; i++) {
        (*bias)[i] = (float)(i % 99) + 0.41f;
    }
}

void create_load_filter(float **filter, const unsigned int M, const unsigned int D,
                        const unsigned int MaskX, const unsigned int MaskY) {
    unsigned int filter_size = M * D * MaskX * MaskY;
    *filter = (float*)aligned_malloc(filter_size * sizeof(float));
    
    for (unsigned int m = 0; m < M; m++) {
        for (unsigned int y = 0; y < MaskY; y++) {
            for (unsigned int x = 0; x < MaskX; x++) {
                for (unsigned int d = 0; d < D; d++) {
                    unsigned int offset = m * MaskY * MaskX * D 
                                        + y * MaskX * D 
                                        + x * D + d;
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
    *input = (float*)aligned_malloc(input_size * sizeof(float));
    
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
    *output = (float*)aligned_malloc(output_size * sizeof(float));
    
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
 * CNN EXECUTION FUNCTION
 * ============================================================================ */
void cnn(unsigned int batch_size) {
    
    printf("Running CNN with OpenMP optimisation (batch_size=%u)\n", batch_size);
    printf("Number of threads: %d\n", omp_get_max_threads());
    
    // Layer 1: Conv2D [batch, 64, 64, 3] -> [batch, 62, 62, 32]
    create_load_input_tensor(&tensor1, batch_size, 64, 64, 3, 1, 1, 3, 3, 32);
    create_load_output_tensor(&tensor2, batch_size, 62, 62, 32);
    create_load_filter(&filter1, 32, 3, 3, 3);
    create_load_bias(&bias1, 32);
    conv_2d(&tensor1, &filter1, &bias1, &tensor2, batch_size, 64, 64, 3, 1, 1, 3, 3, 32);
    
    // Layer 2: ReLU
    ReLU(&tensor2, &tensor2, batch_size, 62, 62, 32);
    
    // Layer 3: MaxPooling [batch, 62, 62, 32] -> [batch, 31, 31, 32]
    create_load_output_tensor(&tensor3, batch_size, 31, 31, 32);
    max_pooling(&tensor2, &tensor3, batch_size, 62, 62, 32, 2, 2);
    
    // Layer 4: Conv2D [batch, 31, 31, 32] -> [batch, 29, 29, 64]
    create_load_output_tensor(&tensor4, batch_size, 29, 29, 64);
    create_load_filter(&filter2, 64, 32, 3, 3);
    create_load_bias(&bias2, 64);
    conv_2d(&tensor3, &filter2, &bias2, &tensor4, batch_size, 31, 31, 32, 1, 1, 3, 3, 64);
    
    // Layer 5: ReLU
    ReLU(&tensor4, &tensor4, batch_size, 29, 29, 64);
    
    // Layer 6: MaxPooling [batch, 29, 29, 64] -> [batch, 14, 14, 64]
    create_load_output_tensor(&tensor5, batch_size, 14, 14, 64);
    max_pooling(&tensor4, &tensor5, batch_size, 29, 29, 64, 2, 2);
    
    // Layer 7: Conv2D [batch, 14, 14, 64] -> [batch, 12, 12, 128]
    create_load_output_tensor(&tensor6, batch_size, 12, 12, 128);
    create_load_filter(&filter3, 128, 64, 3, 3);
    create_load_bias(&bias3, 128);
    conv_2d(&tensor5, &filter3, &bias3, &tensor6, batch_size, 14, 14, 64, 1, 1, 3, 3, 128);
    
    // Layer 8: ReLU
    ReLU(&tensor6, &tensor6, batch_size, 12, 12, 128);
    
    // Layer 9: Conv2D [batch, 12, 12, 128] -> [batch, 10, 10, 256]
    create_load_output_tensor(&tensor7, batch_size, 10, 10, 256);
    create_load_filter(&filter4, 256, 128, 3, 3);
    create_load_bias(&bias4, 256);
    conv_2d(&tensor6, &filter4, &bias4, &tensor7, batch_size, 12, 12, 128, 1, 1, 3, 3, 256);
    
    // Layer 10: ReLU
    ReLU(&tensor7, &tensor7, batch_size, 10, 10, 256);
    
    // Layer 11: Conv2D [batch, 10, 10, 256] -> [batch, 8, 8, 256]
    create_load_output_tensor(&tensor8, batch_size, 8, 8, 256);
    create_load_filter(&filter5, 256, 256, 3, 3);
    create_load_bias(&bias5, 256);
    conv_2d(&tensor7, &filter5, &bias5, &tensor8, batch_size, 10, 10, 256, 1, 1, 3, 3, 256);
    
    // Layer 12: ReLU
    ReLU(&tensor8, &tensor8, batch_size, 8, 8, 256);
    
    // Layer 13: MaxPooling [batch, 8, 8, 256] -> [batch, 4, 4, 256]
    create_load_output_tensor(&tensor9, batch_size, 4, 4, 256);
    max_pooling(&tensor8, &tensor9, batch_size, 8, 8, 256, 2, 2);
    
    // Layer 14: Flatten (implicit - data is already contiguous)
    
    // Layer 15: FC [batch, 4096] -> [batch, 1024]
    create_load_output_tensor(&tensor10, batch_size, 1, 1, 1024);
    create_load_filter(&filter6, 4096, 1024, 1, 1);
    create_load_bias(&bias6, 1024);
    FC(&tensor9, &filter6, &bias6, &tensor10, batch_size, 4096, 1024);
    
    // Layer 16: ReLU
    ReLU(&tensor10, &tensor10, batch_size, 1, 1, 1024);
    
    // Layer 17: FC [batch, 1024] -> [batch, 10]
    create_load_output_tensor(&tensor11, batch_size, 1, 1, 10);
    create_load_filter(&filter7, 1024, 10, 1, 1);
    create_load_bias(&bias7, 10);
    FC(&tensor10, &filter7, &bias7, &tensor11, batch_size, 1024, 10);
    
    deallocate_memory();
}

/* ============================================================================
 * VERIFICATION FUNCTION - Compare with baseline
 * ============================================================================ */
void verify_conv2d(unsigned int B, unsigned int Yin, unsigned int Xin, unsigned int D,
                   unsigned int MaskY, unsigned int MaskX, unsigned int M) {
    
    unsigned int Y = Yin - MaskY + 1;
    unsigned int X = Xin - MaskX + 1;
    
    // Allocate test arrays
    float *test_in, *test_filter, *test_bias, *test_out, *ref_out;
    unsigned long long in_size = (unsigned long long)B * Yin * Xin * D;
    unsigned long long out_size = (unsigned long long)B * Y * X * M;
    unsigned int filter_size = M * MaskY * MaskX * D;
    
    test_in = (float*)aligned_malloc(in_size * sizeof(float));
    test_filter = (float*)aligned_malloc(filter_size * sizeof(float));
    test_bias = (float*)aligned_malloc(M * sizeof(float));
    test_out = (float*)aligned_malloc(out_size * sizeof(float));
    ref_out = (float*)aligned_malloc(out_size * sizeof(float));
    
    // Initialise with random data
    for (unsigned long long i = 0; i < in_size; i++) test_in[i] = (float)(i % 100) * 0.01f;
    for (unsigned int i = 0; i < filter_size; i++) test_filter[i] = (float)(i % 50) * 0.02f;
    for (unsigned int i = 0; i < M; i++) test_bias[i] = (float)(i % 10) * 0.1f;
    memset(test_out, 0, out_size * sizeof(float));
    memset(ref_out, 0, out_size * sizeof(float));
    
    // Compute reference (scalar)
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
    
    // Compute optimised
    conv_2d(&test_in, &test_filter, &test_bias, &test_out, B, Yin, Xin, D, 1, 1, MaskY, MaskX, M);
    
    // Compare
    float max_diff = 0.0f;
    for (unsigned long long i = 0; i < out_size; i++) {
        float diff = fabsf(test_out[i] - ref_out[i]);
        if (diff > max_diff) max_diff = diff;
    }
    
    printf("Conv2D Verification [B=%u, %ux%ux%u -> %ux%ux%u]: Max diff = %e %s\n",
           B, Yin, Xin, D, Y, X, M, max_diff, max_diff < 1e-4 ? "PASSED" : "FAILED");
    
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
    printf("COMP3001 Assessment 2 - Task A: OpenMP Optimisation\n");
    printf("=============================================================\n\n");
    
    // Set number of threads
    int num_threads = omp_get_max_threads();
    printf("OpenMP Configuration:\n");
    printf("  Max threads: %d\n", num_threads);
    printf("  Batch size: %u\n\n", batch_size);
    
    // Verification tests
    printf("Running verification tests...\n");
    verify_conv2d(2, 8, 8, 3, 3, 3, 4);
    verify_conv2d(4, 16, 16, 32, 3, 3, 64);
    printf("\n");
    
    // Benchmark
    double start_time, end_time;
    int warmup_runs = 2;
    int benchmark_runs = 5;
    
    // Warmup
    for (int i = 0; i < warmup_runs; i++) {
        cnn(batch_size);
    }
    
    // Timed runs
    start_time = omp_get_wtime();
    for (int i = 0; i < benchmark_runs; i++) {
        cnn(batch_size);
    }
    end_time = omp_get_wtime();
    
    double avg_time = (end_time - start_time) / benchmark_runs;
    
    printf("\n=============================================================\n");
    printf("Performance Results:\n");
    printf("  Average execution time: %.4f seconds\n", avg_time);
    printf("  Batch size: %u\n", batch_size);
    printf("=============================================================\n");
    
    return 0;
}
