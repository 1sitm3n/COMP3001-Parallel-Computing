// TaskE.c - FC Layer Optimization with Progressive Vectorization
// This task implements: Baseline → SSE → AVX → AVX+FMA → Register Blocking

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include <immintrin.h>  // For AVX
#include <xmmintrin.h>  // For SSE
#include <pmmintrin.h>  // For SSE3

// Includes all the CNN infrastructures
float * tensor1;
float * tensor2;
float * tensor3;
float * tensor4;
float * tensor5;
float * tensor6;
float * tensor7;
float * tensor8;
float * tensor9;
float * tensor10;
float * tensor11;
float * filter1;
float * filter2;
float * filter3;
float * filter4;
float * filter5;
float * filter6;
float * filter7;
float *bias1;
float *bias2;
float *bias3;
float *bias4;
float *bias5;
float *bias6;
float *bias7;

#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define ALIGN 32

// Performance tracking
typedef struct {
    char name[100];
    double time;
    unsigned long long flops;
    double gflops;
} PerfResult;

// FC IMPLEMENTATIONS

// BASELINE: Original FC implementation
void FC_baseline(float** input, float** weights, float** bias, float** output,
                 int batch_size, int input_dim, int output_dim) {
    for (int b = 0; b < batch_size; b++) {
        for (int i = 0; i < output_dim; i++) {
            float sum = (*bias)[i];
            for (int j = 0; j < input_dim; j++) {
                sum += (*weights)[i * input_dim + j] * (*input)[b * input_dim + j];
            }
            (*output)[b * output_dim + i] = sum;
        }
    }
}

// OPTIMIZATION 1: SSE Vectorization (4 floats at a time)
void FC_sse(float** input, float** weights, float** bias, float** output,
            int batch_size, int input_dim, int output_dim) {
    
    for (int b = 0; b < batch_size; b++) {
        for (int i = 0; i < output_dim; i++) {
            __m128 sum_vec = _mm_setzero_ps();
            float sum = (*bias)[i];
            
            int j;
            // Processes 4 elements at a time
            for (j = 0; j <= input_dim - 4; j += 4) {
                __m128 input_vec = _mm_loadu_ps(&(*input)[b * input_dim + j]);
                __m128 weight_vec = _mm_loadu_ps(&(*weights)[i * input_dim + j]);
                __m128 prod = _mm_mul_ps(input_vec, weight_vec);
                sum_vec = _mm_add_ps(sum_vec, prod);
            }
            
            // Horizontal sum of vector elements
            __m128 shuf = _mm_shuffle_ps(sum_vec, sum_vec, _MM_SHUFFLE(2, 3, 0, 1));
            __m128 sums = _mm_add_ps(sum_vec, shuf);
            shuf = _mm_movehl_ps(shuf, sums);
            sums = _mm_add_ss(sums, shuf);
            sum += _mm_cvtss_f32(sums);
            
            // Handles remaining elements
            for (; j < input_dim; j++) {
                sum += (*weights)[i * input_dim + j] * (*input)[b * input_dim + j];
            }
            
            (*output)[b * output_dim + i] = sum;
        }
    }
}

// OPTIMIZATION 2: AVX Vectorization (8 floats at a time)
void FC_avx(float** input, float** weights, float** bias, float** output,
            int batch_size, int input_dim, int output_dim) {
    
    for (int b = 0; b < batch_size; b++) {
        for (int i = 0; i < output_dim; i++) {
            __m256 sum_vec = _mm256_setzero_ps();
            float sum = (*bias)[i];
            
            int j;
            // Process 8 elements at a time
            for (j = 0; j <= input_dim - 8; j += 8) {
                __m256 input_vec = _mm256_loadu_ps(&(*input)[b * input_dim + j]);
                __m256 weight_vec = _mm256_loadu_ps(&(*weights)[i * input_dim + j]);
                __m256 prod = _mm256_mul_ps(input_vec, weight_vec);
                sum_vec = _mm256_add_ps(sum_vec, prod);
            }
            
            // Horizontal sum of 256-bit vector
            __m128 low = _mm256_castps256_ps128(sum_vec);
            __m128 high = _mm256_extractf128_ps(sum_vec, 1);
            __m128 sum128 = _mm_add_ps(low, high);
            
            __m128 shuf = _mm_shuffle_ps(sum128, sum128, _MM_SHUFFLE(2, 3, 0, 1));
            __m128 sums = _mm_add_ps(sum128, shuf);
            shuf = _mm_movehl_ps(shuf, sums);
            sums = _mm_add_ss(sums, shuf);
            sum += _mm_cvtss_f32(sums);
            
            
            for (; j < input_dim; j++) {
                sum += (*weights)[i * input_dim + j] * (*input)[b * input_dim + j];
            }
            
            (*output)[b * output_dim + i] = sum;
        }
    }
}

// OPTIMIZATION 3: AVX with FMA (fused multiply-add)
void FC_avx_fma(float** input, float** weights, float** bias, float** output,
                int batch_size, int input_dim, int output_dim) {
    
    for (int b = 0; b < batch_size; b++) {
        for (int i = 0; i < output_dim; i++) {
            __m256 sum_vec = _mm256_setzero_ps();
            float sum = (*bias)[i];
            
            int j;
            // Processes 8 elements with FMA
            for (j = 0; j <= input_dim - 8; j += 8) {
                __m256 input_vec = _mm256_loadu_ps(&(*input)[b * input_dim + j]);
                __m256 weight_vec = _mm256_loadu_ps(&(*weights)[i * input_dim + j]);
                sum_vec = _mm256_fmadd_ps(input_vec, weight_vec, sum_vec);
            }
            
            // Horizontal sum
            __m128 low = _mm256_castps256_ps128(sum_vec);
            __m128 high = _mm256_extractf128_ps(sum_vec, 1);
            __m128 sum128 = _mm_add_ps(low, high);
            __m128 shuf = _mm_shuffle_ps(sum128, sum128, _MM_SHUFFLE(2, 3, 0, 1));
            __m128 sums = _mm_add_ps(sum128, shuf);
            shuf = _mm_movehl_ps(shuf, sums);
            sums = _mm_add_ss(sums, shuf);
            sum += _mm_cvtss_f32(sums);
            
            
            for (; j < input_dim; j++) {
                sum += (*weights)[i * input_dim + j] * (*input)[b * input_dim + j];
            }
            
            (*output)[b * output_dim + i] = sum;
        }
    }
}

// OPTIMIZATION 4: AVX + FMA + Register Blocking (processes 4 outputs at once)
void FC_avx_fma_blocked(float** input, float** weights, float** bias, float** output,
                        int batch_size, int input_dim, int output_dim) {
    
    const int BLOCK = 4;  // Processes 4 outputs simultaneously
    
    for (int b = 0; b < batch_size; b++) {
        int i;
        
        // Process BLOCK outputs at a time
        for (i = 0; i <= output_dim - BLOCK; i += BLOCK) {
            __m256 sum0 = _mm256_setzero_ps();
            __m256 sum1 = _mm256_setzero_ps();
            __m256 sum2 = _mm256_setzero_ps();
            __m256 sum3 = _mm256_setzero_ps();
            
            float sums[BLOCK];
            for (int k = 0; k < BLOCK; k++) {
                sums[k] = (*bias)[i + k];
            }
            
            int j;
            for (j = 0; j <= input_dim - 8; j += 8) {
                __m256 input_vec = _mm256_loadu_ps(&(*input)[b * input_dim + j]);
                
                __m256 weight0 = _mm256_loadu_ps(&(*weights)[(i + 0) * input_dim + j]);
                __m256 weight1 = _mm256_loadu_ps(&(*weights)[(i + 1) * input_dim + j]);
                __m256 weight2 = _mm256_loadu_ps(&(*weights)[(i + 2) * input_dim + j]);
                __m256 weight3 = _mm256_loadu_ps(&(*weights)[(i + 3) * input_dim + j]);
                
                sum0 = _mm256_fmadd_ps(input_vec, weight0, sum0);
                sum1 = _mm256_fmadd_ps(input_vec, weight1, sum1);
                sum2 = _mm256_fmadd_ps(input_vec, weight2, sum2);
                sum3 = _mm256_fmadd_ps(input_vec, weight3, sum3);
            }
            
            
            __m256 sum_vecs[4] = {sum0, sum1, sum2, sum3};
            for (int k = 0; k < BLOCK; k++) {
                __m128 low = _mm256_castps256_ps128(sum_vecs[k]);
                __m128 high = _mm256_extractf128_ps(sum_vecs[k], 1);
                __m128 sum128 = _mm_add_ps(low, high);
                __m128 shuf = _mm_shuffle_ps(sum128, sum128, _MM_SHUFFLE(2, 3, 0, 1));
                __m128 temp = _mm_add_ps(sum128, shuf);
                shuf = _mm_movehl_ps(shuf, temp);
                temp = _mm_add_ss(temp, shuf);
                sums[k] += _mm_cvtss_f32(temp);
            }
            
            
            for (; j < input_dim; j++) {
                float input_val = (*input)[b * input_dim + j];
                for (int k = 0; k < BLOCK; k++) {
                    sums[k] += (*weights)[(i + k) * input_dim + j] * input_val;
                }
            }
            
            // Stores results
            for (int k = 0; k < BLOCK; k++) {
                (*output)[b * output_dim + i + k] = sums[k];
            }
        }
        
        // Handles the remaining outputs
        for (; i < output_dim; i++) {
            float sum = (*bias)[i];
            for (int j = 0; j < input_dim; j++) {
                sum += (*weights)[i * input_dim + j] * (*input)[b * input_dim + j];
            }
            (*output)[b * output_dim + i] = sum;
        }
    }
}

// HELPER FUNCTIONS

void conv_2d(float ** in, float ** filter, float **bias, float ** out, unsigned int B,unsigned int Yin,
unsigned int Xin,unsigned int D,unsigned int StrideY,unsigned int StrideX, unsigned int MaskY,
unsigned int MaskX, unsigned int M){
    float temp;
    unsigned int X=(Xin-(MaskX-StrideX)) / StrideX;
    unsigned int Y=(Yin-(MaskY-StrideY)) / StrideY;
    
    for (unsigned int b = 0; b < B; b++) {
        for(unsigned int m = 0; m < M; m++){
            for (unsigned int y = 0; y < Y; y++) {
                for (unsigned int x = 0; x < X; x++) {
                    temp = 0.0f;
                    for (unsigned int off_y = 0; off_y < MaskY; off_y++) {
                        for (unsigned int off_x = 0; off_x < MaskX; off_x++) {
                            for(unsigned int d = 0; d < D; d++) {
                                unsigned int in_subscript = b * (Yin * Xin * D)
                                    + (y*StrideY+off_y) * Xin * D
                                    + (x*StrideX+off_x) * D
                                    + d;
                                unsigned int filter_subscript = m * MaskY * MaskX * D
                                    + off_y * MaskX * D
                                    + off_x * D
                                    + d;
                                float s = (*in)[in_subscript];
                                float w = (*filter)[filter_subscript];
                                temp += s * w;
                            }
                        }
                    }
                    unsigned int out_subscript = b * (M * Y * X) +
                        y * (M * X) +
                        x * M
                        + m;
                    (*out)[out_subscript] = temp + (*bias)[m];
                }
            }
        }
    }
}

void max_pooling(float** input, float** output,
    int batch_size, int in_height, int in_width, int channels,
    int pool_size, int stride) {
    int out_height = (in_height - pool_size) / stride + 1;
    int out_width = (in_width - pool_size) / stride + 1;
    
    for (int b = 0; b < batch_size; b++) {
        for (int oh = 0; oh < out_height; oh++) {
            for (int ow = 0; ow < out_width; ow++) {
                for (int c = 0; c < channels; c++) {
                    float max_val = -1e9;
                    for (int ph = 0; ph < pool_size; ph++) {
                        for (int pw = 0; pw < pool_size; pw++) {
                            int h = oh * stride + ph;
                            int w = ow * stride + pw;
                            int in_index = ((b * in_height + h) * in_width + w) * channels + c;
                            if ((*input)[in_index] > max_val) {
                                max_val = (*input)[in_index];
                            }
                        }
                    }
                    int out_index = ((b * out_height + oh) * out_width + ow) * channels + c;
                    (*output)[out_index] = max_val;
                }
            }
        }
    }
}

void ReLU(float** input, float** output,
    int batch_size, int height, int width, int channels) {
    int index = 0;
    for (int b = 0; b < batch_size; b++) {
        for (int h = 0; h < height; h++) {
            for (int w = 0; w < width; w++) {
                for (int c = 0; c < channels; c++) {
                    index = ((b * height + h) * width + w) * channels + c;
                    if ( (*input)[index] > 0 )
                        (*output)[index] = (*input)[index];
                    else
                        (*output)[index] = 0.0f;
                }
            }
        }
    }
}

void create_load_bias(float** bias, const unsigned int M){
    *bias = (float *) malloc( M * sizeof(float));
    if (*bias==NULL) {
        printf("\nerror with malloc allocating bias array");
        exit(EXIT_FAILURE);
    }
    for (unsigned int i=0; i<M; i++){
        (*bias)[i]=(float) (i % 99) + 0.41f;
    }
}

void create_load_filter(float** filter, const unsigned int M, const unsigned int D, const unsigned int
MaskX, const unsigned int MaskY){
    unsigned int filter_size= M*D*MaskX*MaskY;
    *filter = (float *) malloc( filter_size * sizeof(float));
    if (*filter==NULL) {
        printf("\nerror with malloc allocating filter array");
        exit(EXIT_FAILURE);
    }
    
    unsigned int cnt=0;
    for (unsigned int m=0;m<M;m++)
        for (unsigned int y=0;y<MaskY;y++)
            for (unsigned int x=0;x<MaskX;x++)
                for (unsigned int d=0;d<D;d++){
                    unsigned int offset=m * MaskY*MaskX*D + y * MaskX*D + x*D + d;
                    (*filter)[offset]= (float) (m-y-x+d % 33) + 0.97f;
                    cnt++;
                }
}

void create_load_input_tensor(float** input, unsigned int B,unsigned int Yin, unsigned int
Xin,unsigned int D,unsigned int StrideY,unsigned int StrideX, unsigned int MaskY, unsigned int
MaskX, unsigned int M){
    unsigned long long int input_size= (unsigned long long int) B * D * Yin * Xin;
    *input = (float *) malloc( input_size * sizeof(float));
    if (*input==NULL) {
        printf("\nerror with malloc allocating input array");
        exit(EXIT_FAILURE);
    }
    
    for (int b = 0; b < B; b++)
        for (int y = 0; y < Yin; y++)
            for (int x = 0; x < Xin; x ++)
                for (unsigned int d = 0; d < D; d++) {
                    unsigned long long int in_subscript = (unsigned long long int) b * (Yin * Xin * D)
                        + (y ) * Xin * D + (x ) * D + d;
                    (*input)[in_subscript] = ( (float) ((b-y-x+d) % 50) ) + 0.73f;
                }
}

void create_load_output_tensor(float** output, unsigned int B,unsigned int Y, unsigned int X,
unsigned int M){
    unsigned long long int output_size=(unsigned long long int) B * M * Y * X;
    *output = (float *) malloc( output_size * sizeof(float));
    if (*output==NULL) {
        printf("\nerror with malloc allocating output array");
        exit(EXIT_FAILURE);
    }
    
    for (int b = 0; b < B; b++)
        for (int y = 0; y < Y; y++)
            for (int x = 0; x < X; x ++)
                for (unsigned int m = 0; m < M; m++) {
                    unsigned long long int out_subscript = (unsigned long long int) b * (M * Y * X) +
                        y * (M * X) + x * M + m;
                    (*output)[out_subscript]=0.0f;
                }
}

void deallocate_memory(){
    free(tensor1);
    free(tensor2);
    free(tensor3);
    free(tensor4);
    free(tensor5);
    free(tensor6);
    free(tensor7);
    free(tensor8);
    free(tensor9);
    free(tensor10);
    free(tensor11);
    free(filter1);
    free(filter2);
    free(filter3);
    free(filter4);
    free(filter5);
    free(filter6);
    free(filter7);
    free(bias1);
    free(bias2);
    free(bias3);
    free(bias4);
    free(bias5);
    free(bias6);
    free(bias7);
}

// CNN with specified FC implementation
void cnn_with_fc(void (*fc_func)(float**, float**, float**, float**, int, int, int)) {
    unsigned int batch_size=32;
    
    // All of the conv2D layers
    create_load_input_tensor(&tensor1,batch_size,64,64,3,1,1,3,3,32);
    create_load_output_tensor(&tensor2,batch_size,62,62,32);
    create_load_filter(&filter1,32,3,3,3);
    create_load_bias(&bias1,32);
    conv_2d(&tensor1,&filter1,&bias1,&tensor2,batch_size,64,64,3,1,1,3,3,32);
    ReLU(&tensor2,&tensor2,batch_size,62,62,32);
    
    create_load_output_tensor(&tensor3,batch_size,31,31,32);
    max_pooling(&tensor2,&tensor3, batch_size, 62, 62, 32,2,2);
    
    create_load_output_tensor(&tensor4,batch_size,29,29,64);
    create_load_filter(&filter2,64,32,3,3);
    create_load_bias(&bias2,64);
    conv_2d(&tensor3,&filter2,&bias2,&tensor4,batch_size,31,31,32,1,1,3,3,64);
    ReLU(&tensor4,&tensor4,batch_size,29,29,64);
    
    create_load_output_tensor(&tensor5,batch_size,14,14,64);
    max_pooling(&tensor4,&tensor5, batch_size, 29, 29, 64,2,2);
    
    create_load_output_tensor(&tensor6,batch_size,12,12,128);
    create_load_filter(&filter3,128,64,3,3);
    create_load_bias(&bias3,128);
    conv_2d(&tensor5,&filter3,&bias3,&tensor6,batch_size,14,14,64,1,1,3,3,128);
    ReLU(&tensor6,&tensor6,batch_size,12,12,128);
    
    create_load_output_tensor(&tensor7,batch_size,10,10,256);
    create_load_filter(&filter4,256,128,3,3);
    create_load_bias(&bias4,256);
    conv_2d(&tensor6,&filter4,&bias4,&tensor7,batch_size,12,12,128,1,1,3,3,256);
    ReLU(&tensor7,&tensor7,batch_size,10,10,256);
    
    create_load_output_tensor(&tensor8,batch_size,8,8,256);
    create_load_filter(&filter5,256,256,3,3);
    create_load_bias(&bias5,256);
    conv_2d(&tensor7,&filter5,&bias5,&tensor8,batch_size,10,10,256,1,1,3,3,256);
    ReLU(&tensor8,&tensor8,batch_size,8,8,256);
    
    create_load_output_tensor(&tensor9,batch_size,4,4,256);
    max_pooling(&tensor8,&tensor9, batch_size, 8, 8, 256,2,2);
    
    // FC layer with specified implementation
    create_load_output_tensor(&tensor10,batch_size,1,1,1024);
    create_load_filter(&filter6,4096,1024,1,1);
    create_load_bias(&bias6,1024);
    fc_func(&tensor9, &filter6, &bias6, &tensor10, batch_size, 4096, 1024);
    
    ReLU(&tensor10,&tensor10,batch_size,1,1,1024);
    
    create_load_output_tensor(&tensor11,batch_size,1,1,10);
    create_load_filter(&filter7,1024,10,1,1);
    create_load_bias(&bias7,10);
    fc_func(&tensor10, &filter7, &bias7, &tensor11, batch_size, 1024, 10);
    
    deallocate_memory();
}

// To verify correctness
int verify_fc(void (*fc_test)(float**, float**, float**, float**, int, int, int)) {
    int batch = 2, input_dim = 64, output_dim = 32;
    
    float *input = (float*)malloc(batch * input_dim * sizeof(float));
    float *weights = (float*)malloc(output_dim * input_dim * sizeof(float));
    float *bias = (float*)malloc(output_dim * sizeof(float));
    float *output_ref = (float*)calloc(batch * output_dim, sizeof(float));
    float *output_test = (float*)calloc(batch * output_dim, sizeof(float));
    
    // Initialises with the test data
    for (int i = 0; i < batch * input_dim; i++) input[i] = (i % 10) * 0.1f;
    for (int i = 0; i < output_dim * input_dim; i++) weights[i] = (i % 5) * 0.05f;
    for (int i = 0; i < output_dim; i++) bias[i] = i * 0.01f;
    
    // Computes the references
    FC_baseline(&input, &weights, &bias, &output_ref, batch, input_dim, output_dim);
    
    // Computes the test
    fc_test(&input, &weights, &bias, &output_test, batch, input_dim, output_dim);
    
    // For comparison
    int correct = 1;
    for (int i = 0; i < batch * output_dim; i++) {
        if (fabs(output_ref[i] - output_test[i]) > 1e-4) {
            printf("Mismatch at %d: ref=%f, test=%f\n", i, output_ref[i], output_test[i]);
            correct = 0;
        }
    }
    
    free(input);
    free(weights);
    free(bias);
    free(output_ref);
    free(output_test);
    
    return correct;
}

// Main benchmarking
int main() {
    printf("TASK E: FC Layer Optimization with Vectorization\n");
    printf("=================================================\n\n");
    
    // FC layer dimensions from Layer 15
    int batch_size = 32;
    int input_dim = 4096;
    int output_dim = 1024;
    
    printf("Configuration:\n");
    printf("  Batch Size:  %d\n", batch_size);
    printf("  Input Dim:   %d\n", input_dim);
    printf("  Output Dim:  %d\n", output_dim);
    printf("  Total FLOPs: %llu\n\n", 2ULL * batch_size * input_dim * output_dim);
    
    // To verify all implementations
    printf("Verifying implementations:\n");
    printf("  SSE:         %s\n", verify_fc(FC_sse) ? "✓ PASSED" : "✗ FAILED");
    printf("  AVX:         %s\n", verify_fc(FC_avx) ? "✓ PASSED" : "✗ FAILED");
    printf("  AVX+FMA:     %s\n", verify_fc(FC_avx_fma) ? "✓ PASSED" : "✗ FAILED");
    printf("  AVX+Blocked: %s\n", verify_fc(FC_avx_fma_blocked) ? "✓ PASSED" : "✗ FAILED");
    
    // Tests the implementations
    struct {
        char name[50];
        void (*func)(float**, float**, float**, float**, int, int, int);
    } implementations[] = {
        {"Baseline (no vectorization)", FC_baseline},
        {"SSE (4-way SIMD)", FC_sse},
        {"AVX (8-way SIMD)", FC_avx},
        {"AVX + FMA", FC_avx_fma},
        {"AVX + FMA + Register Blocking", FC_avx_fma_blocked}
    };
    
    PerfResult results[5];
    int num_impls = 5;
    int num_runs = 3;
    
    printf("\nBenchmarking FC layer implementations:\n");
    printf("======================================\n\n");
    
    // Warmup
    printf("Warming up...\n");
    cnn_with_fc(FC_baseline);
    
    // Benchmark each implementation
    for (int impl = 0; impl < num_impls; impl++) {
        printf("Testing %s...\n", implementations[impl].name);
        
        double total_time = 0;
        for (int run = 0; run < num_runs; run++) {
            double start = omp_get_wtime();
            cnn_with_fc(implementations[impl].func);
            double end = omp_get_wtime();
            double time = end - start;
            total_time += time;
            printf("  Run %d: %.4f seconds\n", run + 1, time);
        }
        
        strcpy(results[impl].name, implementations[impl].name);
        results[impl].time = total_time / num_runs;
        results[impl].flops = 2ULL * batch_size * input_dim * output_dim;  // Just FC layer 15
        results[impl].gflops = results[impl].flops / (results[impl].time * 1e9);
    }
    
    // Print results
    printf("\n");
    printf("==============================================================================\n");
    printf("                           PERFORMANCE RESULTS                                \n");
    printf("==============================================================================\n");
    printf("%-40s %12s %12s %12s\n", "Optimization", "Time (s)", "GFLOPs", "Speedup");
    printf("------------------------------------------------------------------------------\n");
    
    double baseline_time = results[0].time;
    for (int i = 0; i < num_impls; i++) {
        printf("%-40s %12.4f %12.2f %12.2fx\n",
               results[i].name,
               results[i].time,
               results[i].gflops,
               baseline_time / results[i].time);
    }
    printf("==============================================================================\n");
    
    // Graph data
    printf("\nData for FLOPs vs Optimization Graph:\n");
    printf("======================================\n");
    printf("Stage, GFLOPs\n");
    for (int i = 0; i < num_impls; i++) {
        printf("%d, %.2f\n", i, results[i].gflops);
    }
    
    return 0;
}
