/*
------------------DR VASILIOS KELEFOURAS-----------------------------------------------------
------------------COMP3001 ------------------------------------------------------------------
------------------PARALLEL PROGAMMING MODULE-------------------------------------------------
------------------UNIVERSITY OF PLYMOUTH, SCHOOL OF ENGINEERING, COMPUTING AND MATHEMATICS---
*/
/*
THIS IS AN IMPLEMENTATION OF A SIMPLE CNN MODEL USING 17 LAYERS.
COMPILE USING gcc cnn.c -o p -O3 -fopenmp
*/
//CNN architecture with 17 layers is as follows:
//LAYER #1 - conv2d [batch, 64, 64, 3, 1, 1, 3, 3, 32]
//LAYER #2 - ReLU [batch, 62, 62, 32]
//LAYER #3 - pooling 2,2 [batch, 32, 31, 31]
//LAYER #4 - conv2d [batch, 31, 31, 32, 1, 1, 3, 3, 64]
//LAYER #5 - ReLU
//LAYER #6 - pooling 2,2 [batch, 64, 14, 14]
//LAYER #7 - conv2d [batch, 14, 14, 64, 1, 1, 3, 3, 128]
//LAYER #8 - ReLU
//LAYER #9 - conv2d [batch, 12, 12, 128, 1, 1, 3, 3, 256]
//LAYER #10 - ReLU
//LAYER #11 - conv2d [batch, 10, 10, 256, 1, 1, 3, 3, 256]
//LAYER #12 - ReLU
//LAYER #13 - pooling 2,2 [batch, 256, 4, 4]
//LAYER #14 - flatten [batch, 256 * 4 * 4 = 4096]
//LAYER #15 - Fully Connected [batch,4096,1024]
//LAYER #16 - 2d ReLU [batch, 1024]
//LAYER #17 - Fully Connected [batch, 1024,10]
#include <stdio.h>
#include <float.h>
#include <omp.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>

float * tensor1; //pointer to tensor
float * tensor2; //pointer to tensor
float * tensor3; //pointer to tensor
float * tensor4; //pointer to tensor
float * tensor5; //pointer to tensor
float * tensor6; //pointer to tensor
float * tensor7; //pointer to tensor
float * tensor8; //pointer to tensor
float * tensor9; //pointer to tensor
float * tensor10; //pointer to tensor
float * tensor11; //pointer to tensor
float * filter1; //pointer to filter array
float * filter2; //pointer to filter array
float * filter3; //pointer to filter array
float * filter4; //pointer to filter array
float * filter5; //pointer to filter array
float * filter6; //pointer to filter array
float * filter7; //pointer to filter array
float *bias1;
float *bias2;
float *bias3;
float *bias4;
float *bias5;
float *bias6;
float *bias7;

#define MAX(a, b) ((a) > (b) ? (a) : (b))

void conv_2d(float ** in, float ** filter, float **bias, float ** out, unsigned int B,unsigned int Yin,
unsigned int Xin,unsigned int D,unsigned int StrideY,unsigned int StrideX, unsigned int MaskY,
unsigned int MaskX, unsigned int M){
    float temp;
    unsigned int X=(Xin-(MaskX-StrideX)) / StrideX;
    unsigned int Y=(Yin-(MaskY-StrideY)) / StrideY;
    
    for (unsigned int b = 0; b < B; b++) { //batch
        for(unsigned int m = 0; m < M; m++){
            for (unsigned int y = 0; y < Y; y++) { //Output height
                for (unsigned int x = 0; x < X; x++) { //Output Width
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
                    float max_val = FLT_MIN;
                    for (int ph = 0; ph < pool_size; ph++) {
                        for (int pw = 0; pw < pool_size; pw++) {
                            int h = oh * stride + ph;
                            int w = ow * stride + pw;
                            int in_index = ((b * in_height + h) * in_width + w) * channels + c;
                            max_val = MAX(max_val, (*input)[in_index]);
                        }
                    }
                    int out_index = ((b * out_height + oh) * out_width + ow) * channels + c;
                    (*output)[out_index] = max_val;
                }
            }
        }
    }
}

// Fully connected layer function - the same weights array is used for each batch
void FC(float** input, float** weights, float** bias, float** output, int batch_size, int input_dim, int
output_dim) {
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
    unsigned int y,x,m,d,offset,cnt=0;
    *filter = (float *) malloc( filter_size * sizeof(float));
    if (*filter==NULL) {
        printf("\nerror with malloc allocating filter array");
        exit(EXIT_FAILURE);
    }
    //read the filter array
    for (m=0;m<M;m++)
        for (y=0;y<MaskY;y++)
            for (x=0;x<MaskX;x++){
                for (d=0;d<D;d++){
                    offset=m * MaskY*MaskX*D +
                        y * MaskX*D +
                        x*D + d;
                    (*filter)[offset]= (float) (m-y-x+d % 33) + 0.97f;
                    cnt++;
                }
            }
}

void create_load_input_tensor(float** input, unsigned int B,unsigned int Yin, unsigned int
Xin,unsigned int D,unsigned int StrideY,unsigned int StrideX, unsigned int MaskY, unsigned int
MaskX, unsigned int M){
    unsigned long long int input_size= (unsigned long long int) B * D * Yin * Xin;
    unsigned int X=(Xin-(MaskX-StrideX)) / StrideX;
    unsigned int Y=(Yin-(MaskY-StrideY)) / StrideY;
    unsigned long long int output_size=(unsigned long long int) B * M * Y * X;
    unsigned long long int in_subscript,out_subscript;
    
    *input = (float *) malloc( input_size * sizeof(float));
    if (*input==NULL) {
        printf("\nerror with malloc allocating input array");
        exit(EXIT_FAILURE);
    }
    
    for (int b = 0; b < B; b++)
        for (int y = 0; y < Yin; y++)
            for (int x = 0; x < Xin; x ++)
                for (unsigned int d = 0; d < D; d++) {
                    in_subscript = (unsigned long long int) b * (Yin * Xin * D)
                        + (y ) * Xin * D
                        + (x ) * D + d;
                    (*input)[in_subscript] = ( (float) ((b-y-x+d) % 50) ) + 0.73f;
                }
}

void create_load_output_tensor(float** output, unsigned int B,unsigned int Y, unsigned int X,
unsigned int M){
    unsigned long long int output_size=(unsigned long long int) B * M * Y * X;
    unsigned long long int in_subscript,out_subscript;
    
    *output = (float *) malloc( output_size * sizeof(float));
    if (*output==NULL) {
        printf("\nerror with malloc allocating output array");
        exit(EXIT_FAILURE);
    }
    
    for (int b = 0; b < B; b++)
        for (int y = 0; y < Y; y++)
            for (int x = 0; x < X; x ++)
                for (unsigned int m = 0; m < M; m++) {
                    out_subscript = (unsigned long long int) b * (M * Y * X) +
                        y * (M * X) +
                        x * M
                        + m;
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

void cnn(){
    unsigned int batch_size=32;
    double start, end;
    double conv_times[5] = {0};  // 5 conv2d layers
    double fc_times[2] = {0};     // 2 FC layers
    double relu_times[7] = {0};   // 7 ReLU layers
    double pool_times[3] = {0};   // 3 pooling layers
    
    // LAYER #1 - Conv2D
    start = omp_get_wtime();
    create_load_input_tensor(&tensor1,batch_size,64,64,3,1,1,3,3,32);
    create_load_output_tensor(&tensor2,batch_size,62,62,32);
    create_load_filter(&filter1,32,3,3,3);
    create_load_bias(&bias1,32);
    conv_2d(&tensor1,&filter1,&bias1,&tensor2,batch_size,64,64,3,1,1,3,3,32);
    end = omp_get_wtime();
    conv_times[0] = end - start;
    
    // LAYER #2 - ReLU
    start = omp_get_wtime();
    ReLU(&tensor2,&tensor2,batch_size,62,62,32);
    end = omp_get_wtime();
    relu_times[0] = end - start;
    
    // LAYER #3 - Pooling
    start = omp_get_wtime();
    create_load_output_tensor(&tensor3,batch_size,31,31,32);
    max_pooling(&tensor2,&tensor3, batch_size, 62, 62, 32,2,2);
    end = omp_get_wtime();
    pool_times[0] = end - start;
    
    // LAYER #4 - Conv2D
    start = omp_get_wtime();
    create_load_output_tensor(&tensor4,batch_size,29,29,64);
    create_load_filter(&filter2,64,32,3,3);
    create_load_bias(&bias2,64);
    conv_2d(&tensor3,&filter2,&bias2,&tensor4,batch_size,31,31,32,1,1,3,3,64);
    end = omp_get_wtime();
    conv_times[1] = end - start;
    
    // LAYER #5 - ReLU
    start = omp_get_wtime();
    ReLU(&tensor4,&tensor4,batch_size,29,29,64);
    end = omp_get_wtime();
    relu_times[1] = end - start;
    
    // LAYER #6 - Pooling
    start = omp_get_wtime();
    create_load_output_tensor(&tensor5,batch_size,14,14,64);
    max_pooling(&tensor4,&tensor5, batch_size, 29, 29, 64,2,2);
    end = omp_get_wtime();
    pool_times[1] = end - start;
    
    // LAYER #7 - Conv2D
    start = omp_get_wtime();
    create_load_output_tensor(&tensor6,batch_size,12,12,128);
    create_load_filter(&filter3,128,64,3,3);
    create_load_bias(&bias3,128);
    conv_2d(&tensor5,&filter3,&bias3,&tensor6,batch_size,14,14,64,1,1,3,3,128);
    end = omp_get_wtime();
    conv_times[2] = end - start;
    
    // LAYER #8 - ReLU
    start = omp_get_wtime();
    ReLU(&tensor6,&tensor6,batch_size,12,12,128);
    end = omp_get_wtime();
    relu_times[2] = end - start;
    
    // LAYER #9 - Conv2D
    start = omp_get_wtime();
    create_load_output_tensor(&tensor7,batch_size,10,10,256);
    create_load_filter(&filter4,256,128,3,3);
    create_load_bias(&bias4,256);
    conv_2d(&tensor6,&filter4,&bias4,&tensor7,batch_size,12,12,128,1,1,3,3,256);
    end = omp_get_wtime();
    conv_times[3] = end - start;
    
    // LAYER #10 - ReLU
    start = omp_get_wtime();
    ReLU(&tensor7,&tensor7,batch_size,10,10,256);
    end = omp_get_wtime();
    relu_times[3] = end - start;
    
    // LAYER #11 - Conv2D
    start = omp_get_wtime();
    create_load_output_tensor(&tensor8,batch_size,8,8,256);
    create_load_filter(&filter5,256,256,3,3);
    create_load_bias(&bias5,256);
    conv_2d(&tensor7,&filter5,&bias5,&tensor8,batch_size,10,10,256,1,1,3,3,256);
    end = omp_get_wtime();
    conv_times[4] = end - start;
    
    // LAYER #12 - ReLU
    start = omp_get_wtime();
    ReLU(&tensor8,&tensor8,batch_size,8,8,256);
    end = omp_get_wtime();
    relu_times[4] = end - start;
    
    // LAYER #13 - Pooling
    start = omp_get_wtime();
    create_load_output_tensor(&tensor9,batch_size,4,4,256);
    max_pooling(&tensor8,&tensor9, batch_size, 8, 8, 256,2,2);
    end = omp_get_wtime();
    pool_times[2] = end - start;
    
    // LAYER #15 - FC
    start = omp_get_wtime();
    create_load_output_tensor(&tensor10,batch_size,1,1,1024);
    create_load_filter(&filter6,4096,1024,1,1);
    create_load_bias(&bias6,1024);
    FC(&tensor9, &filter6, &bias6, &tensor10, batch_size, 4096, 1024);
    end = omp_get_wtime();
    fc_times[0] = end - start;
    
    // LAYER #16 - ReLU
    start = omp_get_wtime();
    ReLU(&tensor10,&tensor10,batch_size,1,1,1024);
    end = omp_get_wtime();
    relu_times[5] = end - start;
    
    // LAYER #17 - FC
    start = omp_get_wtime();
    create_load_output_tensor(&tensor11,batch_size,1,1,10);
    create_load_filter(&filter7,1024,10,1,1);
    create_load_bias(&bias7,10);
    FC(&tensor10, &filter7, &bias7, &tensor11, batch_size, 1024, 10);
    end = omp_get_wtime();
    fc_times[1] = end - start;
    
    // Print timing results
    printf("\n=== Layer-by-Layer Timing Results ===\n");
    printf("Layer 1  - Conv2D (64x64x3 -> 62x62x32):   %.6f seconds\n", conv_times[0]);
    printf("Layer 2  - ReLU:                            %.6f seconds\n", relu_times[0]);
    printf("Layer 3  - MaxPool:                         %.6f seconds\n", pool_times[0]);
    printf("Layer 4  - Conv2D (31x31x32 -> 29x29x64):  %.6f seconds\n", conv_times[1]);
    printf("Layer 5  - ReLU:                            %.6f seconds\n", relu_times[1]);
    printf("Layer 6  - MaxPool:                         %.6f seconds\n", pool_times[1]);
    printf("Layer 7  - Conv2D (14x14x64 -> 12x12x128): %.6f seconds\n", conv_times[2]);
    printf("Layer 8  - ReLU:                            %.6f seconds\n", relu_times[2]);
    printf("Layer 9  - Conv2D (12x12x128 -> 10x10x256):%.6f seconds\n", conv_times[3]);
    printf("Layer 10 - ReLU:                            %.6f seconds\n", relu_times[3]);
    printf("Layer 11 - Conv2D (10x10x256 -> 8x8x256):  %.6f seconds\n", conv_times[4]);
    printf("Layer 12 - ReLU:                            %.6f seconds\n", relu_times[4]);
    printf("Layer 13 - MaxPool:                         %.6f seconds\n", pool_times[2]);
    printf("Layer 15 - FC (4096 -> 1024):              %.6f seconds\n", fc_times[0]);
    printf("Layer 16 - ReLU:                            %.6f seconds\n", relu_times[5]);
    printf("Layer 17 - FC (1024 -> 10):                %.6f seconds\n", fc_times[1]);
    
    // Summary statistics
    double total_conv = 0, total_fc = 0, total_relu = 0, total_pool = 0;
    for(int i = 0; i < 5; i++) total_conv += conv_times[i];
    for(int i = 0; i < 2; i++) total_fc += fc_times[i];
    for(int i = 0; i < 7; i++) total_relu += relu_times[i];
    for(int i = 0; i < 3; i++) total_pool += pool_times[i];
    
    printf("\n=== Summary by Layer Type ===\n");
    printf("Total Conv2D time: %.6f seconds (%.2f%%)\n", total_conv, total_conv/(total_conv+total_fc+total_relu+total_pool)*100);
    printf("Total FC time:     %.6f seconds (%.2f%%)\n", total_fc, total_fc/(total_conv+total_fc+total_relu+total_pool)*100);
    printf("Total ReLU time:   %.6f seconds (%.2f%%)\n", total_relu, total_relu/(total_conv+total_fc+total_relu+total_pool)*100);
    printf("Total Pool time:   %.6f seconds (%.2f%%)\n", total_pool, total_pool/(total_conv+total_fc+total_relu+total_pool)*100);
    
    deallocate_memory();
}

int main() {
    double start_time, run_time;
    start_time = omp_get_wtime();
    cnn();
    run_time = (omp_get_wtime() - start_time);
    printf("\n\nThe model's latency is %f seconds\n", run_time);
    return 0;
}
