// TaskB.c - Performance Evaluation
// Calculates Arithmetic Intensity and FLOPs for CNN layers

#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include <string.h>

// Structure to hold layer performance metrics
typedef struct {
    char name[100];
    unsigned long long flop_count;
    unsigned long long memory_bytes;
    double execution_time;
    double gflops;
    double arithmetic_intensity;
} LayerMetrics;

// Calculate FLOPs for Conv2D layer
unsigned long long calculate_conv2d_flops(int B, int H_in, int W_in, int C_in,
                                         int H_out, int W_out, int C_out,
                                         int K_h, int K_w) {
    // Each output element requires:
    // K_h * K_w * C_in multiplications
    // K_h * K_w * C_in - 1 additions  
    // 1 bias addition
    // Total = 2 * K_h * K_w * C_in FLOPs per output element
    
    unsigned long long flops_per_output = 2ULL * K_h * K_w * C_in;
    unsigned long long total_outputs = (unsigned long long)B * H_out * W_out * C_out;
    
    return flops_per_output * total_outputs;
}

// Calculate memory operations for Conv2D layer
unsigned long long calculate_conv2d_memory(int B, int H_in, int W_in, int C_in,
                                          int H_out, int W_out, int C_out,
                                          int K_h, int K_w) {
    // Memory operations in bytes (assuming float = 4 bytes):
    // Read: input tensor + filter + bias
    // Write: output tensor
    
    unsigned long long input_size = (unsigned long long)B * H_in * W_in * C_in * 4;
    unsigned long long filter_size = (unsigned long long)C_out * K_h * K_w * C_in * 4;
    unsigned long long bias_size = C_out * 4;
    unsigned long long output_size = (unsigned long long)B * H_out * W_out * C_out * 4;
    
    return input_size + filter_size + bias_size + output_size;
}

// Calculate FLOPs for FC layer
unsigned long long calculate_fc_flops(int B, int input_dim, int output_dim) {
    // Each output = input_dim multiplications + input_dim-1 additions + 1 bias
    // ≈ 2 * input_dim FLOPs per output
    return 2ULL * B * input_dim * output_dim;
}

// Calculate memory operations for FC layer
unsigned long long calculate_fc_memory(int B, int input_dim, int output_dim) {
    unsigned long long input_size = (unsigned long long)B * input_dim * 4;
    unsigned long long weight_size = (unsigned long long)output_dim * input_dim * 4;
    unsigned long long bias_size = output_dim * 4;
    unsigned long long output_size = (unsigned long long)B * output_dim * 4;
    
    return input_size + weight_size + bias_size + output_size;
}

int main() {
    printf("TASK B: CNN Performance Evaluation\n");
    printf("===================================\n\n");
    
    int batch_size = 32;
    LayerMetrics layers[7];  // 5 Conv2D + 2 FC
    int idx = 0;
    
    // Layer 1 - Conv2D [64×64×3 → 62×62×32]
    strcpy(layers[idx].name, "Layer 1 - Conv2D");
    layers[idx].flop_count = calculate_conv2d_flops(batch_size, 64, 64, 3, 62, 62, 32, 3, 3);
    layers[idx].memory_bytes = calculate_conv2d_memory(batch_size, 64, 64, 3, 62, 62, 32, 3, 3);
    layers[idx].execution_time = 0.025185;  // From your timing
    layers[idx].gflops = layers[idx].flop_count / (layers[idx].execution_time * 1e9);
    layers[idx].arithmetic_intensity = (double)layers[idx].flop_count / layers[idx].memory_bytes;
    idx++;
    
    // Layer 4 - Conv2D [31×31×32 → 29×29×64]
    strcpy(layers[idx].name, "Layer 4 - Conv2D");
    layers[idx].flop_count = calculate_conv2d_flops(batch_size, 31, 31, 32, 29, 29, 64, 3, 3);
    layers[idx].memory_bytes = calculate_conv2d_memory(batch_size, 31, 31, 32, 29, 29, 64, 3, 3);
    layers[idx].execution_time = 0.135049;
    layers[idx].gflops = layers[idx].flop_count / (layers[idx].execution_time * 1e9);
    layers[idx].arithmetic_intensity = (double)layers[idx].flop_count / layers[idx].memory_bytes;
    idx++;
    
    // Layer 7 - Conv2D [14×14×64 → 12×12×128]
    strcpy(layers[idx].name, "Layer 7 - Conv2D");
    layers[idx].flop_count = calculate_conv2d_flops(batch_size, 14, 14, 64, 12, 12, 128, 3, 3);
    layers[idx].memory_bytes = calculate_conv2d_memory(batch_size, 14, 14, 64, 12, 12, 128, 3, 3);
    layers[idx].execution_time = 0.114546;
    layers[idx].gflops = layers[idx].flop_count / (layers[idx].execution_time * 1e9);
    layers[idx].arithmetic_intensity = (double)layers[idx].flop_count / layers[idx].memory_bytes;
    idx++;
    
    // Layer 9 - Conv2D [12×12×128 → 10×10×256]
    strcpy(layers[idx].name, "Layer 9 - Conv2D");
    layers[idx].flop_count = calculate_conv2d_flops(batch_size, 12, 12, 128, 10, 10, 256, 3, 3);
    layers[idx].memory_bytes = calculate_conv2d_memory(batch_size, 12, 12, 128, 10, 10, 256, 3, 3);
    layers[idx].execution_time = 0.340006;
    layers[idx].gflops = layers[idx].flop_count / (layers[idx].execution_time * 1e9);
    layers[idx].arithmetic_intensity = (double)layers[idx].flop_count / layers[idx].memory_bytes;
    idx++;
    
    // Layer 11 - Conv2D [10×10×256 → 8×8×256]
    strcpy(layers[idx].name, "Layer 11 - Conv2D");
    layers[idx].flop_count = calculate_conv2d_flops(batch_size, 10, 10, 256, 8, 8, 256, 3, 3);
    layers[idx].memory_bytes = calculate_conv2d_memory(batch_size, 10, 10, 256, 8, 8, 256, 3, 3);
    layers[idx].execution_time = 0.457962;
    layers[idx].gflops = layers[idx].flop_count / (layers[idx].execution_time * 1e9);
    layers[idx].arithmetic_intensity = (double)layers[idx].flop_count / layers[idx].memory_bytes;
    idx++;
    
    // Layer 15 - FC [4096 → 1024]
    strcpy(layers[idx].name, "Layer 15 - FC");
    layers[idx].flop_count = calculate_fc_flops(batch_size, 4096, 1024);
    layers[idx].memory_bytes = calculate_fc_memory(batch_size, 4096, 1024);
    layers[idx].execution_time = 0.059327;
    layers[idx].gflops = layers[idx].flop_count / (layers[idx].execution_time * 1e9);
    layers[idx].arithmetic_intensity = (double)layers[idx].flop_count / layers[idx].memory_bytes;
    idx++;
    
    // Layer 17 - FC [1024 → 10]
    strcpy(layers[idx].name, "Layer 17 - FC");
    layers[idx].flop_count = calculate_fc_flops(batch_size, 1024, 10);
    layers[idx].memory_bytes = calculate_fc_memory(batch_size, 1024, 10);
    layers[idx].execution_time = 0.000151;
    layers[idx].gflops = layers[idx].flop_count / (layers[idx].execution_time * 1e9);
    layers[idx].arithmetic_intensity = (double)layers[idx].flop_count / layers[idx].memory_bytes;
    idx++;
    
    // Print Task B1: Arithmetic Intensity
    printf("TASK B1: Arithmetic Intensity\n");
    printf("==============================\n");
    printf("%-20s %20s\n", "Layer", "AI (FLOPs/Byte)");
    printf("%-20s %20s\n", "-----", "---------------");
    for (int i = 0; i < idx; i++) {
        printf("%-20s %20.4f\n", layers[i].name, layers[i].arithmetic_intensity);
    }
    
    // Print Task B2: Achieved FLOPs
    printf("\n\nTASK B2: Achieved FLOPs\n");
    printf("========================\n");
    printf("%-20s %15s %12s %12s\n", "Layer", "FLOP Count", "Time (s)", "GFLOPs");
    printf("%-20s %15s %12s %12s\n", "-----", "----------", "--------", "------");
    for (int i = 0; i < idx; i++) {
        printf("%-20s %15llu %12.6f %12.3f\n", 
               layers[i].name, layers[i].flop_count, 
               layers[i].execution_time, layers[i].gflops);
    }
    
    // Graph data for plotting
    printf("\n\nData for FLOPs vs Layer Graph:\n");
    printf("===============================\n");
    printf("Layer_Number, GFLOPs\n");
    int layer_nums[] = {1, 4, 7, 9, 11, 15, 17};
    for (int i = 0; i < idx; i++) {
        printf("%d, %.3f\n", layer_nums[i], layers[i].gflops);
    }
    
    // Task B3: Theoretical Peak FLOPs
    printf("\n\nTASK B3: Theoretical Peak FLOPs\n");
    printf("================================\n");
    
    // Get CPU info
    double cpu_freq_ghz = 3.5;  // Update with my CPU frequency
    int vector_width = 8;        // AVX2: 8 float operations
    int fma_units = 2;          // modern CPUs have 2 FMA units
    
    double peak_flops = cpu_freq_ghz * 1e9 * vector_width * 2 * fma_units;
    
    printf("CPU Frequency: %.2f GHz\n", cpu_freq_ghz);
    printf("Vector Width (AVX2): %d floats\n", vector_width);
    printf("FMA Units: %d\n", fma_units);
    printf("Theoretical Peak (Single Core): %.2f GFLOPs\n", peak_flops / 1e9);
    
    // Calculate efficiency
    printf("\n\nEfficiency Analysis:\n");
    printf("====================\n");
    for (int i = 0; i < idx; i++) {
        double efficiency = (layers[i].gflops / (peak_flops / 1e9)) * 100;
        printf("%-20s: %.1f%% of peak\n", layers[i].name, efficiency);
    }
    
    return 0;
}
