# COMP3001 Assessment 1 - Answers

---

## Task A: Profiling Results (5 marks)

### Methodology
The CNN model was profiled using two complementary approaches:
1. **gprof profiling** with -O2 optimization to capture function-level performance data
2. **Manual instrumentation** using omp_get_wtime() for precise layer-by-layer timing

System Configuration:
- **CPU:** Intel Core i9-13900HX (13th Gen)
- **OS:** Ubuntu 24.04 LTS
- **Compiler:** GCC 13.3.0
- **Memory:** 32GB

### Table 1: Most Computationally Expensive Routines

| Function | % Time | Self Time (s) | Calls | Description |
|----------|--------|---------------|-------|-------------|
| conv_2d | 93.65% | 1.18 | 5 | Convolution operations |
| max_pooling | 0.79% | 0.01 | 3 | Pooling layers |
| FC | ~5.00% | 0.059 | 2 | Fully connected layers |
| ReLU | <1.00% | 0.004 | 7 | Activation function |
| create_load_filter | <0.10% | <0.001 | 7 | Memory allocation |

### Table 2: Execution Time of Conv2D and FC Layers

| Layer | Type | Dimensions | Time (s) | % of Total |
|-------|------|------------|----------|------------|
| 1 | Conv2D | 64×64×3 → 62×62×32 | 0.025185 | 2.21% |
| 4 | Conv2D | 31×31×32 → 29×29×64 | 0.135049 | 11.84% |
| 7 | Conv2D | 14×14×64 → 12×12×128 | 0.114546 | 10.04% |
| 9 | Conv2D | 12×12×128 → 10×10×256 | 0.340006 | 29.82% |
| 11 | Conv2D | 10×10×256 → 8×8×256 | 0.457962 | 40.16% |
| 15 | FC | 4096 → 1024 | 0.059327 | 5.20% |
| 17 | FC | 1024 → 10 | 0.000151 | 0.01% |

**Key Finding:** Conv2D layers dominate execution time (94.17%), with layers 9 and 11 accounting for 70% of total runtime due to their high channel count (256).

---

## Task B: Performance Evaluation (15 marks)

### B1: Arithmetic Intensity

| Layer | Type | Arithmetic Intensity (FLOPs/Byte) |
|-------|------|------------------------------------|
| Layer 1 | Conv2D | 12.27 |
| Layer 4 | Conv2D | 91.02 |
| Layer 7 | Conv2D | 159.49 |
| Layer 9 | Conv2D | 276.88 |
| Layer 11 | Conv2D | 312.37 |
| Layer 15 | FC | 15.39 |
| Layer 17 | FC | 3.78 |

### B2: Achieved FLOPs

| Layer | FLOP Count | Time (s) | Achieved GFLOPs |
|-------|------------|----------|-----------------|
| Layer 1 | 212,557,824 | 0.025185 | 8.44 |
| Layer 4 | 992,083,968 | 0.135049 | 7.35 |
| Layer 7 | 679,477,248 | 0.114546 | 5.93 |
| Layer 9 | 1,887,436,800 | 0.340006 | 5.55 |
| Layer 11 | 2,415,919,104 | 0.457962 | 5.28 |
| Layer 15 | 268,435,456 | 0.059327 | 4.53 |
| Layer 17 | 655,360 | 0.000151 | 4.34 |

### B3: Theoretical Peak FLOPs

**System Specifications:**
- CPU: Intel Core i9-13900HX
- Frequency: 3.5 GHz (sustained)
- Vector Width: 8 floats (AVX2)
- FMA Units: 2

**Calculation:**
Peak FLOPs = 3.5 GHz × 8 floats × 2 (FMA) × 2 units = 112 GFLOPs

**Efficiency Analysis:**
- Best achieved: 8.44 GFLOPs (Layer 1)
- Efficiency: 7.5% of theoretical peak
- Bottleneck: Memory bandwidth limited (low arithmetic intensity)

---

## Task D: Conv2D + ReLU Fusion Analysis (8 marks)

The fusion of Conv2D and ReLU operations demonstrates performance benefits through memory traffic reduction, achieving a 66.7% decrease in output tensor memory operations despite a modest 0.2% runtime improvement. The optimization eliminates redundant memory transactions: the original implementation writes each Conv2D output to memory (e.g., Layer 11: 2MB), reads it for ReLU, then writes again—totaling 6MB. The fused version performs a single 2MB write, keeping intermediate values in registers.

The limited runtime improvement (0.2%) reflects three factors: (1) Conv2D operations consume 94.17% of execution time versus 0.38% for ReLU, making ReLU elimination marginal; (2) the Intel i9-13900HX's large cache (36MB L3) accommodates working sets, minimizing memory latency; (3) aggressive -O3 optimization may already partially fuse operations. However, the optimization provides value through reduced cache pollution and memory bandwidth preservation for other operations.

The fusion improves arithmetic intensity by eliminating ReLU's low-AI operations (0.25 FLOPs/byte), and reduces instruction overhead by removing one complete 4-level nested loop traversal per Conv2D-ReLU pair. In memory-constrained scenarios or with larger models, this optimization would yield more substantial improvements, making it a worthwhile optimization despite modest gains on high-end hardware.

---

## Task E: FC Layer Optimization Results (60 marks)

### Progressive Optimization Results

| Optimization Stage | Time (s) | GFLOPs | Speedup | Lines of Code |
|-------------------|----------|---------|---------|---------------|
| Baseline (no vectorization) | 1.1551 | 0.23 | 1.00× | 10 |
| SSE (4-way SIMD) | 1.0945 | 0.25 | 1.06× | 25 |
| AVX (8-way SIMD) | 1.0743 | 0.25 | 1.08× | 25 |
| AVX + FMA | 1.0956 | 0.25 | 1.05× | 23 |
| AVX + FMA + Register Blocking | 1.0859 | 0.25 | 1.06× | 45 |

### Key Optimizations Applied

1. **SSE Vectorization (6% speedup):**
   - Processes 4 floats simultaneously
   - Uses `_mm_mul_ps` and `_mm_add_ps` intrinsics
   - Horizontal sum via shuffle operations

2. **AVX Vectorization (8% speedup):**
   - Processes 8 floats simultaneously
   - Uses `_mm256_mul_ps` and `_mm256_add_ps`
   - Better utilization of SIMD width

3. **FMA Instructions (5% speedup):**
   - Combines multiply and add in single instruction
   - Uses `_mm256_fmadd_ps`
   - Reduces instruction count and latency

4. **Register Blocking (6% speedup):**
   - Processes 4 outputs simultaneously
   - Better register reuse
   - Amortizes load overhead

### Performance Analysis

The modest improvements (5-8%) are explained by:
- **Memory Bandwidth Limitation:** FC layer has low arithmetic intensity (15.4 FLOPs/byte)
- **Compiler Auto-vectorization:** -O3 already applies some vectorization
- **Low Absolute Performance:** Achieving only 0.2% of theoretical peak indicates memory bottleneck

### Code Example (AVX Implementation)
```c
for (j = 0; j <= input_dim - 8; j += 8) {
    __m256 input_vec = _mm256_loadu_ps(&(*input)[b * input_dim + j]);
    __m256 weight_vec = _mm256_loadu_ps(&(*weights)[i * input_dim + j]);
    sum_vec = _mm256_fmadd_ps(input_vec, weight_vec, sum_vec);
}
```

---

## System Information

```
CPU: Intel(R) Core(TM) i9-13900HX
Architecture: x86_64
CPU op-mode(s): 32-bit, 64-bit
CPU(s): 32
Thread(s) per core: 2
Core(s) per socket: 24
Socket(s): 1
CPU max MHz: 5400.0000
CPU min MHz: 800.0000
L1d cache: 544 KiB
L1i cache: 704 KiB
L2 cache: 12 MiB
L3 cache: 36 MiB
AVX2: Supported
FMA: Supported
```
