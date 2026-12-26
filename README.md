# MicroTorch: High-Performance C++17 Deep Learning Engine

A bare-metal, dependency-free C++17 deep learning runtime and backpropagation framework designed for high-throughput CPU inference and training. Built from first principles without external math libraries (e.g., Eigen, BLAS), **MicroTorch** achieves production-grade execution speeds by pairing strict object-oriented design with low-level SIMD vectorization, OpenMP thread scheduling, and compiler pipeline saturation.

---

## Technical Highlights

* **Zero-Cost OOP Encapsulation:** Maintains strict 2D data encapsulation via `operator()(i, j)` without exposing raw data pointers into neural network layers. Uses compiler force-inlining (`always_inline` / `__forceinline`) to compile abstraction wrappers directly into 1D pointer arithmetic at zero runtime cost.
* **AVX2 SIMD Auto-Vectorization:** Implements contiguous row-major memory layouts paired with `#pragma omp simd` hints, enabling GCC to generate 256-bit AVX2 vector instructions processing 8 single-precision `float` operations per clock cycle.
* **Dynamic Thread Dispatching:** Prevents OpenMP thread-spawning and barrier synchronization overhead on narrow layer outputs by gating parallel loops with dynamic FLOP and row-count guards (`total_flops > 2097152 && m >= 16`).
* **Zero-Allocation Backprop Loop:** Eliminates runtime dynamic heap allocations (`malloc`/`free`) during backward passes by pre-allocating transpose and gradient cache buffers inside layer constructors.
* **Skinny-Matrix Fast-Path:** Dynamically bypasses textbook 6-loop $32 \times 32$ cache tiling for non-square matrices (e.g., $10 \times 512$), removing nested `std::min` branch prediction costs on narrow output features.

---

## Architecture & Design

```text

                 ┌───────────────────────────────────────────┐
                 │          Modular Layer Pipeline           │
                 │  (Linear, ReLU, SoftmaxCrossEntropyLoss)  │
                 └─────────────────────┬─────────────────────┘
                                       │
                                       ▼
                 ┌───────────────────────────────────────────┐
                 │         Matrix Engine (Matrix<T>)         │
                 │   - Force-inlined operator() accessors    │
                 │   - Pre-allocated gradient/transpose state│
                 └─────────────────────┬─────────────────────┘
                                       │
                                       ▼
                 ┌───────────────────────────────────────────┐
                 │        Hardware Execution Kernels         │
                 │   - AVX2 256-bit SIMD (#pragma omp simd)  │
                 │   - Dynamic OpenMP Thread Scheduling      │
                 └───────────────────────────────────────────┘
```

The framework follows PyTorch-style modular abstractions, separating memory management, layer definitions, and optimization routines:

* **`Matrix<T>`:** Row-major storage container handling vector memory, SIMD matrix multiplication (`matrix_multiplication_out`), and in-place transposes (`transpose_out`).
* **`Linear`:** Fully connected dense layer holding weights $W$, bias $b$, and pre-allocated backward buffers ($W^T$, $X^T$, $dW$, $db$).
* **`ReLU`:** Element-wise rectified linear unit activation with pass-through gradient masking.
* **`SoftmaxCrossEntropyLoss`:** Combined numerically stable softmax activation and cross-entropy loss calculation.
* **`SGDOptimizer`:** Stochastic Gradient Descent optimizer updating layer parameters in-place.

---

## Compiler Optimization Deep Dive: Flags & Pipeline Mechanics

A critical factor in achieving peak bare-metal performance was tuning GCC compiler flags to match the underlying CPU pipeline architecture.

### `-O2` vs. `-O3` vs. `-Ofast -funroll-loops`

| Flag | Optimization Strategy | System Impact |
| :--- | :--- | :--- |
| **`-O2`** | Performs baseline optimizations (instruction alignment, basic loop vectorization attempt, standard function inlining). | Strictly adheres to call-stack semantics. May leave `operator()` uninlined inside nested loops if complexity heuristics are exceeded, breaking SIMD auto-vectorization. |
| **`-O3`** | Enables aggressive loop vectorization, inline expansion, and loop tree transformations while strictly preserving IEEE 754 floating-point accuracy. | Inlines element accessors, but strict IEEE 754 rules prevent reordering floating-point operations. Inhibits the compiler from emitting single-cycle Fused Multiply-Add (FMA) instructions. |
| **`-Ofast`** | Unlocks all `-O3` optimizations plus `-ffast-math` (relaxing IEEE 754 non-finite math checks like `NaN` and `Inf`). | Allows GCC to reassociate math instructions into hardware-level **Fused Multiply-Add (FMA)** instructions ($a \times b + c$), doubling vector floating-point throughput. |
| **`-funroll-loops`** | Fully or partially unrolls inner loops whose iteration count can be determined at compile or runtime. | Eliminates branch jump instructions and loop-counter arithmetic inside the innermost `j` vectorization loop, saturating CPU execution ports without stalling execution pipelines. |

---

## Hardware Benchmark & Profiling Results

### Benchmark Setup
* **CPU:** Intel Core i7-10510U (4 Cores / 8 Threads, 15W TDP Mobile Processor)
* **Workload:** 2-Layer Perceptron ($784 \to 128 \to 10$)
* **Dataset Scale:** Batch Size 512 | 50 Batches/Epoch | 100 Epochs (**5,000 Total Steps**)
* **Total Operations:** **~1.1+ Billion FLOPs**

### Performance Optimization Progression

```text
[Baseline: 32x32 Tiling, -O3]      ======================================== 58.4s
[Remove Tiling Overhead]          ============================== 43.2s
[Inlined Accessors + SIMD]         ============================= 41.8s
[Full -Ofast + -funroll-loops]     ======================= 33.0s
```

| Optimization Stage | Flags & Design Changes | Execution Time | Speedup |
| :--- | :--- | :---: | :---: |
| **1. Baseline** | $32 \times 32$ Cache Tiling, `-O3` | 58,440 ms | 1.00x |
| **2. Tiling Bypass** | Removed 6-loop $32 \times 32$ tiling overhead on skinny matrices | 43,276 ms | 1.35x |
| **3. Vectorization & Inlining** | Force-inlined `operator()` + `#pragma omp simd` | 41,874 ms | 1.39x |
| **4. Peak Optimization** | **`-Ofast -funroll-loops -march=native -fopenmp`** | **33,000 ms** | **1.77x** |

> **Result:** The optimized C++ runtime achieved a **43.5% total execution speedup** (reducing runtime from 58.4s down to 33.0s), executing over **33 Million FLOPs per second** directly on a thermal-constrained 15W mobile processor.

---

## Building & Running

### Prerequisites
* C++17 compliant compiler (`g++` 8.0+ or `clang++` 7.0+)
* OpenMP development libraries

### Compilation

To compile with full SIMD, FMA, and loop unrolling optimizations ( Peak Bare-metal Benchmark ) :

```bash
g++ -Ofast -funroll-loops -std=c++17 -Iinclude -march=native -fopenmp src/main.cpp -o microtorch_bench
```

To compile with strict IEEE-754 floating-point accuracy, non-finite checks (`NaN`/`Inf`), and bit-for-bit reproducibility but a bit slower ( Production/IEEE-754 Strict Compliance )

```bash
g++ -O3 -std=c++17 -Iinclude -march=native -fopenmp src/main.cpp -o microtorch_bench
```

### Running the Benchmark

```bash
./microtorch_bench
```

### Code Example: Encapsulated SIMD Matrix Multiplication

```cpp
template <typename T>
void Matrix<T>::matrix_multiplication_out(const Matrix<T> &rhs, Matrix<T> &out) const {
    size_t m = this->rows(), p = this->cols(), n = rhs.cols();
    size_t total_flops = 2 * m * n * p;

    if (out.rows() != m || out.cols() != n) {
        out = Matrix<T>(m, n, static_cast<T>(0.0));
    } else {
        out.fill(static_cast<T>(0.0));
    }

    // Dynamic thread guard: launch OpenMP only when FLOPs and outer row count are large enough
    #pragma omp parallel for schedule(static) if(total_flops > 2097152 && m >= 16)
    for (size_t i = 0; i < m; ++i) {
        for (size_t k = 0; k < p; ++k) {
            T tmp = (*this)(i, k); // Encapsulated & Force-Inlined

            #pragma omp simd
            for (size_t j = 0; j < n; ++j) {
                out(i, j) += tmp * rhs(k, j); // Auto-vectorized AVX2 loop
            }
        }
    }
}
```