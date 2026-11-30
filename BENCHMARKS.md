# FunctionalML Benchmarks

Head-to-head benchmark report comparing **FunctionalML** (pure Haskell + zero-copy `Storable` FFI + auto-compiled C99/ARM64 NEON kernels) against **PyTorch 2.8.0** (`torch.func.vmap(grad_and_value(...))`, both eager and `torch.compile`).

---

## 1. Environment & Methodology

* **Hardware:** Apple Silicon (`arm64`)
* **Haskell Toolchain:** GHC 9.10.3 (`-O2 -threaded -rtsopts -with-rtsopts=-N`, 8 capabilities)
* **C Compiler & Flags:** Apple Clang 21 (`-O3 -fno-math-errno`, strict IEEE-754 floating-point semantics — no `-ffast-math`)
* **PyTorch Baseline:** PyTorch 2.8.0, `torch.float64`, CPU (`torch.set_num_threads(4)` default & `torch.set_num_threads(8)` matched)
* **Workload:** Per-sample forward + loss + gradient (`vmap(valueAndGrad)`) across batch sizes `64, 256, 1024, 4096`
* **Timing Protocol:** Warmup iterations followed by 25 timed iterations (3 iterations for slow pure-list `[Double]` tape); metrics report **Min**, **Median (Med)**, and **p95** latency in microseconds (µs) and throughput in samples/sec.

---

## 2. Numerical Correctness Verification

Before timing, every C/NEON backend is verified against the pure Haskell `Reverse.hs` DAG tape (`valueAndGradN` / `evalModelSpecTape`) in `cabal test` and `cabal bench`:

| Kernel | Max Loss Diff vs. `Reverse.hs` | Max Gradient Diff vs. `Reverse.hs` | Status |
| :--- | ---: | ---: | :---: |
| **Static 2-Layer C/NEON** (`16→64→4`) | `1.110e-16` | `7.251e-16` | PASS |
| **Auto-Compiled 2-Layer C/NEON** (`16→64→4`) | `1.110e-16` | `7.251e-16` | PASS |
| **Auto-Compiled 3-Layer C/NEON** (`16→64→32→4`) | `4.441e-16` | `1.110e-16` | PASS |

---

## 3. 2-Layer MLP (`16 → 64 → 4`, ReLU → Sigmoid → MSE, 1,348 params/sample)

| Batch | Backend | Min (µs) | Med (µs) | p95 (µs) | Samples/sec | Speedup (Auto Par vs. PyTorch) |
| ---: | :--- | ---: | ---: | ---: | ---: | :---: |
| **64** | Haskell Tape (`[Double]`) | 87,120.0 | 89,900.0 | 131,110.0 | 712 | — |
| **64** | PyTorch Eager (4T) | 468.5 | 492.9 | 816.7 | 129,850 | 17.0x |
| **64** | PyTorch Eager (8T) | 907.5 | 1,710.5 | 3,788.5 | 37,417 | 59.0x |
| **64** | PyTorch `torch.compile` (8T) | 164.5 | 176.0 | 202.2 | 363,723 | **6.1x** |
| **64** | FunctionalML Static NEON (1T) | 43.0 | 44.0 | 149.0 | 1,454,545 | — |
| **64** | FunctionalML Static NEON (8T) | 43.0 | 44.0 | 141.0 | 1,454,545 | — |
| **64** | **FunctionalML Auto-Compiled NEON (8T)** | **27.0** | **29.0** | **78.0** | **2,206,897** | Baseline |
| **256** | Haskell Tape (`[Double]`) | 337,956.0 | 343,390.0 | 492,253.0 | 746 | — |
| **256** | PyTorch Eager (4T) | 1,119.7 | 1,200.8 | 1,619.5 | 213,185 | 3.3x |
| **256** | PyTorch Eager (8T) | 1,922.4 | 3,210.1 | 5,944.5 | 79,749 | 8.8x |
| **256** | PyTorch `torch.compile` (8T) | 488.8 | 945.8 | 1,801.4 | 270,661 | **2.6x** |
| **256** | FunctionalML Static NEON (1T) | 227.0 | 728.0 | 2,413.0 | 351,648 | — |
| **256** | FunctionalML Static NEON (8T) | 108.0 | 656.0 | 1,262.0 | 390,244 | — |
| **256** | **FunctionalML Auto-Compiled NEON (8T)** | **125.0** | **363.0** | **1,425.0** | **705,234** | Baseline |
| **1024** | PyTorch Eager (4T) | 5,193.6 | 5,508.0 | 11,621.0 | 185,913 | 10.8x |
| **1024** | PyTorch Eager (8T) | 6,018.2 | 7,533.2 | 9,203.7 | 135,931 | 14.8x |
| **1024** | PyTorch `torch.compile` (8T) | 840.5 | 992.5 | 1,785.7 | 1,031,695 | **2.0x** |
| **1024** | FunctionalML Static NEON (1T) | 909.0 | 1,171.0 | 2,523.0 | 874,466 | — |
| **1024** | FunctionalML Static NEON (8T) | 518.0 | 698.0 | 1,605.0 | 1,467,049 | — |
| **1024** | **FunctionalML Auto-Compiled NEON (8T)** | **426.0** | **508.0** | **914.0** | **2,015,748** | Baseline |
| **4096** | PyTorch Eager (4T) | 21,120.6 | 22,278.2 | 60,778.3 | 183,856 | 12.0x |
| **4096** | PyTorch Eager (8T) | 23,251.8 | 26,361.8 | 36,906.0 | 155,376 | 14.2x |
| **4096** | PyTorch `torch.compile` (8T) | 2,951.6 | 3,281.5 | 3,796.2 | 1,248,226 | **1.8x** |
| **4096** | FunctionalML Static NEON (1T) | 3,947.0 | 4,182.0 | 4,890.0 | 979,436 | — |
| **4096** | FunctionalML Static NEON (8T) | 1,854.0 | 2,035.0 | 2,555.0 | 2,012,776 | — |
| **4096** | **FunctionalML Auto-Compiled NEON (8T)** | **1,625.0** | **1,850.0** | **2,479.0** | **2,214,054** | Baseline |

---

## 4. 3-Layer MLP (`16 → 64 → 32 → 4`, ReLU → Tanh → Sigmoid → MSE, 3,300 params/sample)

Generated automatically from `TypedNet 16 4` → `toModelSpec` → `compileKernel`:

| Batch | Backend | Min (µs) | Med (µs) | p95 (µs) | Samples/sec | Speedup (Auto Par vs. PyTorch) |
| ---: | :--- | ---: | ---: | ---: | ---: | :---: |
| **64** | PyTorch Eager (8T) | 1,019.8 | 1,274.0 | 1,647.3 | 50,235 | 7.7x |
| **64** | PyTorch `torch.compile` (8T) | 287.7 | 348.2 | 453.5 | 183,798 | **2.1x** |
| **64** | FunctionalML Auto-Compiled 3L (1T) | 166.0 | 179.0 | 279.0 | 357,542 | — |
| **64** | **FunctionalML Auto-Compiled 3L (8T)** | **160.0** | **166.0** | **237.0** | **385,542** | Baseline |
| **256** | PyTorch Eager (8T) | 3,567.5 | 3,655.4 | 4,337.5 | 70,034 | 12.3x |
| **256** | PyTorch `torch.compile` (8T) | 674.1 | 741.3 | 992.7 | 345,324 | **2.5x** |
| **256** | FunctionalML Auto-Compiled 3L (1T) | 686.0 | 737.0 | 816.0 | 347,354 | — |
| **256** | **FunctionalML Auto-Compiled 3L (8T)** | **238.0** | **297.0** | **362.0** | **861,953** | Baseline |
| **1024** | PyTorch Eager (8T) | 22,499.5 | 23,623.3 | 24,072.7 | 43,347 | 20.7x |
| **1024** | PyTorch `torch.compile` (8T) | 2,155.2 | 2,379.8 | 2,807.0 | 430,282 | **2.1x** |
| **1024** | FunctionalML Auto-Compiled 3L (1T) | 2,926.0 | 3,549.0 | 4,286.0 | 288,532 | — |
| **1024** | **FunctionalML Auto-Compiled 3L (8T)** | **960.0** | **1,143.0** | **1,755.0** | **895,888** | Baseline |
| **4096** | PyTorch Eager (8T) | 91,145.8 | 101,435.1 | 114,198.0 | 40,380 | 22.8x |
| **4096** | PyTorch `torch.compile` (8T) | 8,012.8 | 8,928.6 | 10,406.6 | 458,751 | **2.0x** |
| **4096** | FunctionalML Auto-Compiled 3L (1T) | 13,631.0 | 14,505.0 | 16,909.0 | 282,385 | — |
| **4096** | **FunctionalML Auto-Compiled 3L (8T)** | **3,823.0** | **4,445.0** | **5,304.0** | **921,485** | Baseline |

---

## 5. Why `FunctionalML` Beats Both Eager and `torch.compile`

1. **Tapeless L1 Stack Scratchpad:** Each sample executes forward + loss + backward back-to-back in a single tight loop using a stack-allocated scratchpad (`stack_buf`), eliminating intermediate batched DRAM tensor allocations.
2. **Compile-Time-Constant NEON Loop Unrolling:** `Codegen.hs` bakes layer dimensions (`16`, `64`, `32`, `4`) as literal C constants, letting Clang unroll and vectorize `float64x2_t` / `vfmaq_f64` loops more aggressively than the generic static kernel.
3. **Zero Dispatch Overhead:** Haskell crosses FFI once per worker thread, avoiding Python + `torch.func` + C++ ATen per-op dispatch.
4. **Lock-Free FP Parallelism:** Because `vmap(valueAndGrad)` maps purely over samples with disjoint output slices, GHC's 8 capabilities run completely lock-free with zero data races.

---

## 6. Reproducing

```bash
# Run correctness & bounds tests
cabal test --test-show-details=direct

# Run Haskell Static + Auto-Compiled NEON benchmarks
cabal bench

# Run PyTorch 2.8.0 (eager + torch.compile) benchmarks
.venv/bin/python bench/pytorch_vmap_bench.py
```

---

## 7. TinyGPT End-to-End Transformer Benchmarks (`float32`, 8 Threads)

Compares **FunctionalML TinyGPT** (`TypedGPTConfig` → C99 + ARM64 NEON `float32x4_t` + Apple Accelerate `cblas_sgemm` + lock-free 8-capability parallel batching + pure fused NEON AdamW) against **PyTorch 2.8.0** (`torch.set_num_threads(8)`, eager & `torch.compile`) on an identical modern Transformer (`RMSNorm + Causal MHA + SiLU MLP + Untied LM Head + Fused Softmax Cross-Entropy`).

### Cross-Framework PyTorch Autograd Equivalence (`TinyGPT-Small`, `B=4`, 111,040 params)
* **Loss:** FunctionalML `4.169518` vs. PyTorch `4.169518` (**diff: `0.000e+00`**)
* **All 111,040 Gradients:** **Max diff `2.980e-08`** (mean diff `1.009e-09`)

### TinyGPT-Small (`V=65, T=64, D=64, H=4, L=2`, 111,040 params)

| Workload | Batch | PyTorch Eager (8T) | PyTorch `torch.compile` (8T) | **FunctionalML (8T)** | Speedup (vs. Eager / `torch.compile`) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **Train Step (Fwd+Bwd+AdamW)** | 16 | 11.707 ms (`87.5k tok/s`) | 7.556 ms (`135.5k tok/s`) | **2.633 ms** (`388.9k tok/s`) | **4.4x / 2.9x** |
| **Train Step (Fwd+Bwd+AdamW)** | 32 | 15.552 ms (`131.7k tok/s`) | 12.176 ms (`168.2k tok/s`) | **4.638 ms** (`441.6k tok/s`) | **3.4x / 2.6x** |
| **DP-SGD `vmap(valueAndGrad)`** | 16 | 23.063 ms (`694 smp/s`) | 7.840 ms (`2,041 smp/s`) | **2.253 ms** (`7,102 smp/s`) | **10.2x / 3.5x** |
| **DP-SGD `vmap(valueAndGrad)`** | 32 | 44.875 ms (`713 smp/s`) | 13.935 ms (`2,296 smp/s`) | **4.844 ms** (`6,606 smp/s`) | **9.3x / 2.9x** |
| **KV-Cache Generation (60 tok)** | 1 | 19.886 ms (`3,017 tok/s`) | — | **0.723 ms** (**82,988 tok/s**) | **27.5x** |

### TinyGPT-Medium (`V=65, T=64, D=128, H=4, L=2`, 418,688 params)

| Workload | Batch | PyTorch Eager (8T) | PyTorch `torch.compile` (8T) | **FunctionalML (8T)** | Speedup (vs. Eager / `torch.compile`) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **Train Step (Fwd+Bwd+AdamW)** | 16 | 21.129 ms (`48.5k tok/s`) | 12.013 ms (`85.2k tok/s`) | **8.534 ms** (`120.0k tok/s`) | **2.5x / 1.4x** |
| **Train Step (Fwd+Bwd+AdamW)** | 32 | 23.631 ms (`86.7k tok/s`) | 19.308 ms (`106.1k tok/s`) | **14.288 ms** (`143.3k tok/s`) | **1.7x / 1.4x** |
| **DP-SGD `vmap(valueAndGrad)`** | 16 | 59.554 ms (`269 smp/s`) | 15.251 ms (`1,049 smp/s`) | **6.776 ms** (`2,361 smp/s`) | **8.8x / 2.3x** |
| **DP-SGD `vmap(valueAndGrad)`** | 32 | 115.918 ms (`276 smp/s`) | 30.376 ms (`1,053 smp/s`) | **14.021 ms** (`2,282 smp/s`) | **8.3x / 2.2x** |
| **KV-Cache Generation (60 tok)** | 1 | 21.454 ms (`2,797 tok/s`) | — | **2.599 ms** (**23,086 tok/s**) | **8.3x** |

### Reproducing TinyGPT Benchmarks & Demo

```bash
# Run TinyGPT Haskell benchmark (also exports /tmp verification fixture)
cabal bench functional-ml-gpt-bench

# Verify exact gradient equivalence vs PyTorch autograd & run PyTorch GPT benchmarks
.venv/bin/python bench/pytorch_gpt_bench.py

# Train & generate on TinyShakespeare
cabal run tiny-gpt-demo
```
