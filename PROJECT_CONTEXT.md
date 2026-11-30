# FunctionalML — Project Context, Status & Benchmarking Guide

This document provides the complete technical context of the `functional_ml` repository: what has been implemented, what remains to be built, and how to benchmark the system.

---

## 1. Project Mission & Core Philosophy

`FunctionalML` is a purely functional machine learning and automatic differentiation library written in **Haskell** (GHC 9.10+). Its goal is to demonstrate how functional programming principles—**immutability, referential transparency, higher-order functions, and algebraic data types**—map directly to modern ML systems (similar to Google's JAX, Flax, and Equinox), without hidden mutable state or side effects.

---

## 2. Repository Layout & Module Responsibilities

```
functional_ml/
├── functional-ml.cabal            # Cabal 3.0 package (GHC2021, base, containers, mtl, array, unix, process)
├── README.md                      # Quickstart, features, and benchmark results
├── CONVERSATION.md                # Theoretical discussion: FP in ML, Haskell vs. OCaml, AD theory
├── PROJECT_CONTEXT.md             # This file: architecture, status, roadmap, and benchmarking
├── cbits/
│   ├── kernels.h                  # C FFI declarations
│   └── kernels.c                  # Static ARM64 NEON kernels (-O3 -fno-math-errno)
├── app/
│   └── Main.hs                    # Runnable demos: Forward AD, Reverse AD, XOR MLP training
├── test/
│   └── Main.hs                    # Zero-dependency test suite (FFI bounds, AD precision, Codegen, Typed)
├── bench/
│   ├── Main.hs                    # Haskell scaling benchmark (Tape vs Static NEON vs Auto-Compiled NEON)
│   └── pytorch_vmap_bench.py      # Head-to-head PyTorch 2.8.0 (eager + torch.compile, 4T & 8T) benchmark
└── src/
    ├── FunctionalML.hs            # Top-level module re-exporting all public APIs
    └── FunctionalML/
        ├── Core.hs                # Pure linear algebra & activations (Vector = [Double], Matrix = [[Double]])
        ├── Autograd/
        │   ├── Dual.hs            # Forward-mode AD via Dual numbers (a + bε, ε² = 0)
        │   └── Reverse.hs         # Reverse-mode AD via State Tape DAG & VJP accumulation (incl. tanhE)
        ├── NN/
        │   ├── Layers.hs          # Immutable parameter records (DenseParams, MLPParams) & forward passes
        │   ├── Loss.hs            # Numerical & differentiable (TapeM) MSE and BCE losses
        │   └── Optim.hs           # Pure state-transition optimizers (sgdStep, adamStep)
        ├── Tensor/
        │   ├── Storable.hs        # Pinned ForeignPtr Double Vec, zero-copy slicing, strict FFI bounds checks
        │   └── Typed.hs           # Compile-time shape-safe Tensor '[...] & TypedNet GADT (DataKinds)
        └── Compiler/
            └── Codegen.hs         # Pure Haskell EDSL -> C99/ARM64 NEON codegen + clang/dlopen runner
```

### Key Implemented Details
1. **Forward-Mode AD (`FunctionalML.Autograd.Dual`)**:
   * `data Dual a = Dual { val :: a, eps :: a }` with `Num`, `Fractional`, and `Floating` instances.
   * `diff :: (Dual Double -> Dual Double) -> Double -> Double` computes exact derivatives in a single forward pass.
2. **Reverse-Mode AD (`FunctionalML.Autograd.Reverse`)**:
   * `TapeM = State Tape` records `Expr` nodes into an `IM.IntMap Node` with `(parentId, partialDerivative)` dependencies.
   * `runTape` sweeps node IDs in descending order (reverse topological order) to accumulate adjoints in **$O(N)$ linear time**, avoiding the exponential "Diamond Problem" when variables are reused.
   * Exports `grad`, `grad2`, `gradN`, `valueAndGradN`, and `tanhE`.
3. **Zero-Copy Storable Vectors & Fused C/NEON Kernels (`FunctionalML.Tensor.Storable`, `cbits/kernels.c`)**:
   * `Vec` wraps pinned `ForeignPtr Double` with $O(1)$ `sliceVec` and `indexVec`.
   * Strict FFI bounds checks (`validateMlpArgs`, `matVecBiasStorable`) guard every C call.
   * `vmapMlpValueAndGradPar` partitions batches across GHC's 8 capabilities via `forkIO` + `MVar` with zero locks and zero data races.
4. **Haskell EDSL → Auto C/NEON Compiler (`FunctionalML.Compiler.Codegen`)**:
   * Compiles any arbitrary-depth `ModelSpec` (`ActNone`, `ActReLU`, `ActSigmoid`, `ActTanh`, `LossMSE`) into a fused tapeless C99 + ARM64 NEON kernel using `clang -O3 -fno-math-errno -shared -fPIC` and loads it dynamically via `dlopen`/`dlsym`.
   * Stack scratchpads and compile-time-constant loop bounds allow Clang to unroll and vectorize every layer.
5. **Compile-Time Shape Safety (`FunctionalML.Tensor.Typed`)**:
   * `Tensor (shape :: [Nat])`, `TypedMLP i h o`, and `TypedNet i o` GADT enforce layer compatibility at compile time using `DataKinds` and `GHC.TypeLits`, converting cleanly to `ModelSpec` via `toModelSpec`.

---

## 3. Current Status

### Completed
- [x] Cabal project scaffolding (`functional-ml.cabal`) with zero external Hackage dependencies.
- [x] Pure linear algebra and activation functions (`Core.hs`).
- [x] Forward-mode automatic differentiation with Dual numbers (`Dual.hs`).
- [x] Reverse-mode automatic differentiation with $O(N)$ DAG tape (`Reverse.hs`).
- [x] Dense and 2-layer MLP layers with explicit parameter separation (`Layers.hs`).
- [x] MSE and Binary Cross-Entropy losses (`Loss.hs`).
- [x] Pure SGD and Adam optimizers (`Optim.hs`).
- [x] Zero-copy `ForeignPtr Double` Storable vectors with strict FFI bounds validation (`Storable.hs`).
- [x] Pure Haskell EDSL → C/ARM64 NEON dynamic kernel compiler for arbitrary sequential MLPs (`Codegen.hs`).
- [x] Compile-time shape-verified `Tensor '[...]` and `TypedNet` GADT (`Typed.hs`).
- [x] Comprehensive test suite (`test/Main.hs`) covering FFI bounds, `Dual`/`Reverse` precision, 2L & 3L auto-compiled kernels, typed tensor ops, TinyGPT finite-diff gradients, KV-cache exactness, and pure AdamW.
- [x] Head-to-head benchmark suite (`bench/Main.hs`, `bench/GPTBench.hs`, `bench/pytorch_vmap_bench.py`, `bench/pytorch_gpt_bench.py`) against PyTorch 2.8.0 (eager & `torch.compile`, 8T).
- [x] End-to-end TinyGPT (`GPT.Config`, `GPT.Codegen`, `StorableF32`, `app/TinyGPTDemo.hs`) compiled to C99/ARM64 NEON/Apple Accelerate, matching PyTorch autograd to `2.980e-08` across all 111,040 parameters.

### Left To Do (Future Milestones)
- [ ] **Apple Silicon Metal GPU Backend:** Emit `.metal` compute shaders from `Codegen.hs` using `MTLStorageModeShared` Unified Memory for massive batches (`B >= 16384`).
- [ ] **Generic N-Dimensional Tensor & Broadcasting:** Generalize `Tensor` beyond 1D/2D and sequential MLPs (e.g. residual/branching DAGs, CNN/attention layers).
- [ ] **PyTree / Generic Parameter Traversal:** Replace manual parameter packing with a `PyTree` / `treeMap` abstraction over arbitrary nested records.

---

## 4. Benchmarking Strategy & Verified Results

### Primary Competitive Target: `vmap(grad(loss))` vs. PyTorch 2.8.0
Workload: per-sample `valueAndGrad` (`float64`, Apple Silicon CPU, strict IEEE-754 `-O3 -fno-math-errno`, matched 8 threads):

#### 2-Layer MLP (`16 -> 64 -> 4`, ReLU → Sigmoid → MSE, 1,348 params/sample)

| Batch | PyTorch Eager (8T) | PyTorch `torch.compile` (8T) | FunctionalML Static NEON (8T) | FunctionalML Auto-Compiled NEON (8T) |
| ---: | ---: | ---: | ---: | ---: |
| **64** | 1,710.5 µs | 176.0 µs | 44.0 µs | **29.0 µs** (6.1x vs compile) |
| **256** | 3,210.1 µs | 945.8 µs | 656.0 µs | **363.0 µs** (2.6x vs compile) |
| **1024** | 7,533.2 µs | 992.5 µs | 698.0 µs | **508.0 µs** (2.0x vs compile) |
| **4096** | 26,361.8 µs | 3,281.5 µs | 2,035.0 µs | **1,850.0 µs** (1.8x vs compile) |

#### 3-Layer MLP (`16 -> 64 -> 32 -> 4`, ReLU → Tanh → Sigmoid → MSE, 3,300 params/sample)

| Batch | PyTorch Eager (8T) | PyTorch `torch.compile` (8T) | FunctionalML Auto-Compiled NEON (1T) | FunctionalML Auto-Compiled NEON (8T) |
| ---: | ---: | ---: | ---: | ---: |
| **64** | 1,274.0 µs | 348.2 µs | 179.0 µs | **166.0 µs** (2.1x vs compile) |
| **256** | 3,655.4 µs | 741.3 µs | 737.0 µs | **297.0 µs** (2.5x vs compile) |
| **1024** | 23,623.3 µs | 2,379.8 µs | 3,549.0 µs | **1,143.0 µs** (2.1x vs compile) |
| **4096** | 101,435.1 µs | 8,928.6 µs | 14,505.0 µs | **4,445.0 µs** (2.0x vs compile) |

### Running Tests & Benchmarks
```bash
cabal test --test-show-details=direct
cabal bench
.venv/bin/python bench/pytorch_vmap_bench.py
```
