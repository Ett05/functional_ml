# FunctionalML

A purely functional machine learning, automatic differentiation, and fused C/NEON kernel compiler library written in **Haskell**.

This project demonstrates how core functional programming principles—**immutability, referential transparency, higher-order functions, GADTs, and type-level shapes**—translate into high-performance ML systems that beat both eager and `torch.compile` PyTorch on `vmap(valueAndGrad)`.

---

## Features

1. **Forward-Mode Automatic Differentiation (`Dual Numbers`)**
   - Implements `Dual a = Dual { val :: a, eps :: a }` where $\varepsilon^2 = 0$.
   - Full `Num`, `Fractional`, and `Floating` instances for exact single-pass derivatives.

2. **Reverse-Mode Automatic Differentiation (`TapeM` DAG Monad)**
   - Linear-time $O(N)$ backpropagation using Vector-Jacobian Products (VJPs).
   - Solves the **"Diamond Problem"** (graph sharing) by accumulating adjoints in reverse topological order (`grad`, `grad2`, `gradN`, `valueAndGradN`).

3. **Zero-Copy `Storable` Buffers & Pure Haskell EDSL → C/NEON Compiler**
   - Pinned `ForeignPtr Double` vectors (`Vec`) with $O(1)$ slicing and strict FFI bounds validation.
   - `Codegen.hs` compiles any arbitrary-depth `ModelSpec` (`ActNone`, `ActReLU`, `ActSigmoid`, `ActTanh`) into a tapeless, stack-allocated ARM64 NEON kernel via `clang -O3 -fno-math-errno` and executes chunks in parallel across all GHC capabilities with zero locks.

4. **Compile-Time Shape-Safe Tensors & Networks (`DataKinds` + `GADTs`)**
   - `Tensor '[m, n]` and `TypedNet i o` catch layer dimension mismatches at compile time and compile directly via `toModelSpec`.

5. **TinyGPT End-to-End Transformer (`GPT.Config` + `GPT.Codegen` + `StorableF32`)**
   - Compile-time shape-verified GPT config (`TypedGPTConfig v t d h l` enforcing `Mod d h ~ 0`).
   - Compiles RMSNorm + Causal Multi-Head Self-Attention + SiLU MLP + Fused Softmax Cross-Entropy + KV-Cached Generation + Pure Fused NEON AdamW into C99/NEON/Apple Accelerate (`cblas_sgemm`).
   - Trains on `data/tiny_shakespeare.txt` (`cabal run tiny-gpt-demo`) and matches PyTorch 2.8.0 autograd across all 111,040 parameters (`max diff: 2.980e-08`).

6. **Pure Neural Networks, Optimizers & Training Loops**
   - Explicit parameter records (`DenseParams`, `MLPParams`), pure state-transition optimizers (`sgdStep`, `adamStep`, `adamWStepF32`), and tail-recursive training loops.

---

## Project Structure

```
functional_ml/
├── functional-ml.cabal            # Cabal build, test, and benchmark definitions (GHC 9.10+)
├── CONVERSATION.md                # Full discussion notes, theory, & FP advantages in ML
├── PROJECT_CONTEXT.md             # Architecture, status, roadmap, and detailed benchmarks
├── README.md                      # Project documentation
├── cbits/                         # Static ARM64 NEON kernels
├── src/
│   ├── FunctionalML.hs            # Library entrypoint
│   └── FunctionalML/
│       ├── Core.hs                # Pure linear algebra ops
│       ├── Autograd/              # Dual (forward) & Reverse (DAG tape) AD
│       ├── NN/                    # Layers, Loss, Optim
│       ├── Tensor/                # Storable (ForeignPtr FFI) & Typed (DataKinds/GADTs)
│       └── Compiler/Codegen.hs    # Pure Haskell -> C99/NEON dynamic kernel compiler
├── app/Main.hs                    # Executable XOR & AD demo
├── test/Main.hs                   # Unit & numerical precision test suite
└── bench/                         # Haskell & PyTorch vmap(grad_and_value) benchmarks
```

---

## How to Build, Test & Benchmark

### Prerequisites
- **GHC** (tested on GHC 9.10.3) & **Cabal** (3.16.1.0)
- **Clang** (for static & dynamically compiled C/NEON kernels)

```bash
# Build library, demo, tests, and benchmarks
cabal build all

# Run the XOR & AD demo
cabal run functional-ml-demo

# Train & generate Shakespeare with TinyGPT
cabal run tiny-gpt-demo

# Run the test suite (FFI bounds, AD precision, auto-compiled 2L/3L kernels, Typed tensors, TinyGPT)
cabal test --test-show-details=direct

# Run the MLP and TinyGPT benchmarks
cabal bench

# Run the head-to-head PyTorch benchmarks (requires torch in .venv)
.venv/bin/python bench/pytorch_vmap_bench.py
.venv/bin/python bench/pytorch_gpt_bench.py
```

---

## Head-to-Head Benchmark Summary (`vmap(valueAndGrad)`, `float64`, 8 Threads)

| Workload | Batch | PyTorch Eager (8T) | PyTorch `torch.compile` (8T) | FunctionalML Auto-Compiled NEON (8T) | Speedup vs `torch.compile` |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **2-Layer MLP (`16→64→4`)** | 64 | 1,710.5 µs | 176.0 µs | **29.0 µs** | **6.1x** |
| **2-Layer MLP (`16→64→4`)** | 256 | 3,210.1 µs | 945.8 µs | **363.0 µs** | **2.6x** |
| **2-Layer MLP (`16→64→4`)** | 1024 | 7,533.2 µs | 992.5 µs | **508.0 µs** | **2.0x** |
| **2-Layer MLP (`16→64→4`)** | 4096 | 26,361.8 µs | 3,281.5 µs | **1,850.0 µs** | **1.8x** |
| **3-Layer MLP (`16→64→32→4`)** | 64 | 1,274.0 µs | 348.2 µs | **166.0 µs** | **2.1x** |
| **3-Layer MLP (`16→64→32→4`)** | 1024 | 23,623.3 µs | 2,379.8 µs | **1,143.0 µs** | **2.1x** |
| **3-Layer MLP (`16→64→32→4`)** | 4096 | 101,435.1 µs | 8,928.6 µs | **4,445.0 µs** | **2.0x** |

For full benchmark tables and methodology, read **[BENCHMARKS.md](file:///Users/giriksetya/Desktop/Coding/functional_ml/BENCHMARKS.md)**.
For architecture context and future milestones, read **[PROJECT_CONTEXT.md](file:///Users/giriksetya/Desktop/Coding/functional_ml/PROJECT_CONTEXT.md)** and **[CONVERSATION.md](file:///Users/giriksetya/Desktop/Coding/functional_ml/CONVERSATION.md)**.

<!--
{
  "portfolio": true,
  "name": "FunctionalML",
  "innieName": "MDR Functional Tensor Compiler",
  "description": "Purely functional ML, autograd, and Haskell EDSL-to-C99/ARM64 NEON kernel compiler with compile-time shape-safe DataKinds/GADTs tensors and an end-to-end TinyGPT Transformer, beating torch.compile by 1.8x–6.1x on vmap(valueAndGrad).",
  "innieDescription": "Tapeless stack-allocated C99/NEON kernel compiler lowering statically typed Haskell tensor graphs.",
  "techStack": ["Haskell", "C99", "ARM64 NEON", "Clang", "FFI", "GADTs"]
}
-->
