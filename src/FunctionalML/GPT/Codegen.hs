{-# LANGUAGE ForeignFunctionInterface #-}
{-# LANGUAGE StrictData #-}
{-# LANGUAGE TypeApplications #-}
module FunctionalML.GPT.Codegen
  ( CompiledGPT (..)
  , emitGPTKernelC
  , compileGPT
  , freeCompiledGPT
  , withCompiledGPT
  , gptBatchValueAndGrad
  , gptBatchValueAndGradPar
  , gptVmapValueAndGradPar
  , gptForwardLogits
  , gptStepKVAll
  , gptGenerate
  ) where

import Control.Concurrent (forkIO, newEmptyMVar, putMVar, takeMVar)
import Control.Exception (SomeException, bracket, catch)
import Control.Monad (forM, forM_)
import Data.Bits (shiftR)
import Data.Int (Int32)
import Data.Word (Word64)
import Foreign.C.Types (CFloat (..), CInt (..))
import Foreign.ForeignPtr (mallocForeignPtrArray, withForeignPtr)
import Foreign.Marshal.Alloc (alloca)
import Foreign.Marshal.Array (peekArray)
import Foreign.Ptr (FunPtr, Ptr, castPtr, plusPtr)
import Foreign.Storable (peek, sizeOf)
import GHC.Clock (getMonotonicTimeNSec)
import GHC.Conc (getNumCapabilities)
import System.Directory (getTemporaryDirectory, removeFile)
import System.Exit (ExitCode (..))
import System.FilePath ((</>))
import System.IO.Unsafe (unsafePerformIO)
import System.Posix.DynamicLinker (DL, RTLDFlags (RTLD_NOW), dlclose, dlopen, dlsym)
import System.Process (readProcessWithExitCode)

import FunctionalML.GPT.Config
  ( GPTConfig (..)
  , gptFFDim
  , gptHeadDim
  , gptLayerParamCount
  , gptParamCount
  , validateGPTConfig
  )
import FunctionalML.Tensor.StorableF32
  ( VecF32 (..)
  , VecI32 (..)
  , vecF32Length
  , vecI32Length
  , withVecF32Ptr
  , withVecI32Ptr
  )

type GPTChunkAccumFn =
     Ptr CFloat
  -> Ptr Int32
  -> Ptr Int32
  -> Ptr CFloat
  -> Ptr CFloat
  -> CInt
  -> IO ()

type GPTChunkVmapFn =
     Ptr CFloat
  -> Ptr Int32
  -> Ptr Int32
  -> Ptr CFloat
  -> Ptr CFloat
  -> CInt
  -> IO ()

type GPTForwardLogitsFn =
     Ptr CFloat
  -> Ptr Int32
  -> Ptr CFloat
  -> IO ()

type GPTStepKVFn =
     Ptr CFloat
  -> Int32
  -> CInt
  -> Ptr CFloat
  -> Ptr CFloat
  -> IO ()

type VecAddFn =
     Ptr CFloat
  -> Ptr CFloat
  -> CInt
  -> IO ()

type VecScaleFn =
     Ptr CFloat
  -> CInt
  -> CFloat
  -> IO ()

foreign import ccall "dynamic"
  mkChunkAccumFn :: FunPtr GPTChunkAccumFn -> GPTChunkAccumFn

foreign import ccall "dynamic"
  mkChunkVmapFn :: FunPtr GPTChunkVmapFn -> GPTChunkVmapFn

foreign import ccall "dynamic"
  mkForwardLogitsFn :: FunPtr GPTForwardLogitsFn -> GPTForwardLogitsFn

foreign import ccall "dynamic"
  mkStepKVFn :: FunPtr GPTStepKVFn -> GPTStepKVFn

foreign import ccall "dynamic"
  mkVecAddFn :: FunPtr VecAddFn -> VecAddFn

foreign import ccall "dynamic"
  mkVecScaleFn :: FunPtr VecScaleFn -> VecScaleFn

-- | Handle to a dynamically compiled and loaded C99/NEON/Accelerate GPT kernel library.
data CompiledGPT = CompiledGPT
  { cgConfig        :: !GPTConfig
  , cgDL            :: !DL
  , cgChunkAccum    :: !GPTChunkAccumFn
  , cgChunkVmap     :: !GPTChunkVmapFn
  , cgForwardLogits :: !GPTForwardLogitsFn
  , cgStepKV        :: !GPTStepKVFn
  , cgVecAdd        :: !VecAddFn
  , cgVecScale      :: !VecScaleFn
  , cgCPath         :: !FilePath
  , cgLibPath       :: !FilePath
  }

-- | Emit a self-contained C99 + ARM64 NEON + Apple Accelerate kernel for a GPTConfig.
emitGPTKernelC :: GPTConfig -> String
emitGPTKernelC cfg =
  case validateGPTConfig cfg of
    Left err -> error ("emitGPTKernelC: " ++ err)
    Right () ->
      let v = gptVocab cfg
          t = gptSeqLen cfg
          d = gptDModel cfg
          h = gptNHeads cfg
          hd = gptHeadDim cfg
          ff = gptFFDim cfg
          l = gptNLayers cfg
          lStride = gptLayerParamCount cfg
          np = gptParamCount cfg
      in unlines
        [ "#define ACCELERATE_NEW_LAPACK 1"
        , "#include <Accelerate/Accelerate.h>"
        , "#include <math.h>"
        , "#include <stdint.h>"
        , "#include <stdlib.h>"
        , "#include <string.h>"
        , ""
        , "#ifdef __aarch64__"
        , "#include <arm_neon.h>"
        , "#endif"
        , ""
        , "#define FML_V " ++ show v
        , "#define FML_T " ++ show t
        , "#define FML_D " ++ show d
        , "#define FML_H " ++ show h
        , "#define FML_HD " ++ show hd
        , "#define FML_FF " ++ show ff
        , "#define FML_L " ++ show l
        , "#define FML_LSTRIDE " ++ show lStride
        , "#define FML_NP " ++ show np
        , "#define FML_WTE_OFF 0"
        , "#define FML_WPE_OFF (FML_V * FML_D)"
        , "#define FML_LAYERS_OFF (FML_WPE_OFF + FML_T * FML_D)"
        , "#define FML_LNF_OFF (FML_LAYERS_OFF + FML_L * FML_LSTRIDE)"
        , "#define FML_LM_HEAD_OFF (FML_LNF_OFF + FML_D)"
        , ""
        , "static inline float fml_dot_f32(const float* __restrict a, const float* __restrict b, int n) {"
        , "#ifdef __aarch64__"
        , "    float32x4_t acc0 = vdupq_n_f32(0.0f);"
        , "    float32x4_t acc1 = vdupq_n_f32(0.0f);"
        , "    int i = 0;"
        , "    for (; i + 8 <= n; i += 8) {"
        , "        float32x4_t va0 = vld1q_f32(a + i);"
        , "        float32x4_t vb0 = vld1q_f32(b + i);"
        , "        float32x4_t va1 = vld1q_f32(a + i + 4);"
        , "        float32x4_t vb1 = vld1q_f32(b + i + 4);"
        , "        acc0 = vfmaq_f32(acc0, va0, vb0);"
        , "        acc1 = vfmaq_f32(acc1, va1, vb1);"
        , "    }"
        , "    float32x4_t s4 = vaddq_f32(acc0, acc1);"
        , "    float sum = vaddvq_f32(s4);"
        , "    for (; i < n; i++) sum += a[i] * b[i];"
        , "    return sum;"
        , "#else"
        , "    float sum = 0.0f;"
        , "    for (int i = 0; i < n; i++) sum += a[i] * b[i];"
        , "    return sum;"
        , "#endif"
        , "}"
        , ""
        , "static inline void fml_axpy_f32(float alpha, const float* __restrict x, float* __restrict y, int n) {"
        , "#ifdef __aarch64__"
        , "    float32x4_t va = vdupq_n_f32(alpha);"
        , "    int i = 0;"
        , "    for (; i + 4 <= n; i += 4) {"
        , "        float32x4_t vx = vld1q_f32(x + i);"
        , "        float32x4_t vy = vld1q_f32(y + i);"
        , "        vst1q_f32(y + i, vfmaq_f32(vy, va, vx));"
        , "    }"
        , "    for (; i < n; i++) y[i] += alpha * x[i];"
        , "#else"
        , "    for (int i = 0; i < n; i++) y[i] += alpha * x[i];"
        , "#endif"
        , "}"
        , ""
        , "static void rmsnorm_fwd(const float* __restrict x, const float* __restrict g, float* __restrict y, float* __restrict inv_rms, int T, int D) {"
        , "    const float inv_d = 1.0f / (float)D;"
        , "    for (int t = 0; t < T; t++) {"
        , "        const float* xr = x + t * D;"
        , "        float* yr = y + t * D;"
        , "        float ss = fml_dot_f32(xr, xr, D) * inv_d + 1e-5f;"
        , "        float ir = 1.0f / sqrtf(ss);"
        , "        inv_rms[t] = ir;"
        , "#ifdef __aarch64__"
        , "        float32x4_t vir = vdupq_n_f32(ir);"
        , "        int d = 0;"
        , "        for (; d + 4 <= D; d += 4) {"
        , "            float32x4_t vx = vld1q_f32(xr + d);"
        , "            float32x4_t vg = vld1q_f32(g + d);"
        , "            vst1q_f32(yr + d, vmulq_f32(vmulq_f32(vx, vir), vg));"
        , "        }"
        , "        for (; d < D; d++) yr[d] = xr[d] * ir * g[d];"
        , "#else"
        , "        for (int d = 0; d < D; d++) yr[d] = xr[d] * ir * g[d];"
        , "#endif"
        , "    }"
        , "}"
        , ""
        , "static void rmsnorm_bwd(const float* __restrict x, const float* __restrict g, const float* __restrict inv_rms, const float* __restrict dy, float* __restrict dx, float* __restrict dg, int T, int D) {"
        , "    const float inv_d = 1.0f / (float)D;"
        , "    for (int t = 0; t < T; t++) {"
        , "        const float* xr = x + t * D;"
        , "        const float* dyr = dy + t * D;"
        , "        float* dxr = dx + t * D;"
        , "        float ir = inv_rms[t];"
        , "        float dot_sum = 0.0f;"
        , "#ifdef __aarch64__"
        , "        float32x4_t vdot = vdupq_n_f32(0.0f);"
        , "        float32x4_t vir = vdupq_n_f32(ir);"
        , "        int d = 0;"
        , "        for (; d + 4 <= D; d += 4) {"
        , "            float32x4_t vu = vmulq_f32(vld1q_f32(xr + d), vir);"
        , "            float32x4_t vdy = vld1q_f32(dyr + d);"
        , "            float32x4_t vg = vld1q_f32(g + d);"
        , "            float32x4_t vdg = vld1q_f32(dg + d);"
        , "            vst1q_f32(dg + d, vfmaq_f32(vdg, vdy, vu));"
        , "            vdot = vfmaq_f32(vdot, vmulq_f32(vdy, vg), vu);"
        , "        }"
        , "        dot_sum = vaddvq_f32(vdot);"
        , "        for (; d < D; d++) {"
        , "            float u = xr[d] * ir;"
        , "            dg[d] += dyr[d] * u;"
        , "            dot_sum += dyr[d] * g[d] * u;"
        , "        }"
        , "        float c = dot_sum * inv_d;"
        , "        float32x4_t vc = vdupq_n_f32(c);"
        , "        d = 0;"
        , "        for (; d + 4 <= D; d += 4) {"
        , "            float32x4_t vu = vmulq_f32(vld1q_f32(xr + d), vir);"
        , "            float32x4_t vdy = vld1q_f32(dyr + d);"
        , "            float32x4_t vg = vld1q_f32(g + d);"
        , "            float32x4_t vdx = vld1q_f32(dxr + d);"
        , "            float32x4_t term = vsubq_f32(vmulq_f32(vdy, vg), vmulq_f32(vu, vc));"
        , "            vst1q_f32(dxr + d, vfmaq_f32(vdx, vir, term));"
        , "        }"
        , "        for (; d < D; d++) {"
        , "            float u = xr[d] * ir;"
        , "            dxr[d] += ir * (dyr[d] * g[d] - u * c);"
        , "        }"
        , "#else"
        , "        for (int d = 0; d < D; d++) {"
        , "            float u = xr[d] * ir;"
        , "            dg[d] += dyr[d] * u;"
        , "            dot_sum += dyr[d] * g[d] * u;"
        , "        }"
        , "        float c = dot_sum * inv_d;"
        , "        for (int d = 0; d < D; d++) {"
        , "            float u = xr[d] * ir;"
        , "            dxr[d] += ir * (dyr[d] * g[d] - u * c);"
        , "        }"
        , "#endif"
        , "    }"
        , "}"
        , ""
        , "static void silu_fwd(const float* __restrict z, float* __restrict y, int n) {"
        , "    for (int i = 0; i < n; i++) {"
        , "        float zi = z[i];"
        , "        y[i] = zi / (1.0f + expf(-zi));"
        , "    }"
        , "}"
        , ""
        , "static void silu_bwd(const float* __restrict z, const float* __restrict dy, float* __restrict dz, int n) {"
        , "    for (int i = 0; i < n; i++) {"
        , "        float zi = z[i];"
        , "        float s = 1.0f / (1.0f + expf(-zi));"
        , "        dz[i] = dy[i] * s * (1.0f + zi * (1.0f - s));"
        , "    }"
        , "}"
        , ""
        , "static void causal_attn_fwd(const float* __restrict qkv, float* __restrict att, float* __restrict out) {"
        , "    const float scale = 1.0f / sqrtf((float)FML_HD);"
        , "    memset(out, 0, (size_t)(FML_T * FML_D) * sizeof(float));"
        , "    for (int h = 0; h < FML_H; h++) {"
        , "        float* att_h = att + h * (FML_T * FML_T);"
        , "        for (int t = 0; t < FML_T; t++) {"
        , "            const float* q_ht = qkv + t * (3 * FML_D) + h * FML_HD;"
        , "            float* p_row = att_h + t * FML_T;"
        , "            float max_s = -1e30f;"
        , "            for (int j = 0; j <= t; j++) {"
        , "                const float* k_hj = qkv + j * (3 * FML_D) + FML_D + h * FML_HD;"
        , "                float s = fml_dot_f32(q_ht, k_hj, FML_HD) * scale;"
        , "                p_row[j] = s;"
        , "                if (s > max_s) max_s = s;"
        , "            }"
        , "            float sum_exp = 0.0f;"
        , "            for (int j = 0; j <= t; j++) {"
        , "                float e = expf(p_row[j] - max_s);"
        , "                p_row[j] = e;"
        , "                sum_exp += e;"
        , "            }"
        , "            float inv_sum = 1.0f / sum_exp;"
        , "            float* out_ht = out + t * FML_D + h * FML_HD;"
        , "            for (int j = 0; j <= t; j++) {"
        , "                float p = p_row[j] * inv_sum;"
        , "                p_row[j] = p;"
        , "                const float* v_hj = qkv + j * (3 * FML_D) + 2 * FML_D + h * FML_HD;"
        , "                fml_axpy_f32(p, v_hj, out_ht, FML_HD);"
        , "            }"
        , "        }"
        , "    }"
        , "}"
        , ""
        , "static void causal_attn_bwd(const float* __restrict qkv, const float* __restrict att, const float* __restrict dout, float* __restrict dqkv) {"
        , "    const float scale = 1.0f / sqrtf((float)FML_HD);"
        , "    memset(dqkv, 0, (size_t)(FML_T * 3 * FML_D) * sizeof(float));"
        , "    float d_att_buf[FML_T];"
        , "    for (int h = 0; h < FML_H; h++) {"
        , "        const float* att_h = att + h * (FML_T * FML_T);"
        , "        for (int t = 0; t < FML_T; t++) {"
        , "            const float* dout_ht = dout + t * FML_D + h * FML_HD;"
        , "            const float* q_ht = qkv + t * (3 * FML_D) + h * FML_HD;"
        , "            float* dq_ht = dqkv + t * (3 * FML_D) + h * FML_HD;"
        , "            const float* p_row = att_h + t * FML_T;"
        , "            float dot_dp = 0.0f;"
        , "            for (int j = 0; j <= t; j++) {"
        , "                const float* v_hj = qkv + j * (3 * FML_D) + 2 * FML_D + h * FML_HD;"
        , "                float* dv_hj = dqkv + j * (3 * FML_D) + 2 * FML_D + h * FML_HD;"
        , "                float da = fml_dot_f32(dout_ht, v_hj, FML_HD);"
        , "                d_att_buf[j] = da;"
        , "                dot_dp += p_row[j] * da;"
        , "                fml_axpy_f32(p_row[j], dout_ht, dv_hj, FML_HD);"
        , "            }"
        , "            for (int j = 0; j <= t; j++) {"
        , "                float ds = p_row[j] * (d_att_buf[j] - dot_dp) * scale;"
        , "                const float* k_hj = qkv + j * (3 * FML_D) + FML_D + h * FML_HD;"
        , "                float* dk_hj = dqkv + j * (3 * FML_D) + FML_D + h * FML_HD;"
        , "                fml_axpy_f32(ds, k_hj, dq_ht, FML_HD);"
        , "                fml_axpy_f32(ds, q_ht, dk_hj, FML_HD);"
        , "            }"
        , "        }"
        , "    }"
        , "}"
        , ""
        , "static float ce_fwd_bwd(const float* __restrict logits, const int32_t* __restrict targets, float* __restrict d_logits) {"
        , "    const float inv_t = 1.0f / (float)FML_T;"
        , "    float total_loss = 0.0f;"
        , "    for (int t = 0; t < FML_T; t++) {"
        , "        const float* row = logits + t * FML_V;"
        , "        float* drow = d_logits + t * FML_V;"
        , "        int tgt = (int)targets[t];"
        , "        float max_l = row[0];"
        , "        for (int v = 1; v < FML_V; v++) {"
        , "            if (row[v] > max_l) max_l = row[v];"
        , "        }"
        , "        float sum_e = 0.0f;"
        , "        for (int v = 0; v < FML_V; v++) {"
        , "            float e = expf(row[v] - max_l);"
        , "            drow[v] = e;"
        , "            sum_e += e;"
        , "        }"
        , "        float inv_s = 1.0f / sum_e;"
        , "        float p_tgt = drow[tgt] * inv_s;"
        , "        total_loss += -logf(p_tgt > 1e-30f ? p_tgt : 1e-30f);"
        , "        for (int v = 0; v < FML_V; v++) {"
        , "            float p = drow[v] * inv_s;"
        , "            drow[v] = (p - ((v == tgt) ? 1.0f : 0.0f)) * inv_t;"
        , "        }"
        , "    }"
        , "    return total_loss * inv_t;"
        , "}"
        , ""
        , "typedef struct {"
        , "    float x_stream[(FML_L + 1) * FML_T * FML_D];"
        , "    float inv_rms1[FML_L * FML_T];"
        , "    float ln1_out[FML_L * FML_T * FML_D];"
        , "    float qkv[FML_L * FML_T * 3 * FML_D];"
        , "    float att[FML_L * FML_H * FML_T * FML_T];"
        , "    float attn_out[FML_L * FML_T * FML_D];"
        , "    float res1[FML_L * FML_T * FML_D];"
        , "    float inv_rms2[FML_L * FML_T];"
        , "    float ln2_out[FML_L * FML_T * FML_D];"
        , "    float ff_pre[FML_L * FML_T * FML_FF];"
        , "    float ff_act[FML_L * FML_T * FML_FF];"
        , "    float inv_rmsf[FML_T];"
        , "    float lnf_out[FML_T * FML_D];"
        , "    float logits[FML_T * FML_V];"
        , "    float dx[FML_T * FML_D];"
        , "    float d_ln[FML_T * FML_D];"
        , "    float d_qkv[FML_T * 3 * FML_D];"
        , "    float d_attn_out[FML_T * FML_D];"
        , "    float d_ff_act[FML_T * FML_FF];"
        , "    float d_ff_pre[FML_T * FML_FF];"
        , "    float d_logits[FML_T * FML_V];"
        , "} GPTWorkspace;"
        , ""
        , "static float gpt_seq_fwd_bwd(const float* __restrict params, const int32_t* __restrict tokens, const int32_t* __restrict targets, float* __restrict grads, GPTWorkspace* __restrict ws) {"
        , "    const float* wte = params + FML_WTE_OFF;"
        , "    const float* wpe = params + FML_WPE_OFF;"
        , "    const float* lnf_g = params + FML_LNF_OFF;"
        , "    const float* lm_head = params + FML_LM_HEAD_OFF;"
        , ""
        , "    /* Embedding */"
        , "    for (int t = 0; t < FML_T; t++) {"
        , "        const float* tok_vec = wte + (int)tokens[t] * FML_D;"
        , "        const float* pos_vec = wpe + t * FML_D;"
        , "        float* dst = ws->x_stream + t * FML_D;"
        , "        for (int d = 0; d < FML_D; d++) dst[d] = tok_vec[d] + pos_vec[d];"
        , "    }"
        , ""
        , "    /* Transformer Layers Forward */"
        , "    for (int l = 0; l < FML_L; l++) {"
        , "        const float* lp = params + FML_LAYERS_OFF + l * FML_LSTRIDE;"
        , "        const float* ln1_g = lp;"
        , "        const float* wqkv  = ln1_g + FML_D;"
        , "        const float* wo    = wqkv + 3 * FML_D * FML_D;"
        , "        const float* ln2_g = wo + FML_D * FML_D;"
        , "        const float* w1    = ln2_g + FML_D;"
        , "        const float* w2    = w1 + FML_FF * FML_D;"
        , ""
        , "        const float* xin = ws->x_stream + l * FML_T * FML_D;"
        , "        float* ir1       = ws->inv_rms1 + l * FML_T;"
        , "        float* ln1o      = ws->ln1_out + l * FML_T * FML_D;"
        , "        float* qkv       = ws->qkv + l * FML_T * 3 * FML_D;"
        , "        float* att       = ws->att + l * FML_H * FML_T * FML_T;"
        , "        float* ao        = ws->attn_out + l * FML_T * FML_D;"
        , "        float* res1      = ws->res1 + l * FML_T * FML_D;"
        , "        float* ir2       = ws->inv_rms2 + l * FML_T;"
        , "        float* ln2o      = ws->ln2_out + l * FML_T * FML_D;"
        , "        float* ffp       = ws->ff_pre + l * FML_T * FML_FF;"
        , "        float* ffa       = ws->ff_act + l * FML_T * FML_FF;"
        , "        float* xout      = ws->x_stream + (l + 1) * FML_T * FML_D;"
        , ""
        , "        rmsnorm_fwd(xin, ln1_g, ln1o, ir1, FML_T, FML_D);"
        , "        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, FML_T, 3 * FML_D, FML_D, 1.0f, ln1o, FML_D, wqkv, FML_D, 0.0f, qkv, 3 * FML_D);"
        , "        causal_attn_fwd(qkv, att, ao);"
        , "        memcpy(res1, xin, (size_t)(FML_T * FML_D) * sizeof(float));"
        , "        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, FML_T, FML_D, FML_D, 1.0f, ao, FML_D, wo, FML_D, 1.0f, res1, FML_D);"
        , ""
        , "        rmsnorm_fwd(res1, ln2_g, ln2o, ir2, FML_T, FML_D);"
        , "        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, FML_T, FML_FF, FML_D, 1.0f, ln2o, FML_D, w1, FML_D, 0.0f, ffp, FML_FF);"
        , "        silu_fwd(ffp, ffa, FML_T * FML_FF);"
        , "        memcpy(xout, res1, (size_t)(FML_T * FML_D) * sizeof(float));"
        , "        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, FML_T, FML_D, FML_FF, 1.0f, ffa, FML_FF, w2, FML_FF, 1.0f, xout, FML_D);"
        , "    }"
        , ""
        , "    /* Final RMSNorm + LM Head + Fused Cross-Entropy */"
        , "    const float* x_final = ws->x_stream + FML_L * FML_T * FML_D;"
        , "    rmsnorm_fwd(x_final, lnf_g, ws->lnf_out, ws->inv_rmsf, FML_T, FML_D);"
        , "    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, FML_T, FML_V, FML_D, 1.0f, ws->lnf_out, FML_D, lm_head, FML_D, 0.0f, ws->logits, FML_V);"
        , "    float loss = ce_fwd_bwd(ws->logits, targets, ws->d_logits);"
        , ""
        , "    /* Backward: LM Head & Final RMSNorm */"
        , "    float* d_lnf_g = grads + FML_LNF_OFF;"
        , "    float* d_lm_head = grads + FML_LM_HEAD_OFF;"
        , "    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, FML_V, FML_D, FML_T, 1.0f, ws->d_logits, FML_V, ws->lnf_out, FML_D, 1.0f, d_lm_head, FML_D);"
        , "    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, FML_T, FML_D, FML_V, 1.0f, ws->d_logits, FML_V, lm_head, FML_D, 0.0f, ws->d_ln, FML_D);"
        , "    memset(ws->dx, 0, (size_t)(FML_T * FML_D) * sizeof(float));"
        , "    rmsnorm_bwd(x_final, lnf_g, ws->inv_rmsf, ws->d_ln, ws->dx, d_lnf_g, FML_T, FML_D);"
        , ""
        , "    /* Transformer Layers Backward */"
        , "    for (int l = FML_L - 1; l >= 0; l--) {"
        , "        const float* lp = params + FML_LAYERS_OFF + l * FML_LSTRIDE;"
        , "        const float* ln1_g = lp;"
        , "        const float* wqkv  = ln1_g + FML_D;"
        , "        const float* wo    = wqkv + 3 * FML_D * FML_D;"
        , "        const float* ln2_g = wo + FML_D * FML_D;"
        , "        const float* w1    = ln2_g + FML_D;"
        , "        const float* w2    = w1 + FML_FF * FML_D;"
        , ""
        , "        float* glp    = grads + FML_LAYERS_OFF + l * FML_LSTRIDE;"
        , "        float* gln1_g = glp;"
        , "        float* gwqkv  = gln1_g + FML_D;"
        , "        float* gwo    = gwqkv + 3 * FML_D * FML_D;"
        , "        float* gln2_g = gwo + FML_D * FML_D;"
        , "        float* gw1    = gln2_g + FML_D;"
        , "        float* gw2    = gw1 + FML_FF * FML_D;"
        , ""
        , "        const float* xin  = ws->x_stream + l * FML_T * FML_D;"
        , "        const float* ir1  = ws->inv_rms1 + l * FML_T;"
        , "        const float* ln1o = ws->ln1_out + l * FML_T * FML_D;"
        , "        const float* qkv  = ws->qkv + l * FML_T * 3 * FML_D;"
        , "        const float* att  = ws->att + l * FML_H * FML_T * FML_T;"
        , "        const float* ao   = ws->attn_out + l * FML_T * FML_D;"
        , "        const float* res1 = ws->res1 + l * FML_T * FML_D;"
        , "        const float* ir2  = ws->inv_rms2 + l * FML_T;"
        , "        const float* ln2o = ws->ln2_out + l * FML_T * FML_D;"
        , "        const float* ffp  = ws->ff_pre + l * FML_T * FML_FF;"
        , "        const float* ffa  = ws->ff_act + l * FML_T * FML_FF;"
        , ""
        , "        /* MLP backward */"
        , "        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, FML_D, FML_FF, FML_T, 1.0f, ws->dx, FML_D, ffa, FML_FF, 1.0f, gw2, FML_FF);"
        , "        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, FML_T, FML_FF, FML_D, 1.0f, ws->dx, FML_D, w2, FML_FF, 0.0f, ws->d_ff_act, FML_FF);"
        , "        silu_bwd(ffp, ws->d_ff_act, ws->d_ff_pre, FML_T * FML_FF);"
        , "        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, FML_FF, FML_D, FML_T, 1.0f, ws->d_ff_pre, FML_FF, ln2o, FML_D, 1.0f, gw1, FML_D);"
        , "        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, FML_T, FML_D, FML_FF, 1.0f, ws->d_ff_pre, FML_FF, w1, FML_D, 0.0f, ws->d_ln, FML_D);"
        , "        rmsnorm_bwd(res1, ln2_g, ir2, ws->d_ln, ws->dx, gln2_g, FML_T, FML_D);"
        , ""
        , "        /* Attention backward */"
        , "        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, FML_D, FML_D, FML_T, 1.0f, ws->dx, FML_D, ao, FML_D, 1.0f, gwo, FML_D);"
        , "        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, FML_T, FML_D, FML_D, 1.0f, ws->dx, FML_D, wo, FML_D, 0.0f, ws->d_attn_out, FML_D);"
        , "        causal_attn_bwd(qkv, att, ws->d_attn_out, ws->d_qkv);"
        , "        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 3 * FML_D, FML_D, FML_T, 1.0f, ws->d_qkv, 3 * FML_D, ln1o, FML_D, 1.0f, gwqkv, FML_D);"
        , "        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, FML_T, FML_D, 3 * FML_D, 1.0f, ws->d_qkv, 3 * FML_D, wqkv, FML_D, 0.0f, ws->d_ln, FML_D);"
        , "        rmsnorm_bwd(xin, ln1_g, ir1, ws->d_ln, ws->dx, gln1_g, FML_T, FML_D);"
        , "    }"
        , ""
        , "    /* Embedding backward */"
        , "    float* g_wte = grads + FML_WTE_OFF;"
        , "    float* g_wpe = grads + FML_WPE_OFF;"
        , "    for (int t = 0; t < FML_T; t++) {"
        , "        const float* dxr = ws->dx + t * FML_D;"
        , "        fml_axpy_f32(1.0f, dxr, g_wte + (int)tokens[t] * FML_D, FML_D);"
        , "        fml_axpy_f32(1.0f, dxr, g_wpe + t * FML_D, FML_D);"
        , "    }"
        , "    return loss;"
        , "}"
        , ""
        , "void fml_gpt_chunk_accum_f32(const float* __restrict params, const int32_t* __restrict tokens, const int32_t* __restrict targets, float* __restrict loss_sum_out, float* __restrict grad_accum_out, int chunk_size) {"
        , "    GPTWorkspace* ws = (GPTWorkspace*)malloc(sizeof(GPTWorkspace));"
        , "    memset(grad_accum_out, 0, (size_t)FML_NP * sizeof(float));"
        , "    float loss_sum = 0.0f;"
        , "    for (int s = 0; s < chunk_size; s++) {"
        , "        loss_sum += gpt_seq_fwd_bwd(params, tokens + s * FML_T, targets + s * FML_T, grad_accum_out, ws);"
        , "    }"
        , "    *loss_sum_out = loss_sum;"
        , "    free(ws);"
        , "}"
        , ""
        , "void fml_gpt_chunk_vmap_f32(const float* __restrict params, const int32_t* __restrict tokens, const int32_t* __restrict targets, float* __restrict losses_out, float* __restrict grads_out, int chunk_size) {"
        , "    GPTWorkspace* ws = (GPTWorkspace*)malloc(sizeof(GPTWorkspace));"
        , "    for (int s = 0; s < chunk_size; s++) {"
        , "        float* g_sample = grads_out + s * FML_NP;"
        , "        memset(g_sample, 0, (size_t)FML_NP * sizeof(float));"
        , "        losses_out[s] = gpt_seq_fwd_bwd(params, tokens + s * FML_T, targets + s * FML_T, g_sample, ws);"
        , "    }"
        , "    free(ws);"
        , "}"
        , ""
        , "void fml_gpt_forward_logits_f32(const float* __restrict params, const int32_t* __restrict tokens, float* __restrict logits_out) {"
        , "    GPTWorkspace* ws = (GPTWorkspace*)malloc(sizeof(GPTWorkspace));"
        , "    const float* wte = params + FML_WTE_OFF;"
        , "    const float* wpe = params + FML_WPE_OFF;"
        , "    const float* lnf_g = params + FML_LNF_OFF;"
        , "    const float* lm_head = params + FML_LM_HEAD_OFF;"
        , "    for (int t = 0; t < FML_T; t++) {"
        , "        const float* tok_vec = wte + (int)tokens[t] * FML_D;"
        , "        const float* pos_vec = wpe + t * FML_D;"
        , "        float* dst = ws->x_stream + t * FML_D;"
        , "        for (int d = 0; d < FML_D; d++) dst[d] = tok_vec[d] + pos_vec[d];"
        , "    }"
        , "    for (int l = 0; l < FML_L; l++) {"
        , "        const float* lp = params + FML_LAYERS_OFF + l * FML_LSTRIDE;"
        , "        const float* ln1_g = lp;"
        , "        const float* wqkv  = ln1_g + FML_D;"
        , "        const float* wo    = wqkv + 3 * FML_D * FML_D;"
        , "        const float* ln2_g = wo + FML_D * FML_D;"
        , "        const float* w1    = ln2_g + FML_D;"
        , "        const float* w2    = w1 + FML_FF * FML_D;"
        , "        const float* xin = ws->x_stream + l * FML_T * FML_D;"
        , "        float* ln1o = ws->ln1_out + l * FML_T * FML_D;"
        , "        float* qkv  = ws->qkv + l * FML_T * 3 * FML_D;"
        , "        float* att  = ws->att + l * FML_H * FML_T * FML_T;"
        , "        float* ao   = ws->attn_out + l * FML_T * FML_D;"
        , "        float* res1 = ws->res1 + l * FML_T * FML_D;"
        , "        float* ln2o = ws->ln2_out + l * FML_T * FML_D;"
        , "        float* ffp  = ws->ff_pre + l * FML_T * FML_FF;"
        , "        float* ffa  = ws->ff_act + l * FML_T * FML_FF;"
        , "        float* xout = ws->x_stream + (l + 1) * FML_T * FML_D;"
        , "        rmsnorm_fwd(xin, ln1_g, ln1o, ws->inv_rms1 + l * FML_T, FML_T, FML_D);"
        , "        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, FML_T, 3 * FML_D, FML_D, 1.0f, ln1o, FML_D, wqkv, FML_D, 0.0f, qkv, 3 * FML_D);"
        , "        causal_attn_fwd(qkv, att, ao);"
        , "        memcpy(res1, xin, (size_t)(FML_T * FML_D) * sizeof(float));"
        , "        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, FML_T, FML_D, FML_D, 1.0f, ao, FML_D, wo, FML_D, 1.0f, res1, FML_D);"
        , "        rmsnorm_fwd(res1, ln2_g, ln2o, ws->inv_rms2 + l * FML_T, FML_T, FML_D);"
        , "        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, FML_T, FML_FF, FML_D, 1.0f, ln2o, FML_D, w1, FML_D, 0.0f, ffp, FML_FF);"
        , "        silu_fwd(ffp, ffa, FML_T * FML_FF);"
        , "        memcpy(xout, res1, (size_t)(FML_T * FML_D) * sizeof(float));"
        , "        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, FML_T, FML_D, FML_FF, 1.0f, ffa, FML_FF, w2, FML_FF, 1.0f, xout, FML_D);"
        , "    }"
        , "    rmsnorm_fwd(ws->x_stream + FML_L * FML_T * FML_D, lnf_g, ws->lnf_out, ws->inv_rmsf, FML_T, FML_D);"
        , "    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, FML_T, FML_V, FML_D, 1.0f, ws->lnf_out, FML_D, lm_head, FML_D, 0.0f, logits_out, FML_V);"
        , "    free(ws);"
        , "}"
        , ""
        , "void fml_gpt_step_kv_f32(const float* __restrict params, int32_t token_id, int pos, float* __restrict kv_cache, float* __restrict logits_out) {"
        , "    const float* wte = params + FML_WTE_OFF;"
        , "    const float* wpe = params + FML_WPE_OFF;"
        , "    const float* lnf_g = params + FML_LNF_OFF;"
        , "    const float* lm_head = params + FML_LM_HEAD_OFF;"
        , "    float x[FML_D];"
        , "    float ln_buf[FML_D];"
        , "    float q[FML_D];"
        , "    float ao[FML_D];"
        , "    float ff[FML_FF];"
        , "    float scores[FML_T];"
        , "    const float scale = 1.0f / sqrtf((float)FML_HD);"
        , ""
        , "    const float* tok_vec = wte + (int)token_id * FML_D;"
        , "    const float* pos_vec = wpe + pos * FML_D;"
        , "    for (int d = 0; d < FML_D; d++) x[d] = tok_vec[d] + pos_vec[d];"
        , ""
        , "    for (int l = 0; l < FML_L; l++) {"
        , "        const float* lp = params + FML_LAYERS_OFF + l * FML_LSTRIDE;"
        , "        const float* ln1_g = lp;"
        , "        const float* wqkv  = ln1_g + FML_D;"
        , "        const float* wo    = wqkv + 3 * FML_D * FML_D;"
        , "        const float* ln2_g = wo + FML_D * FML_D;"
        , "        const float* w1    = ln2_g + FML_D;"
        , "        const float* w2    = w1 + FML_FF * FML_D;"
        , ""
        , "        float dummy_ir;"
        , "        rmsnorm_fwd(x, ln1_g, ln_buf, &dummy_ir, 1, FML_D);"
        , "        float* k_cache_l = kv_cache + l * (2 * FML_T * FML_D);"
        , "        float* v_cache_l = k_cache_l + FML_T * FML_D;"
        , "        float* k_pos = k_cache_l + pos * FML_D;"
        , "        float* v_pos = v_cache_l + pos * FML_D;"
        , ""
        , "        for (int d = 0; d < FML_D; d++) {"
        , "            q[d]     = fml_dot_f32(wqkv + d * FML_D, ln_buf, FML_D);"
        , "            k_pos[d] = fml_dot_f32(wqkv + (FML_D + d) * FML_D, ln_buf, FML_D);"
        , "            v_pos[d] = fml_dot_f32(wqkv + (2 * FML_D + d) * FML_D, ln_buf, FML_D);"
        , "        }"
        , ""
        , "        memset(ao, 0, (size_t)FML_D * sizeof(float));"
        , "        for (int h = 0; h < FML_H; h++) {"
        , "            const float* q_h = q + h * FML_HD;"
        , "            float max_s = -1e30f;"
        , "            for (int j = 0; j <= pos; j++) {"
        , "                const float* k_hj = k_cache_l + j * FML_D + h * FML_HD;"
        , "                float s = fml_dot_f32(q_h, k_hj, FML_HD) * scale;"
        , "                scores[j] = s;"
        , "                if (s > max_s) max_s = s;"
        , "            }"
        , "            float sum_e = 0.0f;"
        , "            for (int j = 0; j <= pos; j++) {"
        , "                float e = expf(scores[j] - max_s);"
        , "                scores[j] = e;"
        , "                sum_e += e;"
        , "            }"
        , "            float inv_s = 1.0f / sum_e;"
        , "            float* ao_h = ao + h * FML_HD;"
        , "            for (int j = 0; j <= pos; j++) {"
        , "                const float* v_hj = v_cache_l + j * FML_D + h * FML_HD;"
        , "                fml_axpy_f32(scores[j] * inv_s, v_hj, ao_h, FML_HD);"
        , "            }"
        , "        }"
        , ""
        , "        for (int d = 0; d < FML_D; d++) {"
        , "            x[d] += fml_dot_f32(wo + d * FML_D, ao, FML_D);"
        , "        }"
        , ""
        , "        rmsnorm_fwd(x, ln2_g, ln_buf, &dummy_ir, 1, FML_D);"
        , "        for (int f = 0; f < FML_FF; f++) {"
        , "            float z = fml_dot_f32(w1 + f * FML_D, ln_buf, FML_D);"
        , "            ff[f] = z / (1.0f + expf(-z));"
        , "        }"
        , "        for (int d = 0; d < FML_D; d++) {"
        , "            x[d] += fml_dot_f32(w2 + d * FML_FF, ff, FML_FF);"
        , "        }"
        , "    }"
        , ""
        , "    float dummy_irf;"
        , "    rmsnorm_fwd(x, lnf_g, ln_buf, &dummy_irf, 1, FML_D);"
        , "    for (int v = 0; v < FML_V; v++) {"
        , "        logits_out[v] = fml_dot_f32(lm_head + v * FML_D, ln_buf, FML_D);"
        , "    }"
        , "}"
        , ""
        , "void fml_vec_add_f32(float* __restrict dst, const float* __restrict src, int n) {"
        , "    fml_axpy_f32(1.0f, src, dst, n);"
        , "}"
        , ""
        , "void fml_vec_scale_f32(float* __restrict dst, int n, float scale) {"
        , "    int i = 0;"
        , "#ifdef __aarch64__"
        , "    float32x4_t vs = vdupq_n_f32(scale);"
        , "    for (; i + 4 <= n; i += 4) {"
        , "        vst1q_f32(dst + i, vmulq_f32(vld1q_f32(dst + i), vs));"
        , "    }"
        , "#endif"
        , "    for (; i < n; i++) dst[i] *= scale;"
        , "}"
        ]

compileGPT :: GPTConfig -> IO CompiledGPT
compileGPT cfg =
  case validateGPTConfig cfg of
    Left err -> ioError (userError ("compileGPT: " ++ err))
    Right () -> do
      tmpDir <- getTemporaryDirectory
      nonce <- getMonotonicTimeNSec
      let cPath   = tmpDir </> ("fml_gpt_" ++ show nonce ++ ".c")
          libPath = tmpDir </> ("fml_gpt_" ++ show nonce ++ ".dylib")
      writeFile cPath (emitGPTKernelC cfg)
      (code, _out, errMsg) <- readProcessWithExitCode
        "clang"
        [ "-O3", "-fno-math-errno", "-DACCELERATE_NEW_LAPACK"
        , "-framework", "Accelerate", "-shared", "-fPIC"
        , "-o", libPath, cPath
        ]
        ""
      case code of
        ExitFailure rc -> do
          safeRemove cPath
          ioError (userError ("compileGPT: clang failed (" ++ show rc ++ "): " ++ errMsg))
        ExitSuccess -> do
          dl <- dlopen libPath [RTLD_NOW]
          fp1 <- dlsym dl "fml_gpt_chunk_accum_f32"
          fp2 <- dlsym dl "fml_gpt_chunk_vmap_f32"
          fp3 <- dlsym dl "fml_gpt_forward_logits_f32"
          fp4 <- dlsym dl "fml_gpt_step_kv_f32"
          fp5 <- dlsym dl "fml_vec_add_f32"
          fp6 <- dlsym dl "fml_vec_scale_f32"
          pure CompiledGPT
            { cgConfig        = cfg
            , cgDL            = dl
            , cgChunkAccum    = mkChunkAccumFn fp1
            , cgChunkVmap     = mkChunkVmapFn fp2
            , cgForwardLogits = mkForwardLogitsFn fp3
            , cgStepKV        = mkStepKVFn fp4
            , cgVecAdd        = mkVecAddFn fp5
            , cgVecScale      = mkVecScaleFn fp6
            , cgCPath         = cPath
            , cgLibPath       = libPath
            }

freeCompiledGPT :: CompiledGPT -> IO ()
freeCompiledGPT cg = do
  dlclose (cgDL cg) `catch` ignoreErr
  safeRemove (cgCPath cg)
  safeRemove (cgLibPath cg)
  where
    ignoreErr :: SomeException -> IO ()
    ignoreErr _ = pure ()

safeRemove :: FilePath -> IO ()
safeRemove path = removeFile path `catch` ignoreErr
  where
    ignoreErr :: SomeException -> IO ()
    ignoreErr _ = pure ()

withCompiledGPT :: GPTConfig -> (CompiledGPT -> IO a) -> IO a
withCompiledGPT cfg = bracket (compileGPT cfg) freeCompiledGPT

validateGPTBatchArgs :: String -> CompiledGPT -> VecF32 -> VecI32 -> VecI32 -> Int -> (Int, Int)
validateGPTBatchArgs fnName cg params tokens targets batchSize
  | batchSize <= 0 = error (fnName ++ ": batchSize must be positive")
  | vecF32Length params < numParams = error (fnName ++ ": params buffer too small")
  | vecI32Length tokens < batchSize * t = error (fnName ++ ": tokens buffer too small")
  | vecI32Length targets < batchSize * t = error (fnName ++ ": targets buffer too small")
  | otherwise = (numParams, t)
  where
    cfg = cgConfig cg
    numParams = gptParamCount cfg
    t = gptSeqLen cfg

-- | Single-threaded mean loss and gradient over a batch of sequences.
gptBatchValueAndGrad :: CompiledGPT -> VecF32 -> VecI32 -> VecI32 -> Int -> (Float, VecF32)
gptBatchValueAndGrad cg params tokens targets batchSize =
  let (numParams, _) = validateGPTBatchArgs "gptBatchValueAndGrad" cg params tokens targets batchSize
  in unsafePerformIO $ do
       gradFp <- mallocForeignPtrArray numParams
       let invB = 1.0 / fromIntegral batchSize
       lossSum <- alloca $ \lossPtr -> do
         withVecF32Ptr params  $ \pp ->
           withVecI32Ptr tokens  $ \ptok ->
           withVecI32Ptr targets $ \ptgt ->
           withForeignPtr gradFp $ \pg -> do
             cgChunkAccum cg (castPtr pp) ptok ptgt (castPtr lossPtr) (castPtr pg) (fromIntegral batchSize)
             cgVecScale cg (castPtr pg) (fromIntegral numParams) (CFloat invB)
         CFloat l <- peek lossPtr
         pure l
       pure (lossSum * invB, VecF32 gradFp 0 numParams)

-- | Multi-core parallel mean loss and gradient across GHC capabilities.
-- Each capability accumulates into a thread-local gradient buffer (zero locks/atomics),
-- followed by a fast NEON reduction across workers.
gptBatchValueAndGradPar :: CompiledGPT -> VecF32 -> VecI32 -> VecI32 -> Int -> (Float, VecF32)
gptBatchValueAndGradPar cg params tokens targets batchSize =
  let (numParams, t) = validateGPTBatchArgs "gptBatchValueAndGradPar" cg params tokens targets batchSize
  in unsafePerformIO $ do
       caps <- getNumCapabilities
       if caps <= 1 || batchSize <= 1
         then pure (gptBatchValueAndGrad cg params tokens targets batchSize)
         else do
           let activeWorkers = min caps batchSize
               chunkSize = (batchSize + activeWorkers - 1) `div` activeWorkers
               ranges =
                 [ (start, min chunkSize (batchSize - start))
                 | c <- [0 .. activeWorkers - 1]
                 , let start = c * chunkSize
                 , start < batchSize
                 ]
           workers <- forM ranges $ \(start, count) -> do
             done <- newEmptyMVar
             wGradFp <- mallocForeignPtrArray numParams
             _ <- forkIO $ do
               lChunk <- alloca $ \lossPtr -> do
                 withVecF32Ptr params  $ \pp ->
                   withVecI32Ptr tokens  $ \ptok ->
                   withVecI32Ptr targets $ \ptgt ->
                   withForeignPtr wGradFp $ \pg ->
                     cgChunkAccum cg
                       (castPtr pp)
                       (ptok `plusPtr` (start * t * sizeI32))
                       (ptgt `plusPtr` (start * t * sizeI32))
                       (castPtr lossPtr)
                       (castPtr pg)
                       (fromIntegral count)
                 CFloat l <- peek lossPtr
                 pure l
               putMVar done (lChunk, wGradFp)
             pure done
           results <- mapM takeMVar workers
           let totalLoss = sum (map fst results)
               invB = 1.0 / fromIntegral batchSize
           case results of
             [] -> error "gptBatchValueAndGradPar: empty worker list"
             ((_, firstFp) : restWorkers) -> do
               withForeignPtr firstFp $ \pDst -> do
                 forM_ restWorkers $ \(_, srcFp) ->
                   withForeignPtr srcFp $ \pSrc ->
                     cgVecAdd cg (castPtr pDst) (castPtr pSrc) (fromIntegral numParams)
                 cgVecScale cg (castPtr pDst) (fromIntegral numParams) (CFloat invB)
               pure (totalLoss * invB, VecF32 firstFp 0 numParams)
  where
    sizeI32 = sizeOf (0 :: Int32)

-- | Multi-core lock-free per-sample vmap(valueAndGrad) for DP-SGD.
-- Returns (losses [batchSize], grads [batchSize * numParams]).
gptVmapValueAndGradPar :: CompiledGPT -> VecF32 -> VecI32 -> VecI32 -> Int -> (VecF32, VecF32)
gptVmapValueAndGradPar cg params tokens targets batchSize =
  let (numParams, t) = validateGPTBatchArgs "gptVmapValueAndGradPar" cg params tokens targets batchSize
  in unsafePerformIO $ do
       caps <- getNumCapabilities
       let activeWorkers = min caps batchSize
       lossesFp <- mallocForeignPtrArray batchSize
       gradsFp  <- mallocForeignPtrArray (batchSize * numParams)
       if activeWorkers <= 1
         then withVecF32Ptr params $ \pp ->
                withVecI32Ptr tokens $ \ptok ->
                withVecI32Ptr targets $ \ptgt ->
                withForeignPtr lossesFp $ \pl ->
                withForeignPtr gradsFp  $ \pg ->
                  cgChunkVmap cg (castPtr pp) ptok ptgt (castPtr pl) (castPtr pg) (fromIntegral batchSize)
         else do
           let chunkSize = (batchSize + activeWorkers - 1) `div` activeWorkers
               ranges =
                 [ (start, min chunkSize (batchSize - start))
                 | c <- [0 .. activeWorkers - 1]
                 , let start = c * chunkSize
                 , start < batchSize
                 ]
           dones <- forM ranges $ \(start, count) -> do
             done <- newEmptyMVar
             _ <- forkIO $ do
               withVecF32Ptr params  $ \pp ->
                 withVecI32Ptr tokens  $ \ptok ->
                 withVecI32Ptr targets $ \ptgt ->
                 withForeignPtr lossesFp $ \pl ->
                 withForeignPtr gradsFp  $ \pg ->
                   cgChunkVmap cg
                     (castPtr pp)
                     (ptok `plusPtr` (start * t * sizeI32))
                     (ptgt `plusPtr` (start * t * sizeI32))
                     (castPtr (pl `plusPtr` (start * sizeF32)))
                     (castPtr (pg `plusPtr` (start * numParams * sizeF32)))
                     (fromIntegral count)
               putMVar done ()
             pure done
           forM_ dones takeMVar
       pure (VecF32 lossesFp 0 batchSize, VecF32 gradsFp 0 (batchSize * numParams))
  where
    sizeI32 = sizeOf (0 :: Int32)
    sizeF32 = sizeOf (0.0 :: Float)

-- | Full-sequence forward pass returning flattened logits [T * V].
gptForwardLogits :: CompiledGPT -> VecF32 -> VecI32 -> VecF32
gptForwardLogits cg params tokens
  | vecF32Length params < numParams = error "gptForwardLogits: params buffer too small"
  | vecI32Length tokens < t         = error "gptForwardLogits: tokens buffer too small"
  | otherwise = unsafePerformIO $ do
      outFp <- mallocForeignPtrArray (t * v)
      withVecF32Ptr params $ \pp ->
        withVecI32Ptr tokens $ \ptok ->
        withForeignPtr outFp $ \pout ->
          cgForwardLogits cg (castPtr pp) ptok (castPtr pout)
      pure (VecF32 outFp 0 (t * v))
  where
    cfg = cgConfig cg
    numParams = gptParamCount cfg
    t = gptSeqLen cfg
    v = gptVocab cfg

-- | Incremental KV-cached forward pass over a list of token IDs, returning logits at every position.
gptStepKVAll :: CompiledGPT -> VecF32 -> [Int] -> [[Float]]
gptStepKVAll cg params promptToks
  | vecF32Length params < numParams = error "gptStepKVAll: params buffer too small"
  | length promptToks > t           = error "gptStepKVAll: prompt exceeds gptSeqLen"
  | otherwise = unsafePerformIO $ do
      kvFp <- mallocForeignPtrArray @Float (l * 2 * t * d)
      logitsFp <- mallocForeignPtrArray @Float v
      withVecF32Ptr params $ \pp ->
        withForeignPtr kvFp $ \pkv ->
        withForeignPtr logitsFp $ \plog ->
          forM (zip [0 :: Int ..] promptToks) $ \(pos, tok) -> do
            cgStepKV cg (castPtr pp) (fromIntegral tok) (fromIntegral pos) (castPtr pkv) (castPtr plog)
            peekArray v plog
  where
    cfg = cgConfig cg
    numParams = gptParamCount cfg
    t = gptSeqLen cfg
    d = gptDModel cfg
    l = gptNLayers cfg
    v = gptVocab cfg

-- | Pure KV-cached autoregressive text generation.
-- Supports arbitrary `maxNewTokens` by sliding the context window if `pos` reaches `gptSeqLen`.
-- When `temp <= 0`, uses greedy argmax; otherwise uses temperature-scaled softmax with pure LCG PRNG.
gptGenerate :: CompiledGPT -> VecF32 -> [Int] -> Int -> Float -> Int -> [Int]
gptGenerate cg params promptToks maxNewTokens temp seed
  | null promptToks = error "gptGenerate: empty prompt"
  | maxNewTokens <= 0 = []
  | vecF32Length params < numParams = error "gptGenerate: params buffer too small"
  | t < 2 = error "gptGenerate: gptSeqLen must be >= 2 for generation"
  | otherwise = unsafePerformIO $ do
      let initCtx = takeLast (t - 1) promptToks
      kvFp <- mallocForeignPtrArray @Float (l * 2 * t * d)
      logitsFp <- mallocForeignPtrArray @Float v
      withVecF32Ptr params $ \pp ->
        withForeignPtr kvFp $ \pkv ->
        withForeignPtr logitsFp $ \plog -> do
          let prefill ctx =
                forM_ (zip [0 :: Int ..] ctx) $ \(pos, tok) ->
                  cgStepKV cg (castPtr pp) (fromIntegral tok) (fromIntegral pos) (castPtr pkv) (castPtr plog)
          prefill initCtx
          let s0 = fromIntegral (max 1 (abs seed)) :: Word64
              loop 0 _ _ _ acc = pure (reverse acc)
              loop remSteps pos hist st acc = do
                logits <- peekArray v plog
                let (nextTok, st') = sampleToken logits temp st
                    hist' = takeLast (t - 1) (hist ++ [nextTok])
                if remSteps == 1
                  then pure (reverse (nextTok : acc))
                  else if pos < t
                    then do
                      cgStepKV cg (castPtr pp) (fromIntegral nextTok) (fromIntegral pos) (castPtr pkv) (castPtr plog)
                      loop (remSteps - 1) (pos + 1) hist' st' (nextTok : acc)
                    else do
                      let newCtx = takeLast (t - 1) hist'
                      prefill newCtx
                      loop (remSteps - 1) (length newCtx) newCtx st' (nextTok : acc)
          loop maxNewTokens (length initCtx) initCtx s0 []
  where
    cfg = cgConfig cg
    numParams = gptParamCount cfg
    t = gptSeqLen cfg
    d = gptDModel cfg
    l = gptNLayers cfg
    v = gptVocab cfg
    takeLast k xs = let n = length xs in if n <= k then xs else drop (n - k) xs

sampleToken :: [Float] -> Float -> Word64 -> (Int, Word64)
sampleToken logits temp st
  | temp <= 0.0 =
      let best = fst $ foldl' (\(bi, bv) (i, val) -> if val > bv then (i, val) else (bi, bv))
                              (0, head logits)
                              (zip [0 ..] logits)
      in (best, st)
  | otherwise =
      let scaled = map (/ temp) logits
          maxL = maximum scaled
          exps = map (\x -> realToFrac (exp (realToFrac (x - maxL) :: Double)) :: Double) scaled
          total = sum exps
          probs = map (/ total) exps
          st' = st * 6364136223846793005 + 1442695040888963407
          u = (fromIntegral (st' `shiftR` 11) :: Double) / 9007199254740992.0
          pick [] _ = length logits - 1
          pick [(i, _)] _ = i
          pick ((i, p) : rest) remU
            | remU <= p = i
            | otherwise = pick rest (remU - p)
      in (pick (zip [0 ..] probs) u, st')
