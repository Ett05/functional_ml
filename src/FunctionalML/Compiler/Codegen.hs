{-# LANGUAGE ForeignFunctionInterface #-}
{-# LANGUAGE StrictData #-}
module FunctionalML.Compiler.Codegen
  ( Activation (..)
  , LossKind (..)
  , LayerSpec (..)
  , ModelSpec (..)
  , CompiledKernel (..)
  , validateModelSpec
  , modelParamCount
  , modelInDim
  , modelOutDim
  , emitVmapKernelC
  , compileKernel
  , freeCompiledKernel
  , withCompiledKernel
  , runCompiledVmap
  , runCompiledVmapPar
  , evalModelSpecTape
  ) where

import Control.Concurrent (forkIO, newEmptyMVar, putMVar, takeMVar)
import Control.Exception (SomeException, bracket, catch)
import Control.Monad (forM, forM_)
import Foreign.C.Types (CDouble (..), CInt (..))
import Foreign.ForeignPtr (mallocForeignPtrArray, withForeignPtr)
import Foreign.Ptr (FunPtr, Ptr, castPtr, plusPtr)
import Foreign.Storable (sizeOf)
import GHC.Clock (getMonotonicTimeNSec)
import GHC.Conc (getNumCapabilities)
import System.Directory (getTemporaryDirectory, removeFile)
import System.Exit (ExitCode (..))
import System.FilePath ((</>))
import System.IO.Unsafe (unsafePerformIO)
import System.Posix.DynamicLinker (DL, RTLDFlags (RTLD_NOW), dlclose, dlopen, dlsym)
import System.Process (readProcessWithExitCode)

import FunctionalML.Autograd.Reverse (Expr, TapeM, sigmoidE, reluE, tanhE)
import FunctionalML.NN.Layers (denseForwardTape)
import FunctionalML.NN.Loss (mseLossTape)
import FunctionalML.Tensor.Storable (Vec (..), fromList, vecLength, withVecPtr)

-- | Supported per-layer elementwise activations.
data Activation
  = ActNone
  | ActReLU
  | ActSigmoid
  | ActTanh
  deriving (Eq, Show)

-- | Supported terminal loss functions.
data LossKind = LossMSE
  deriving (Eq, Show)

-- | Dense layer specification inside a sequential model graph.
data LayerSpec = DenseSpec
  { denseIn  :: !Int
  , denseOut :: !Int
  , denseAct :: !Activation
  } deriving (Eq, Show)

-- | Declarative specification of a sequential neural network + loss.
data ModelSpec = ModelSpec
  { modelLayers :: ![LayerSpec]
  , modelLoss   :: !LossKind
  } deriving (Eq, Show)

type VmapKernelFn =
     Ptr CDouble
  -> Ptr CDouble
  -> Ptr CDouble
  -> Ptr CDouble
  -> Ptr CDouble
  -> CInt
  -> IO ()

foreign import ccall "dynamic"
  mkVmapKernel :: FunPtr VmapKernelFn -> VmapKernelFn

-- | Handle to a dynamically compiled and loaded C/NEON vmap(valueAndGrad) kernel.
data CompiledKernel = CompiledKernel
  { ckSpec    :: !ModelSpec
  , ckDL      :: !DL
  , ckFun     :: !VmapKernelFn
  , ckCPath   :: !FilePath
  , ckLibPath :: !FilePath
  }

validateModelSpec :: ModelSpec -> Either String ()
validateModelSpec (ModelSpec [] _) =
  Left "ModelSpec must contain at least one layer"
validateModelSpec (ModelSpec ls _) = go ls
  where
    go [] = Right ()
    go (DenseSpec i o _ : rest)
      | i <= 0 || o <= 0 = Left "Layer dimensions must be positive"
      | otherwise = case rest of
          [] -> Right ()
          (DenseSpec iNext _ _ : _)
            | o /= iNext ->
                Left $ "Dimension mismatch between layers: " ++ show o ++ " /= " ++ show iNext
            | otherwise -> go rest

modelParamCount :: ModelSpec -> Int
modelParamCount (ModelSpec ls _) =
  sum [denseOut l * denseIn l + denseOut l | l <- ls]

modelInDim :: ModelSpec -> Int
modelInDim (ModelSpec [] _)    = error "modelInDim: empty ModelSpec"
modelInDim (ModelSpec (l:_) _) = denseIn l

modelOutDim :: ModelSpec -> Int
modelOutDim (ModelSpec [] _) = error "modelOutDim: empty ModelSpec"
modelOutDim (ModelSpec ls _) = denseOut (last ls)

-- | Pure Haskell reference evaluator using Reverse.hs TapeM for verifying compiled kernels.
evalModelSpecTape :: ModelSpec -> [Expr] -> [Expr] -> [Double] -> TapeM Expr
evalModelSpecTape spec paramExprs inputExprs targetVals =
  case validateModelSpec spec of
    Left err -> error ("evalModelSpecTape: " ++ err)
    Right () -> do
      preds <- go (modelLayers spec) paramExprs inputExprs
      case modelLoss spec of
        LossMSE -> mseLossTape preds targetVals
  where
    go [] _ xs = pure xs
    go (DenseSpec inD outD act : rest) pExprs xs = do
      let wCount = outD * inD
          (ws, r1) = splitAt wCount pExprs
          (bs, r2) = splitAt outD r1
      pre <- denseForwardTape ws bs xs inD outD
      activated <- applyActTape act pre
      go rest r2 activated

    applyActTape ActNone    xs = pure xs
    applyActTape ActReLU    xs = mapM reluE xs
    applyActTape ActSigmoid xs = mapM sigmoidE xs
    applyActTape ActTanh    xs = mapM tanhE xs

-- | Emit a self-contained C99 + ARM64 NEON vmap(valueAndGrad) kernel for any ModelSpec.
emitVmapKernelC :: String -> ModelSpec -> String
emitVmapKernelC fnName spec@(ModelSpec layers LossMSE) =
  case validateModelSpec spec of
    Left err -> error ("emitVmapKernelC: " ++ err)
    Right () ->
      let indexed = zip [0 :: Int ..] layers
          numLayers = length layers
          lastIdx = numLayers - 1
          inD0 = modelInDim spec
          outDL = modelOutDim spec
          numParams = modelParamCount spec

          -- Parameter offsets per layer
          paramOffsets = scanl (\off l -> off + denseOut l * denseIn l + denseOut l) 0 layers
          -- Scratchpad layout per layer: pre_l [out], act_l [out], d_act_l [out]
          scratchOffsets = scanl (\off l -> off + 3 * denseOut l) 0 layers
          totalScratch = last scratchOffsets

          headerLines =
            [ "#include <math.h>"
            , "#include <stdlib.h>"
            , "#include <string.h>"
            , ""
            , "#ifdef __aarch64__"
            , "#include <arm_neon.h>"
            , "#endif"
            , ""
            , "static inline double fml_gen_dot_f64(const double* __restrict a, const double* __restrict b, int n) {"
            , "#ifdef __aarch64__"
            , "    float64x2_t acc0 = vdupq_n_f64(0.0);"
            , "    float64x2_t acc1 = vdupq_n_f64(0.0);"
            , "    int i = 0;"
            , "    for (; i + 4 <= n; i += 4) {"
            , "        float64x2_t va0 = vld1q_f64(a + i);"
            , "        float64x2_t vb0 = vld1q_f64(b + i);"
            , "        float64x2_t va1 = vld1q_f64(a + i + 2);"
            , "        float64x2_t vb1 = vld1q_f64(b + i + 2);"
            , "        acc0 = vfmaq_f64(acc0, va0, vb0);"
            , "        acc1 = vfmaq_f64(acc1, va1, vb1);"
            , "    }"
            , "    float64x2_t sum2 = vaddq_f64(acc0, acc1);"
            , "    double sum = vgetq_lane_f64(sum2, 0) + vgetq_lane_f64(sum2, 1);"
            , "    for (; i < n; i++) {"
            , "        sum += a[i] * b[i];"
            , "    }"
            , "    return sum;"
            , "#else"
            , "    double sum = 0.0;"
            , "    for (int i = 0; i < n; i++) {"
            , "        sum += a[i] * b[i];"
            , "    }"
            , "    return sum;"
            , "#endif"
            , "}"
            , ""
            , "void " ++ fnName ++ "("
            , "    const double* __restrict params,"
            , "    const double* __restrict inputs,"
            , "    const double* __restrict targets,"
            , "    double* __restrict losses_out,"
            , "    double* __restrict grads_out,"
            , "    int batch_size) {"
            , "    double stack_buf[2048];"
            , "    const int needed = " ++ show totalScratch ++ ";"
            , "    double* scratch = (needed <= 2048) ? stack_buf : (double*)malloc((size_t)needed * sizeof(double));"
            ]

          paramPtrDecls = concatMap (\(idx, l, pOff, sOff) ->
            let wOff = pOff
                bOff = pOff + denseOut l * denseIn l
                outD = denseOut l
            in [ "    const double* w" ++ show idx ++ " = params + " ++ show wOff ++ ";"
               , "    const double* b" ++ show idx ++ " = params + " ++ show bOff ++ ";"
               , "    double* pre" ++ show idx ++ " = scratch + " ++ show sOff ++ ";"
               , "    double* act" ++ show idx ++ " = scratch + " ++ show (sOff + outD) ++ ";"
               , "    double* d_act" ++ show idx ++ " = scratch + " ++ show (sOff + 2 * outD) ++ ";"
               ]) (zip4 [0 :: Int ..] layers paramOffsets scratchOffsets)

          loopStart =
            [ "    const double inv_out = 1.0 / (double)" ++ show outDL ++ ";"
            , "    for (int s = 0; s < batch_size; s++) {"
            , "        const double* x = inputs + s * " ++ show inD0 ++ ";"
            , "        const double* y = targets + s * " ++ show outDL ++ ";"
            , "        double* g_sample = grads_out + s * " ++ show numParams ++ ";"
            ]

          gradPtrDecls = concatMap (\(idx, l, pOff) ->
            let wOff = pOff
                bOff = pOff + denseOut l * denseIn l
            in [ "        double* gw" ++ show idx ++ " = g_sample + " ++ show wOff ++ ";"
               , "        double* gb" ++ show idx ++ " = g_sample + " ++ show bOff ++ ";"
               ]) (zip3 [0 :: Int ..] layers paramOffsets)

          forwardPasses = concatMap (\(idx, l) ->
            let prevAct = if idx == 0 then "x" else "act" ++ show (idx - 1)
                inD = denseIn l
                outD = denseOut l
                actExpr = case denseAct l of
                  ActNone    -> "z"
                  ActReLU    -> "(z > 0.0) ? z : 0.0"
                  ActSigmoid -> "1.0 / (1.0 + exp(-z))"
                  ActTanh    -> "tanh(z)"
            in [ "        for (int r = 0; r < " ++ show outD ++ "; r++) {"
               , "            double z = fml_gen_dot_f64(w" ++ show idx ++ " + r * " ++ show inD ++ ", " ++ prevAct ++ ", " ++ show inD ++ ") + b" ++ show idx ++ "[r];"
               , "            pre" ++ show idx ++ "[r] = z;"
               , "            act" ++ show idx ++ "[r] = " ++ actExpr ++ ";"
               , "        }"
               ]) indexed

          lossBlock =
            [ "        double loss = 0.0;"
            , "        for (int o = 0; o < " ++ show outDL ++ "; o++) {"
            , "            double diff = act" ++ show lastIdx ++ "[o] - y[o];"
            , "            loss += diff * diff;"
            , "            d_act" ++ show lastIdx ++ "[o] = (2.0 * inv_out) * diff;"
            , "        }"
            , "        losses_out[s] = loss * inv_out;"
            ]

          backwardPasses = concatMap (\(idx, l) ->
            let prevAct = if idx == 0 then "x" else "act" ++ show (idx - 1)
                prevGrad = "d_act" ++ show (idx - 1)
                inD = denseIn l
                outD = denseOut l
                derivExpr = case denseAct l of
                  ActNone    -> "da"
                  ActReLU    -> "(pre" ++ show idx ++ "[r] > 0.0) ? da : 0.0"
                  ActSigmoid -> "da * a * (1.0 - a)"
                  ActTanh    -> "da * (1.0 - a * a)"
                zeroPrev =
                  if idx > 0
                    then ["        memset(" ++ prevGrad ++ ", 0, (size_t)" ++ show inD ++ " * sizeof(double));"]
                    else []
                neonBackBody =
                  if idx > 0
                    then [ "            float64x2_t vw = vld1q_f64(w_row + i);"
                         , "            float64x2_t vprev_g = vld1q_f64(" ++ prevGrad ++ " + i);"
                         , "            vst1q_f64(" ++ prevGrad ++ " + i, vfmaq_f64(vprev_g, vg, vw));"
                         ]
                    else []
                scalarBackBody =
                  if idx > 0
                    then ["            " ++ prevGrad ++ "[i] += g * w_row[i];"]
                    else []
            in zeroPrev ++
               [ "        for (int r = 0; r < " ++ show outD ++ "; r++) {"
               , "            double da = d_act" ++ show idx ++ "[r];"
               , "            double a = act" ++ show idx ++ "[r];"
               , "            double g = " ++ derivExpr ++ ";"
               , "            gb" ++ show idx ++ "[r] = g;"
               , "            double* gw_row = gw" ++ show idx ++ " + r * " ++ show inD ++ ";"
               ] ++
               (if idx > 0
                  then ["            const double* w_row = w" ++ show idx ++ " + r * " ++ show inD ++ ";"]
                  else []) ++
               [ "#ifdef __aarch64__"
               , "            float64x2_t vg = vdupq_n_f64(g);"
               , "            int i = 0;"
               , "            for (; i + 2 <= " ++ show inD ++ "; i += 2) {"
               , "                float64x2_t vpa = vld1q_f64(" ++ prevAct ++ " + i);"
               , "                vst1q_f64(gw_row + i, vmulq_f64(vg, vpa));"
               ] ++ neonBackBody ++
               [ "            }"
               , "            for (; i < " ++ show inD ++ "; i++) {"
               , "                gw_row[i] = g * " ++ prevAct ++ "[i];"
               ] ++ scalarBackBody ++
               [ "            }"
               , "#else"
               , "            for (int i = 0; i < " ++ show inD ++ "; i++) {"
               , "                gw_row[i] = g * " ++ prevAct ++ "[i];"
               ] ++ scalarBackBody ++
               [ "            }"
               , "#endif"
               , "        }"
               ]) (reverse indexed)

          footerLines =
            [ "    }"
            , "    if (scratch != stack_buf) {"
            , "        free(scratch);"
            , "    }"
            , "}"
            ]
      in unlines (headerLines ++ paramPtrDecls ++ loopStart ++ gradPtrDecls ++ forwardPasses ++ lossBlock ++ backwardPasses ++ footerLines)
  where
    zip4 (a:as) (b:bs) (c:cs) (d:ds) = (a, b, c, d) : zip4 as bs cs ds
    zip4 _ _ _ _ = []

-- | Compile a ModelSpec to a native shared library with clang and load via dlopen.
compileKernel :: ModelSpec -> IO CompiledKernel
compileKernel spec =
  case validateModelSpec spec of
    Left err -> ioError (userError ("compileKernel: " ++ err))
    Right () -> do
      tmpDir <- getTemporaryDirectory
      nonce <- getMonotonicTimeNSec
      let cPath   = tmpDir </> ("fml_kernel_" ++ show nonce ++ ".c")
          libPath = tmpDir </> ("fml_kernel_" ++ show nonce ++ ".dylib")
          symName = "fml_generated_vmap"
          cSource = emitVmapKernelC symName spec
      writeFile cPath cSource
      (code, _out, errMsg) <- readProcessWithExitCode
        "clang" ["-O3", "-fno-math-errno", "-shared", "-fPIC", "-o", libPath, cPath] ""
      case code of
        ExitFailure rc -> do
          safeRemove cPath
          ioError (userError ("compileKernel: clang failed (" ++ show rc ++ "): " ++ errMsg))
        ExitSuccess -> do
          dl <- dlopen libPath [RTLD_NOW]
          funPtr <- dlsym dl symName
          let fn = mkVmapKernel funPtr
          pure (CompiledKernel spec dl fn cPath libPath)

freeCompiledKernel :: CompiledKernel -> IO ()
freeCompiledKernel ck = do
  dlclose (ckDL ck) `catch` ignoreErr
  safeRemove (ckCPath ck)
  safeRemove (ckLibPath ck)
  where
    ignoreErr :: SomeException -> IO ()
    ignoreErr _ = pure ()

safeRemove :: FilePath -> IO ()
safeRemove path = removeFile path `catch` ignoreErr
  where
    ignoreErr :: SomeException -> IO ()
    ignoreErr _ = pure ()

withCompiledKernel :: ModelSpec -> (CompiledKernel -> IO a) -> IO a
withCompiledKernel spec = bracket (compileKernel spec) freeCompiledKernel

validateCompiledArgs :: String -> CompiledKernel -> Vec -> Vec -> Vec -> Int -> (Int, Int, Int)
validateCompiledArgs fnName ck params inputs targets batchSize
  | batchSize < 0 = error (fnName ++ ": negative batchSize")
  | vecLength params < numParams =
      error (fnName ++ ": params buffer too small")
  | vecLength inputs < batchSize * inD =
      error (fnName ++ ": inputs buffer too small")
  | vecLength targets < batchSize * outD =
      error (fnName ++ ": targets buffer too small")
  | otherwise = (numParams, inD, outD)
  where
    spec = ckSpec ck
    numParams = modelParamCount spec
    inD = modelInDim spec
    outD = modelOutDim spec

-- | Single-threaded execution of an auto-compiled vmap(valueAndGrad) kernel.
runCompiledVmap :: CompiledKernel -> Vec -> Vec -> Vec -> Int -> (Vec, Vec)
runCompiledVmap ck params inputs targets batchSize =
  let (numParams, _, _) = validateCompiledArgs "runCompiledVmap" ck params inputs targets batchSize
  in if batchSize == 0
       then (fromList [], fromList [])
       else unsafePerformIO $ do
         lossesFp <- mallocForeignPtrArray batchSize
         gradsFp  <- mallocForeignPtrArray (batchSize * numParams)
         withVecPtr params  $ \pp ->
           withVecPtr inputs  $ \pi_ ->
           withVecPtr targets $ \pt ->
           withForeignPtr lossesFp $ \pl ->
           withForeignPtr gradsFp  $ \pg ->
             ckFun ck
               (castPtr pp) (castPtr pi_) (castPtr pt)
               (castPtr pl) (castPtr pg)
               (fromIntegral batchSize)
         pure (Vec lossesFp 0 batchSize, Vec gradsFp 0 (batchSize * numParams))

-- | Multi-core lock-free parallel execution of an auto-compiled vmap(valueAndGrad) kernel.
runCompiledVmapPar :: CompiledKernel -> Vec -> Vec -> Vec -> Int -> (Vec, Vec)
runCompiledVmapPar ck params inputs targets batchSize =
  let (numParams, inD, outD) = validateCompiledArgs "runCompiledVmapPar" ck params inputs targets batchSize
  in if batchSize == 0
       then (fromList [], fromList [])
       else unsafePerformIO $ do
         caps <- getNumCapabilities
         if caps <= 1 || batchSize < caps * 16
           then pure (runCompiledVmap ck params inputs targets batchSize)
           else do
             lossesFp <- mallocForeignPtrArray batchSize
             gradsFp  <- mallocForeignPtrArray (batchSize * numParams)
             let chunkSize = (batchSize + caps - 1) `div` caps
                 ranges =
                   [ (start, min chunkSize (batchSize - start))
                   | c <- [0 .. caps - 1]
                   , let start = c * chunkSize
                   , start < batchSize
                   ]
             dones <- forM ranges $ \(start, count) -> do
               done <- newEmptyMVar
               _ <- forkIO $ do
                 withVecPtr params  $ \pp ->
                   withVecPtr inputs  $ \pi_ ->
                   withVecPtr targets $ \pt ->
                   withForeignPtr lossesFp $ \pl ->
                   withForeignPtr gradsFp  $ \pg ->
                     ckFun ck
                       (castPtr pp)
                       (castPtr (pi_ `plusPtr` (start * inD * sizeD)))
                       (castPtr (pt `plusPtr` (start * outD * sizeD)))
                       (castPtr (pl `plusPtr` (start * sizeD)))
                       (castPtr (pg `plusPtr` (start * numParams * sizeD)))
                       (fromIntegral count)
                 putMVar done ()
               pure done
             forM_ dones takeMVar
             pure (Vec lossesFp 0 batchSize, Vec gradsFp 0 (batchSize * numParams))
  where
    sizeD = sizeOf (0.0 :: Double)
