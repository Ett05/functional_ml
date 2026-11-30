{-# LANGUAGE DataKinds #-}
{-# LANGUAGE TypeApplications #-}
module Main where

import Control.Exception (evaluate)
import Control.Monad (forM_)
import Data.List (sort)
import GHC.Clock (getMonotonicTimeNSec)
import GHC.Conc (getNumCapabilities)
import Text.Printf (printf)
import FunctionalML

-- | Force evaluation of Storable Vec results in O(1) without unpacking to a list
forceVec :: Vec -> Double
forceVec v
  | vecLength v == 0 = 0.0
  | otherwise        = indexVec v 0 + indexVec v (vecLength v - 1)

{-# NOINLINE runTapeBench #-}
runTapeBench :: [Double] -> [([Double], [Double])] -> Int -> Int -> Int -> IO Double
runTapeBench flatParams samples inDim hiddenDim outDim = do
  let res = map (\(x, y) -> valueAndGradN (\pExprs -> do
              inExprs <- mapM constExpr x
              preds   <- mlpForwardTape pExprs inExprs inDim hiddenDim outDim
              mseLossTape preds y
            ) flatParams) samples
  evaluate (sum (map fst res) + sum (map (head . snd) res))

{-# NOINLINE runStorable1T #-}
runStorable1T :: Vec -> Vec -> Vec -> Int -> Int -> Int -> Int -> IO Double
runStorable1T paramsVec xVec yVec batchSize inDim hiddenDim outDim = do
  let (lv, gv) = vmapMlpValueAndGrad paramsVec xVec yVec batchSize inDim hiddenDim outDim
  evaluate (forceVec lv + forceVec gv)

{-# NOINLINE runStorablePar #-}
runStorablePar :: Vec -> Vec -> Vec -> Int -> Int -> Int -> Int -> IO Double
runStorablePar paramsVec xVec yVec batchSize inDim hiddenDim outDim = do
  let (lv, gv) = vmapMlpValueAndGradPar paramsVec xVec yVec batchSize inDim hiddenDim outDim
  evaluate (forceVec lv + forceVec gv)

{-# NOINLINE runCompiled1T #-}
runCompiled1T :: CompiledKernel -> Vec -> Vec -> Vec -> Int -> IO Double
runCompiled1T ck paramsVec xVec yVec batchSize = do
  let (lv, gv) = runCompiledVmap ck paramsVec xVec yVec batchSize
  evaluate (forceVec lv + forceVec gv)

{-# NOINLINE runCompiledPar #-}
runCompiledPar :: CompiledKernel -> Vec -> Vec -> Vec -> Int -> IO Double
runCompiledPar ck paramsVec xVec yVec batchSize = do
  let (lv, gv) = runCompiledVmapPar ck paramsVec xVec yVec batchSize
  evaluate (forceVec lv + forceVec gv)

-- | Time an IO action in microseconds across `iters` runs (after `warmup` runs)
measureUs :: Int -> Int -> (Int -> IO Double) -> IO (Double, Double, Double)
measureUs warmup iters action = do
  forM_ [1 .. warmup] $ \i -> action i
  times <- mapM (\i -> do
    t0 <- getMonotonicTimeNSec
    !_ <- action i
    t1 <- getMonotonicTimeNSec
    pure (fromIntegral (t1 - t0) / 1000.0 :: Double)
    ) [1 .. iters]
  let sorted = sort times
      minT = head sorted
      medT = sorted !! (iters `div` 2)
      p95T = sorted !! min (iters - 1) ((iters * 95) `div` 100)
  pure (minT, medT, p95T)

main :: IO ()
main = do
  caps <- getNumCapabilities
  putStrLn "==========================================================================="
  putStrLn "    FunctionalML Benchmark: vmap(valueAndGrad) Static & Auto-Compiled      "
  putStrLn "==========================================================================="
  printf "GHC Capabilities (threads): %d | C Flags: -O3 -fno-math-errno (Strict IEEE-754)\n\n" caps

  let inDim = 16
      hiddenDim = 64
      outDim = 4
      mlp = initMLP inDim hiddenDim outDim
      flatParams = flattenMLP mlp
      numParams = length flatParams
      paramsVec = fromList flatParams

      net2 :: TypedNet 16 4
      net2 = NetSeq (NetLayer @16 @64 ActReLU) (NetLayer @64 @4 ActSigmoid)
      spec2 = toModelSpec net2 LossMSE

      net3 :: TypedNet 16 4
      net3 = NetSeq
        (NetLayer @16 @64 ActReLU)
        (NetSeq (NetLayer @64 @32 ActTanh) (NetLayer @32 @4 ActSigmoid))
      spec3 = toModelSpec net3 LossMSE
      numParams3 = modelParamCount spec3
      paramsVec3 = fromList [sin (fromIntegral i * 0.13) * 0.35 | i <- [0 .. numParams3 - 1]]

  withCompiledKernel spec2 $ \ck2 ->
    withCompiledKernel spec3 $ \ck3 -> do
      -- -------------------------------------------------------------
      -- 1. Correctness Check: Static & Auto-Compiled vs Reverse AD
      -- -------------------------------------------------------------
      putStrLn "--- 1. Correctness Check (Static & Auto-Compiled vs Reverse.hs Tape) ---"
      let checkBatch = 8
          sampleInputs  = [ [sin (fromIntegral (s * inDim + i) * 0.3) | i <- [0 .. inDim - 1]] | s <- [0 .. checkBatch - 1] ]
          sampleTargets = [ [cos (fromIntegral (s * outDim + o) * 0.5) | o <- [0 .. outDim - 1]] | s <- [0 .. checkBatch - 1] ]
          inVec  = fromList (concat sampleInputs)
          tgtVec = fromList (concat sampleTargets)

          (cLossesV, cGradsV) = vmapMlpValueAndGrad paramsVec inVec tgtVec checkBatch inDim hiddenDim outDim
          (gLossesV, gGradsV) = runCompiledVmapPar ck2 paramsVec inVec tgtVec checkBatch

          hsPerSample (x, y) = valueAndGradN (\pExprs -> do
              inExprs <- mapM constExpr x
              preds   <- mlpForwardTape pExprs inExprs inDim hiddenDim outDim
              mseLossTape preds y
            ) flatParams
          hsResults = map hsPerSample (zip sampleInputs sampleTargets)
          hsLosses  = map fst hsResults
          hsGrads   = concatMap snd hsResults

          maxLossErr    = maximum (zipWith (\a b -> abs (a - b)) (toList cLossesV) hsLosses)
          maxGradErr    = maximum (zipWith (\a b -> abs (a - b)) (toList cGradsV) hsGrads)
          maxGenLossErr = maximum (zipWith (\a b -> abs (a - b)) (toList gLossesV) hsLosses)
          maxGenErr     = maximum (zipWith (\a b -> abs (a - b)) (toList gGradsV) hsGrads)

      printf "Static 2-Layer  | Max Loss Diff: %.3e | Max Grad Diff: %.3e\n" maxLossErr maxGradErr
      printf "Codegen 2-Layer | Max Loss Diff: %.3e | Max Grad Diff: %.3e\n" maxGenLossErr maxGenErr
      if maxLossErr < 1e-12 && maxGradErr < 1e-12 && maxGenLossErr < 1e-12 && maxGenErr < 1e-12
        then putStrLn "PASS: Both static and auto-compiled kernels match pure Reverse AD.\n"
        else error "FAIL: Numerical mismatch!"

      -- -------------------------------------------------------------
      -- 2. 2-Layer MLP Scaling Benchmark (16 -> 64 -> 4)
      -- -------------------------------------------------------------
      putStrLn "--- 2. 2-Layer MLP Benchmark (16 -> 64 -> 4, ReLU -> Sigmoid -> MSE) ---"
      printf "Parameters per sample: %d\n\n" numParams
      printf "%-8s | %-25s | %-11s | %-11s | %-11s | %-12s\n"
        ("Batch" :: String) ("Backend" :: String) ("Min (us)" :: String) ("Med (us)" :: String) ("p95 (us)" :: String) ("Samples/sec" :: String)
      putStrLn (replicate 91 '-')

      forM_ [64, 256, 1024, 4096] $ \batchSize -> do
        let xs = [ sin (fromIntegral (s * inDim + i) * 0.17) | s <- [0 .. batchSize - 1], i <- [0 .. inDim - 1] ]
            ys = [ cos (fromIntegral (s * outDim + o) * 0.23) | s <- [0 .. batchSize - 1], o <- [0 .. outDim - 1] ]
            xVec = fromList xs
            yVec = fromList ys
            samples = [ (take inDim (drop (s * inDim) xs), take outDim (drop (s * outDim) ys)) | s <- [0 .. batchSize - 1] ]

        if batchSize <= 256
          then do
            (mn, md, p95) <- measureUs 1 3 $ \_ ->
              runTapeBench flatParams samples inDim hiddenDim outDim
            let sps = fromIntegral batchSize / (md / 1e6)
            printf "%-8d | %-25s | %11.1f | %11.1f | %11.1f | %12.0f\n"
              batchSize ("Haskell Tape ([Double])" :: String) mn md p95 sps
          else pure ()

        (mn1, md1, p95_1) <- measureUs 5 25 $ \_ ->
          runStorable1T paramsVec xVec yVec batchSize inDim hiddenDim outDim
        printf "%-8d | %-25s | %11.1f | %11.1f | %11.1f | %12.0f\n"
          batchSize ("Static C/NEON (1T)" :: String) mn1 md1 p95_1 (fromIntegral batchSize / (md1 / 1e6))

        (mnP, mdP, p95_P) <- measureUs 5 25 $ \_ ->
          runStorablePar paramsVec xVec yVec batchSize inDim hiddenDim outDim
        printf "%-8d | %-25s | %11.1f | %11.1f | %11.1f | %12.0f\n"
          batchSize ("Static C/NEON (Par)" :: String) mnP mdP p95_P (fromIntegral batchSize / (mdP / 1e6))

        (mnG, mdG, p95_G) <- measureUs 5 25 $ \_ ->
          runCompiledPar ck2 paramsVec xVec yVec batchSize
        printf "%-8d | %-25s | %11.1f | %11.1f | %11.1f | %12.0f\n"
          batchSize ("Auto-Compiled NEON (Par)" :: String) mnG mdG p95_G (fromIntegral batchSize / (mdG / 1e6))
        putStrLn (replicate 91 '-')

      -- -------------------------------------------------------------
      -- 3. 3-Layer MLP Scaling Benchmark (16 -> 64 -> 32 -> 4)
      -- -------------------------------------------------------------
      putStrLn "\n--- 3. Auto-Compiled 3-Layer MLP Benchmark (16 -> 64 -> 32 -> 4, ReLU -> Tanh -> Sigmoid) ---"
      printf "Parameters per sample: %d\n\n" numParams3
      printf "%-8s | %-25s | %-11s | %-11s | %-11s | %-12s\n"
        ("Batch" :: String) ("Backend" :: String) ("Min (us)" :: String) ("Med (us)" :: String) ("p95 (us)" :: String) ("Samples/sec" :: String)
      putStrLn (replicate 91 '-')

      forM_ [64, 256, 1024, 4096] $ \batchSize -> do
        let xs = [ sin (fromIntegral (s * inDim + i) * 0.17) | s <- [0 .. batchSize - 1], i <- [0 .. inDim - 1] ]
            ys = [ cos (fromIntegral (s * outDim + o) * 0.23) | s <- [0 .. batchSize - 1], o <- [0 .. outDim - 1] ]
            xVec = fromList xs
            yVec = fromList ys

        (mn3_1, md3_1, p95_3_1) <- measureUs 5 25 $ \_ ->
          runCompiled1T ck3 paramsVec3 xVec yVec batchSize
        printf "%-8d | %-25s | %11.1f | %11.1f | %11.1f | %12.0f\n"
          batchSize ("Auto-Compiled 3L (1T)" :: String) mn3_1 md3_1 p95_3_1 (fromIntegral batchSize / (md3_1 / 1e6))

        (mn3_P, md3_P, p95_3_P) <- measureUs 5 25 $ \_ ->
          runCompiledPar ck3 paramsVec3 xVec yVec batchSize
        printf "%-8d | %-25s | %11.1f | %11.1f | %11.1f | %12.0f\n"
          batchSize ("Auto-Compiled 3L (Par)" :: String) mn3_P md3_P p95_3_P (fromIntegral batchSize / (md3_P / 1e6))
        putStrLn (replicate 91 '-')
