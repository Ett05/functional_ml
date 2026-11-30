{-# LANGUAGE DataKinds #-}
{-# LANGUAGE TypeApplications #-}
module Main where

import Control.Exception (evaluate)
import Control.Monad (forM_)
import Data.Int (Int32)
import Data.List (sort)
import GHC.Clock (getMonotonicTimeNSec)
import GHC.Conc (getNumCapabilities)
import Text.Printf (printf)
import FunctionalML

forceF32 :: VecF32 -> Float
forceF32 v
  | vecF32Length v == 0 = 0.0
  | otherwise = indexF32 v 0 + indexF32 v (vecF32Length v - 1)

{-# NOINLINE runTrainStep #-}
runTrainStep :: CompiledGPT -> AdamWConfig -> AdamWState -> VecF32 -> VecI32 -> VecI32 -> Int -> IO Float
runTrainStep cg awCfg optSt params toks tgts b = do
  let (loss, grads) = gptBatchValueAndGradPar cg params toks tgts b
      (_, nextP) = adamWStepF32 awCfg optSt params grads
  evaluate (loss + forceF32 nextP)

{-# NOINLINE runVmapDPSGD #-}
runVmapDPSGD :: CompiledGPT -> VecF32 -> VecI32 -> VecI32 -> Int -> IO Float
runVmapDPSGD cg params toks tgts b = do
  let (lv, gv) = gptVmapValueAndGradPar cg params toks tgts b
  evaluate (forceF32 lv + forceF32 gv)

{-# NOINLINE runKVGen #-}
runKVGen :: CompiledGPT -> VecF32 -> [Int] -> Int -> Int -> IO Int
runKVGen cg params prompt maxToks seed = do
  let out = gptGenerate cg params prompt maxToks 0.8 seed
  evaluate (sum out)

measureMs :: Int -> Int -> (Int -> IO a) -> IO (Double, Double, Double)
measureMs warmup iters action = do
  forM_ [1 .. warmup] $ \i -> action i
  times <- mapM (\i -> do
    t0 <- getMonotonicTimeNSec
    !_ <- action i
    t1 <- getMonotonicTimeNSec
    pure (fromIntegral (t1 - t0) / 1e6 :: Double)
    ) [1 .. iters]
  let sorted = sort times
      minT = head sorted
      medT = sorted !! (iters `div` 2)
      p95T = sorted !! min (iters - 1) ((iters * 95) `div` 100)
  pure (minT, medT, p95T)

makeSynthBatch :: Int -> Int -> Int -> (VecI32, VecI32)
makeSynthBatch b t v =
  let toks = [fromIntegral (((s * 31 + i * 7 + 3) `mod` v)) :: Int32 | s <- [0 .. b - 1], i <- [0 .. t - 1]]
      tgts = [fromIntegral (((s * 31 + (i + 1) * 7 + 3) `mod` v)) :: Int32 | s <- [0 .. b - 1], i <- [0 .. t - 1]]
  in (fromListI32 toks, fromListI32 tgts)

benchModel :: String -> GPTConfig -> IO ()
benchModel label cfg = do
  let np = gptParamCount cfg
      params = initGPTParams cfg 42
      optSt  = initAdamWState np
      awCfg  = defaultAdamWConfig
      t = gptSeqLen cfg
      v = gptVocab cfg

  putStrLn ("--- " ++ label ++ " ---")
  printf "Config: V=%d, T=%d, D=%d, H=%d, L=%d | Params: %d\n\n"
    v t (gptDModel cfg) (gptNHeads cfg) (gptNLayers cfg) np
  printf "%-30s | %-7s | %-9s | %-9s | %-9s | %-14s\n"
    ("Workload" :: String) ("Batch" :: String) ("Min (ms)" :: String) ("Med (ms)" :: String) ("p95 (ms)" :: String) ("Throughput" :: String)
  putStrLn (replicate 92 '-')

  withCompiledGPT cfg $ \cg -> do
    forM_ [16, 32] $ \b -> do
      let (toks, tgts) = makeSynthBatch b t v
      (mnT, mdT, p95T) <- measureMs 3 15 $ \_ ->
        runTrainStep cg awCfg optSt params toks tgts b
      let tokPerSec = fromIntegral (b * t) / (mdT / 1000.0)
      printf "%-30s | %-7d | %9.3f | %9.3f | %9.3f | %9.0f tok/s\n"
        ("Train Step (Fwd+Bwd+AdamW)" :: String) b mnT mdT p95T tokPerSec

      (mnV, mdV, p95V) <- measureMs 3 15 $ \_ ->
        runVmapDPSGD cg params toks tgts b
      let sampPerSec = fromIntegral b / (mdV / 1000.0)
      printf "%-30s | %-7d | %9.3f | %9.3f | %9.3f | %9.0f smp/s\n"
        ("DP-SGD vmap(valueAndGrad)" :: String) b mnV mdV p95V sampPerSec

    let genToks = 60
    (mnG, mdG, p95G) <- measureMs 5 25 $ \i ->
      runKVGen cg params [1, 5, 12, 7] genToks i
    let genTps = fromIntegral genToks / (mdG / 1000.0)
    printf "%-30s | %-7d | %9.3f | %9.3f | %9.3f | %9.0f tok/s\n"
      ("KV-Cache Generate (60 tok)" :: String) (1 :: Int) mnG mdG p95G genTps
    putStrLn ""

main :: IO ()
main = do
  caps <- getNumCapabilities
  putStrLn "============================================================================================"
  putStrLn "      FunctionalML TinyGPT Benchmark: C99/NEON/Accelerate vs PyTorch Equivalence Fixture    "
  putStrLn "============================================================================================"
  printf "GHC Capabilities: %d | dtype: float32\n\n" caps

  let smallCfg = toGPTConfig (TypedGPTConfig @65 @64 @64 @4 @2)
      medCfg   = toGPTConfig (TypedGPTConfig @65 @64 @128 @4 @2)

  -- Write exact PyTorch cross-framework gradient verification fixture for TinyGPT-Small (B=4)
  withCompiledGPT smallCfg $ \cg -> do
    let p = initGPTParams smallCfg 42
        (toks, tgts) = makeSynthBatch 4 (gptSeqLen smallCfg) (gptVocab smallCfg)
        (lossVal, grads) = gptBatchValueAndGradPar cg p toks tgts 4
    writeVecF32File "/tmp/fml_gpt_verify_params.bin" p
    writeVecI32File "/tmp/fml_gpt_verify_tokens.bin" toks
    writeVecI32File "/tmp/fml_gpt_verify_targets.bin" tgts
    writeVecF32File "/tmp/fml_gpt_verify_grads.bin" grads
    writeVecF32File "/tmp/fml_gpt_verify_loss.bin" (fromListF32 [lossVal])
    printf "Exported PyTorch verification fixture (TinyGPT-Small, B=4, loss=%.6f)\n\n"
      (realToFrac lossVal :: Double)

  benchModel "TinyGPT-Small (D=64, H=4, L=2)" smallCfg
  benchModel "TinyGPT-Medium (D=128, H=4, L=2)" medCfg
