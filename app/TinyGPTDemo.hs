{-# LANGUAGE DataKinds #-}
module Main where

import Control.Exception (evaluate)
import Data.Int (Int32)
import Data.List (nub, sort)
import qualified Data.Map.Strict as M
import GHC.Clock (getMonotonicTimeNSec)
import GHC.Conc (getNumCapabilities)
import Text.Printf (printf)
import FunctionalML

main :: IO ()
main = do
  caps <- getNumCapabilities
  putStrLn "================================================================="
  putStrLn "     FunctionalML TinyGPT Demo: Pure Haskell Training + KV Gen   "
  putStrLn "================================================================="
  printf "GHC Capabilities: %d\n" caps

  corpus <- readFile "data/tiny_shakespeare.txt"
  let chars = sort (nub corpus)
      vocabSize = length chars
      c2i = M.fromList (zip chars [0 :: Int32 ..])
      i2c = M.fromList (zip [0 :: Int ..] chars)
      encodeStr s = map (\ch -> M.findWithDefault 0 ch c2i) s
      decodeIds xs = map (\i -> M.findWithDefault '?' i i2c) xs
      encoded = encodeStr (take 120000 corpus)
      totalLen = length encoded

  let seqLen = 64
      cfg = GPTConfig
        { gptVocab   = vocabSize
        , gptSeqLen  = seqLen
        , gptDModel  = 64
        , gptNHeads  = 4
        , gptNLayers = 2
        }
      numParams = gptParamCount cfg
      batchSize = 16
      totalSteps = 300
      baseLr = 3e-3 :: Float
      minLr  = 3e-4 :: Float

  printf "Corpus chars used: %d | Vocab: %d | SeqLen: %d | Layers: %d | d_model: %d | Params: %d\n\n"
    totalLen vocabSize seqLen (gptNLayers cfg) (gptDModel cfg) numParams

  -- Pre-slice rolling batch windows deterministically
  let makeBatch step =
        let stride = (totalLen - seqLen - 2) `div` batchSize
            starts = [((step * 37 + b * stride) `mod` (totalLen - seqLen - 2)) | b <- [0 .. batchSize - 1]]
            toks = concatMap (\st -> take seqLen (drop st encoded)) starts
            tgts = concatMap (\st -> take seqLen (drop (st + 1) encoded)) starts
        in (fromListI32 toks, fromListI32 tgts)

      cosineLr step =
        let progress = fromIntegral step / fromIntegral totalSteps :: Double
            coeff = 0.5 * (1.0 + cos (pi * progress))
        in minLr + realToFrac coeff * (baseLr - minLr)

      p0 = initGPTParams cfg 42
      opt0 = initAdamWState numParams
      baseAwCfg = defaultAdamWConfig { awWeightDecay = 0.01 }

  withCompiledGPT cfg $ \cg -> do
    putStrLn "Compiling GPT C99/NEON/Accelerate kernel... OK"
    putStrLn "Training purely via tail recursion & immutable AdamW state transitions:\n"

    let trainLoop :: Int -> VecF32 -> AdamWState -> IO VecF32
        trainLoop step params optState
          | step > totalSteps = pure params
          | otherwise = do
              t0 <- getMonotonicTimeNSec
              let (toks, tgts) = makeBatch step
                  (loss, grads) = gptBatchValueAndGradPar cg params toks tgts batchSize
                  lr = cosineLr step
                  awCfg = baseAwCfg { awLr = lr }
                  (nextOpt, nextParams) = adamWStepF32 awCfg optState params grads
              _ <- evaluate (loss + indexF32 nextParams 0)
              t1 <- getMonotonicTimeNSec
              let ms = fromIntegral (t1 - t0) / 1e6 :: Double
              if step == 1 || step `mod` 50 == 0 || step == totalSteps
                then printf "Step %3d/%d | Loss: %.4f | LR: %.5f | Step time: %6.2f ms\n"
                       step totalSteps (realToFrac loss :: Double) (realToFrac lr :: Double) ms
                else pure ()
              trainLoop (step + 1) nextParams nextOpt

    finalParams <- trainLoop 1 p0 opt0

    let prompt = "ROMEO:\n"
        promptIds = map fromIntegral (encodeStr prompt)
        genTokens = 200
    tg0 <- getMonotonicTimeNSec
    let generatedIds = gptGenerate cg finalParams promptIds genTokens 0.8 99
        !_ = last generatedIds
    tg1 <- getMonotonicTimeNSec
    let genMs = fromIntegral (tg1 - tg0) / 1e6 :: Double
        tokPerSec = fromIntegral genTokens / (genMs / 1000.0) :: Double

    putStrLn "\n--- KV-Cached Generation Sample (200 chars, temp=0.8) ---"
    printf "Generation throughput: %.2f ms total (%.0f tokens/sec)\n\n" genMs tokPerSec
    putStrLn (prompt ++ decodeIds generatedIds)
