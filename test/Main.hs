{-# LANGUAGE DataKinds #-}
{-# LANGUAGE TypeApplications #-}
module Main where

import Control.Exception (ErrorCall, evaluate, try)
import Control.Monad (unless)
import System.Exit (exitFailure)
import Text.Printf (printf)
import FunctionalML

assertBool :: String -> Bool -> IO ()
assertBool label cond =
  if cond
    then putStrLn ("[PASS] " ++ label)
    else do
      putStrLn ("[FAIL] " ++ label)
      exitFailure

assertThrows :: String -> a -> IO ()
assertThrows label expr = do
  res <- try @ErrorCall (evaluate expr)
  case res of
    Left _  -> putStrLn ("[PASS] " ++ label)
    Right _ -> do
      putStrLn ("[FAIL] Expected exception for: " ++ label)
      exitFailure

assertClose :: String -> [Double] -> [Double] -> Double -> IO ()
assertClose label actual expected tol = do
  unless (length actual == length expected) $ do
    printf "[FAIL] %s: length mismatch (%d vs %d)\n" label (length actual) (length expected)
    exitFailure
  let maxErr = maximum (0.0 : zipWith (\a b -> abs (a - b)) actual expected)
  if maxErr <= tol
    then printf "[PASS] %s (max diff: %.3e)\n" label maxErr
    else do
      printf "[FAIL] %s: max diff %.3e > %.3e\n" label maxErr tol
      exitFailure

main :: IO ()
main = do
  putStrLn "=== FunctionalML Test Suite ==="

  -- 1. FFI Bounds Safety
  let inD = 16
      hidD = 64
      outD = 4
      numP = hidD * inD + hidD + outD * hidD + outD
      goodP = replicateVec numP 0.1
      goodX = replicateVec (8 * inD) 0.2
      goodY = replicateVec (8 * outD) 0.3

  assertThrows "vmapMlpValueAndGrad rejects undersized params" $
    fst (vmapMlpValueAndGrad (replicateVec (numP - 1) 0.1) goodX goodY 8 inD hidD outD)
  assertThrows "vmapMlpValueAndGrad rejects undersized inputs" $
    fst (vmapMlpValueAndGrad goodP (replicateVec (8 * inD - 1) 0.2) goodY 8 inD hidD outD)
  assertThrows "vmapMlpValueAndGrad rejects undersized targets" $
    fst (vmapMlpValueAndGrad goodP goodX (replicateVec (8 * outD - 1) 0.3) 8 inD hidD outD)
  assertThrows "vmapMlpValueAndGradPar rejects negative batchSize" $
    fst (vmapMlpValueAndGradPar goodP goodX goodY (-1) inD hidD outD)
  assertThrows "matVecBiasStorable rejects undersized weights" $
    matVecBiasStorable (replicateVec 3 1.0) (replicateVec 2 1.0) (replicateVec 2 0.0) 2 2

  let (emptyL, emptyG) = vmapMlpValueAndGradPar goodP goodX goodY 0 inD hidD outD
  assertBool "batchSize == 0 returns empty Vecs" (vecLength emptyL == 0 && vecLength emptyG == 0)

  -- 2. Static C/NEON vs Reverse AD
  let mlp = initMLP inD hidD outD
      flatP = flattenMLP mlp
      pVec = fromList flatP
      b2 = 16
      xs2 = [ [sin (fromIntegral (s * inD + i) * 0.31) | i <- [0 .. inD - 1]] | s <- [0 .. b2 - 1] ]
      ys2 = [ [cos (fromIntegral (s * outD + o) * 0.47) | o <- [0 .. outD - 1]] | s <- [0 .. b2 - 1] ]
      xVec2 = fromList (concat xs2)
      yVec2 = fromList (concat ys2)
      (sL1, sG1) = vmapMlpValueAndGrad pVec xVec2 yVec2 b2 inD hidD outD
      (sLP, sGP) = vmapMlpValueAndGradPar pVec xVec2 yVec2 b2 inD hidD outD
      hs2 = map (\(x, y) -> valueAndGradN (\pe -> do
          ie <- mapM constExpr x
          pr <- mlpForwardTape pe ie inD hidD outD
          mseLossTape pr y
        ) flatP) (zip xs2 ys2)
  assertClose "Static C/NEON (1T) losses vs Reverse AD" (toList sL1) (map fst hs2) 1e-12
  assertClose "Static C/NEON (1T) grads vs Reverse AD" (toList sG1) (concatMap snd hs2) 1e-12
  assertClose "Static C/NEON (Par) losses vs Reverse AD" (toList sLP) (map fst hs2) 1e-12
  assertClose "Static C/NEON (Par) grads vs Reverse AD" (toList sGP) (concatMap snd hs2) 1e-12

  -- 3. Auto-Compiled Codegen Kernels (2-layer and 3-layer via TypedNet)
  let net2 :: TypedNet 16 4
      net2 = NetSeq (NetLayer @16 @64 ActReLU) (NetLayer @64 @4 ActSigmoid)
      spec2 = toModelSpec net2 LossMSE

  withCompiledKernel spec2 $ \ck2 -> do
    let (cL2, cG2) = runCompiledVmapPar ck2 pVec xVec2 yVec2 b2
    assertClose "Auto-compiled 2-layer losses vs Reverse AD" (toList cL2) (map fst hs2) 1e-12
    assertClose "Auto-compiled 2-layer grads vs Reverse AD" (toList cG2) (concatMap snd hs2) 1e-12
    assertThrows "runCompiledVmap rejects undersized params" $
      fst (runCompiledVmap ck2 (replicateVec 10 0.0) xVec2 yVec2 b2)

  let net3 :: TypedNet 16 4
      net3 = NetSeq
        (NetLayer @16 @64 ActReLU)
        (NetSeq (NetLayer @64 @32 ActTanh) (NetLayer @32 @4 ActSigmoid))
      spec3 = toModelSpec net3 LossMSE
      nP3 = modelParamCount spec3
      flatP3 = [sin (fromIntegral i * 0.13) * 0.35 | i <- [0 .. nP3 - 1]]
      pVec3 = fromList flatP3
      hs3 = map (\(x, y) -> valueAndGradN (\pe -> do
          ie <- mapM constExpr x
          evalModelSpecTape spec3 pe ie y
        ) flatP3) (zip xs2 ys2)

  withCompiledKernel spec3 $ \ck3 -> do
    let (cL3_1, cG3_1) = runCompiledVmap ck3 pVec3 xVec2 yVec2 b2
        (cL3_P, cG3_P) = runCompiledVmapPar ck3 pVec3 xVec2 yVec2 b2
    assertClose "Auto-compiled 3-layer (1T) losses vs Reverse AD" (toList cL3_1) (map fst hs3) 1e-12
    assertClose "Auto-compiled 3-layer (1T) grads vs Reverse AD" (toList cG3_1) (concatMap snd hs3) 1e-12
    assertClose "Auto-compiled 3-layer (Par) losses vs Reverse AD" (toList cL3_P) (map fst hs3) 1e-12
    assertClose "Auto-compiled 3-layer (Par) grads vs Reverse AD" (toList cG3_P) (concatMap snd hs3) 1e-12

  -- 4. Compile-Time Shape-Verified Typed Tensors
  assertBool "fromList1D rejects wrong length" $
    case fromList1D @4 [1.0, 2.0, 3.0] of
      Left _  -> True
      Right _ -> False
  assertBool "fromList2D rejects wrong length" $
    case fromList2D @2 @3 [1.0, 2.0, 3.0, 4.0] of
      Left _  -> True
      Right _ -> False

  case (,,,) <$> fromList2D @64 @16 (concat (weights (layer1 mlp)))
             <*> fromList1D @64 (biases (layer1 mlp))
             <*> fromList2D @4 @64 (concat (weights (layer2 mlp)))
             <*> fromList1D @4 (biases (layer2 mlp)) of
    Left err -> do
      putStrLn ("[FAIL] TypedMLP construction failed: " ++ err)
      exitFailure
    Right (tw1', tb1', tw2', tb2') -> do
      let tmlp = TypedMLP tw1' tb1' tw2' tb2'
      case (,) <$> fromList2D @16 @16 (concat xs2) <*> fromList2D @16 @4 (concat ys2) of
        Left err -> putStrLn ("[FAIL] Typed batch construction: " ++ err) >> exitFailure
        Right (tx, ty) -> do
          let (tLoss, tGrad) = vmapTypedMlpPar tmlp tx ty
          assertClose "TypedMLP vmap losses match untyped" (toList (unTensor tLoss)) (toList sLP) 1e-12
          assertClose "TypedMLP vmap grads match untyped" (toList (unTensor tGrad)) (toList sGP) 1e-12

  case (,,) <$> fromList2D @2 @3 [1, 2, 3, 4, 5, 6]
            <*> fromList1D @3 [10, 20, 30]
            <*> fromList1D @2 [1, 2] of
    Left err -> putStrLn ("[FAIL] Typed matVecBias setup: " ++ err) >> exitFailure
    Right (mW, mX, mB) -> do
      let res = matVecBiasTyped mW mX mB
      assertClose "matVecBiasTyped matches expected" (toList (unTensor res)) [141.0, 322.0] 1e-12
      assertBool "dotTyped matches expected" (abs (dotTyped mX mX - 1400.0) < 1e-12)

  -- 5. TinyGPT: Compile-Time Config, Finite-Diff Gradients, KV-Cache Exactness & AdamW
  let gptTyped :: TypedGPTConfig 8 4 8 2 2
      gptTyped = TypedGPTConfig
      gptCfg = toGPTConfig gptTyped
      gptP   = initGPTParams gptCfg 1337
      nGptP  = gptParamCount gptCfg
      gptToks = fromListI32 [0, 3, 5, 2,  7, 1, 4, 6]
      gptTgts = fromListI32 [3, 5, 2, 1,  1, 4, 6, 0]

  withCompiledGPT gptCfg $ \cg -> do
    let (loss1T, grad1T) = gptBatchValueAndGrad cg gptP gptToks gptTgts 2
        (lossPar, gradPar) = gptBatchValueAndGradPar cg gptP gptToks gptTgts 2
        (vmapLosses, vmapGrads) = gptVmapValueAndGradPar cg gptP gptToks gptTgts 2
        g1List  = toListF32 grad1T
        gParList = toListF32 gradPar
        vLList  = toListF32 vmapLosses
        vGList  = toListF32 vmapGrads
        avgVmapLoss = sum vLList / 2.0
        avgVmapGrad = zipWith (\a b -> (a + b) * 0.5) (take nGptP vGList) (drop nGptP vGList)

    assertBool "GPT 1T vs Par loss match" (abs (loss1T - lossPar) < 1e-6)
    assertBool "GPT 1T vs vmap mean loss match" (abs (loss1T - avgVmapLoss) < 1e-6)
    assertClose "GPT 1T vs Par grads match" (map realToFrac gParList) (map realToFrac g1List) 1e-5
    assertClose "GPT 1T vs vmap mean grads match" (map realToFrac avgVmapGrad) (map realToFrac g1List) 1e-5

    -- Finite-difference gradient check across EVERY parameter tensor type:
    -- wte, wpe, ln1_g, wqkv, wo, ln2_g, w1, w2, lnf_g, lm_head
    let v = gptVocab gptCfg
        t = gptSeqLen gptCfg
        d = gptDModel gptCfg
        ff = gptFFDim gptCfg
        lStride = gptLayerParamCount gptCfg
        l0Base = v * d + t * d
        l1Base = l0Base + lStride
        lnfBase = l1Base + lStride
        lmBase = lnfBase + d
        probeIndices =
          [ 0, 5, v * d - 1                             -- wte
          , v * d, v * d + 11                           -- wpe
          , l0Base, l0Base + d - 1                      -- layer 0 ln1_g
          , l0Base + d + 3, l0Base + d + d * d + 7      -- layer 0 wqkv (Q and K)
          , l0Base + d + 2 * d * d + 5                  -- layer 0 wqkv (V)
          , l0Base + d + 3 * d * d + 4                  -- layer 0 wo
          , l0Base + d + 4 * d * d                      -- layer 0 ln2_g
          , l0Base + 2 * d + 4 * d * d + 9              -- layer 0 w1
          , l0Base + 2 * d + 4 * d * d + ff * d + 12    -- layer 0 w2
          , l1Base, l1Base + d + 4                      -- layer 1 ln1_g & wqkv
          , l1Base + d + 3 * d * d + 2                  -- layer 1 wo
          , l1Base + 2 * d + 4 * d * d + 17             -- layer 1 w1
          , l1Base + 2 * d + 4 * d * d + ff * d + 6     -- layer 1 w2
          , lnfBase, lnfBase + 3                        -- lnf_g
          , lmBase, lmBase + 19, nGptP - 1              -- lm_head
          ]
        pList = toListF32 gptP
        epsFD = 3e-3 :: Float
        replaceAt idx val xs = take idx xs ++ [val] ++ drop (idx + 1) xs
        fdCheck idx =
          let pPlus  = fromListF32 (replaceAt idx (pList !! idx + epsFD) pList)
              pMinus = fromListF32 (replaceAt idx (pList !! idx - epsFD) pList)
              lPlus  = fst (gptBatchValueAndGrad cg pPlus gptToks gptTgts 2)
              lMinus = fst (gptBatchValueAndGrad cg pMinus gptToks gptTgts 2)
              fdGrad = realToFrac (lPlus - lMinus) / (2.0 * realToFrac epsFD) :: Double
              anGrad = realToFrac (g1List !! idx) :: Double
              absErr = abs (fdGrad - anGrad)
              relErr = absErr / max 1e-2 (abs anGrad)
          in (idx, absErr, relErr)
        fdResults = map fdCheck probeIndices
        worstAbs = maximum [a | (_, a, _) <- fdResults]
        worstRel = maximum [r | (_, _, r) <- fdResults]

    printf "[PASS] GPT Finite-Diff check (%d probes across all layers): worst abs=%.3e, worst rel=%.3e\n"
      (length probeIndices) worstAbs worstRel
    assertBool "GPT Finite-Diff gradients within float32 tolerance" (worstAbs < 2e-3 && worstRel < 2e-2)

    -- KV-Cache exactness check vs full-sequence gptForwardLogits
    let promptToks = [0, 3, 5, 2]
        fullLogits = toListF32 (gptForwardLogits cg gptP (fromListI32 (map fromIntegral promptToks)))
        kvLogits   = concat (gptStepKVAll cg gptP promptToks)
    assertClose "GPT KV-Cache logits match full forward pass"
      (map realToFrac kvLogits) (map realToFrac fullLogits) 1e-5

  -- Pure AdamW check
  let awCfg = AdamWConfig 0.01 0.9 0.99 1e-8 0.1
      awSt0 = initAdamWState 4
      awP0  = fromListF32 [1.0, -2.0, 0.5, 4.0]
      awG0  = fromListF32 [0.1, -0.2, 0.3, -0.4]
      (awSt1, awP1) = adamWStepF32 awCfg awSt0 awP0 awG0
      expectedP1 =
        [ let m1 = 0.1 * g
              v1 = 0.01 * g * g
              mHat = m1 / (1.0 - 0.9)
              vHat = v1 / (1.0 - 0.99)
          in p * (1.0 - 0.01 * 0.1) - 0.01 * mHat / (sqrt vHat + 1e-8)
        | (p, g) <- [(1.0, 0.1), (-2.0, -0.2), (0.5, 0.3), (4.0, -0.4)]
        ]
  assertBool "AdamW increments step count" (awStep awSt1 == 1)
  assertClose "AdamW step matches analytical formula" (map realToFrac (toListF32 awP1)) expectedP1 1e-6
  assertThrows "adamWStepF32 rejects mismatched lengths" $
    snd (adamWStepF32 awCfg awSt0 awP0 (fromListF32 [0.1, 0.2]))

  putStrLn "All tests passed!"
