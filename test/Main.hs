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

  putStrLn "All tests passed!"
