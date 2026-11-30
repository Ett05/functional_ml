{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE GADTs #-}
{-# LANGUAGE KindSignatures #-}
{-# LANGUAGE NoStarIsType #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE StrictData #-}
{-# LANGUAGE TypeApplications #-}
{-# LANGUAGE TypeOperators #-}
module FunctionalML.GPT.Config
  ( GPTConfig (..)
  , TypedGPTConfig (..)
  , toGPTConfig
  , validateGPTConfig
  , gptFFDim
  , gptHeadDim
  , gptLayerParamCount
  , gptParamCount
  , initGPTParams
  ) where

import Data.Bits (shiftR)
import Data.Proxy (Proxy (..))
import Data.Word (Word64)
import GHC.TypeLits (KnownNat, Mod, Nat, natVal)
import FunctionalML.Tensor.StorableF32 (VecF32, fromListF32)

-- | Runtime configuration for a modern GPT architecture
-- (RMSNorm + Causal Multi-Head Self-Attention + SiLU MLP + Untied LM Head).
data GPTConfig = GPTConfig
  { gptVocab   :: !Int
  , gptSeqLen  :: !Int
  , gptDModel  :: !Int
  , gptNHeads  :: !Int
  , gptNLayers :: !Int
  } deriving (Eq, Show)

-- | Compile-time shape-verified GPT configuration enforcing `dModel `mod` nHeads == 0`.
data TypedGPTConfig (v :: Nat) (t :: Nat) (d :: Nat) (h :: Nat) (l :: Nat) where
  TypedGPTConfig
    :: (KnownNat v, KnownNat t, KnownNat d, KnownNat h, KnownNat l, Mod d h ~ 0)
    => TypedGPTConfig v t d h l

natInt :: forall n. KnownNat n => Int
natInt = fromIntegral (natVal (Proxy @n))

toGPTConfig :: forall v t d h l. TypedGPTConfig v t d h l -> GPTConfig
toGPTConfig TypedGPTConfig = GPTConfig
  { gptVocab   = natInt @v
  , gptSeqLen  = natInt @t
  , gptDModel  = natInt @d
  , gptNHeads  = natInt @h
  , gptNLayers = natInt @l
  }

validateGPTConfig :: GPTConfig -> Either String ()
validateGPTConfig cfg
  | gptVocab cfg <= 0   = Left "gptVocab must be positive"
  | gptSeqLen cfg <= 0  = Left "gptSeqLen must be positive"
  | gptDModel cfg <= 0  = Left "gptDModel must be positive"
  | gptNHeads cfg <= 0  = Left "gptNHeads must be positive"
  | gptNLayers cfg <= 0 = Left "gptNLayers must be positive"
  | gptDModel cfg `mod` gptNHeads cfg /= 0 =
      Left $ "gptDModel (" ++ show (gptDModel cfg) ++ ") must be divisible by gptNHeads (" ++ show (gptNHeads cfg) ++ ")"
  | otherwise = Right ()

gptFFDim :: GPTConfig -> Int
gptFFDim cfg = 4 * gptDModel cfg

gptHeadDim :: GPTConfig -> Int
gptHeadDim cfg = gptDModel cfg `div` gptNHeads cfg

-- | Parameter count per Transformer block:
-- ln1_g [D] + wqkv [3D, D] + wo [D, D] + ln2_g [D] + w1 [4D, D] + w2 [D, 4D]
gptLayerParamCount :: GPTConfig -> Int
gptLayerParamCount cfg =
  let d = gptDModel cfg
      ff = gptFFDim cfg
  in d + 3 * d * d + d * d + d + ff * d + d * ff

-- | Total flat parameter count:
-- wte [V, D] + wpe [T, D] + L * layerParams + lnf_g [D] + lm_head [V, D]
gptParamCount :: GPTConfig -> Int
gptParamCount cfg =
  let v = gptVocab cfg
      t = gptSeqLen cfg
      d = gptDModel cfg
      l = gptNLayers cfg
  in v * d + t * d + l * gptLayerParamCount cfg + d + v * d

-- | Deterministic pure parameter initializer using Box-Muller Gaussian sampling.
-- RMSNorm scales are initialized to 1.0; projections use std = 0.02
-- (residual output projections wo, w2 scaled by 1 / sqrt(2 * nLayers)).
initGPTParams :: GPTConfig -> Int -> VecF32
initGPTParams cfg seed =
  case validateGPTConfig cfg of
    Left err -> error ("initGPTParams: " ++ err)
    Right () ->
      let v  = gptVocab cfg
          t  = gptSeqLen cfg
          d  = gptDModel cfg
          ff = gptFFDim cfg
          l  = gptNLayers cfg
          stdBase = 0.02 :: Double
          stdRes  = stdBase / sqrt (2.0 * fromIntegral l)
          s0 = fromIntegral (max 1 (abs seed)) :: Word64

          (wte, s1)     = normals (v * d) stdBase s0
          (wpe, s2)     = normals (t * d) stdBase s1
          (layers, s3)  = initLayers l d ff stdBase stdRes s2
          lnfG          = replicate d 1.0
          (lmHead, _)   = normals (v * d) stdBase s3
      in fromListF32 (wte ++ wpe ++ layers ++ lnfG ++ lmHead)
  where
    nextU :: Word64 -> (Double, Word64)
    nextU s =
      let s' = s * 6364136223846793005 + 1442695040888963407
          hi = fromIntegral (s' `shiftR` 11) :: Double
          u  = (hi + 1.0) / 9007199254740993.0
      in (u, s')

    normals :: Int -> Double -> Word64 -> ([Float], Word64)
    normals count std st = go count st []
      where
        go 0 s acc = (reverse acc, s)
        go 1 s acc =
          let (u1, s1) = nextU s
              (u2, s2) = nextU s1
              z = sqrt (-2.0 * log u1) * cos (2.0 * pi * u2) * std
          in (reverse (realToFrac z : acc), s2)
        go n s acc =
          let (u1, s1) = nextU s
              (u2, s2) = nextU s1
              r = sqrt (-2.0 * log u1) * std
              z1 = r * cos (2.0 * pi * u2)
              z2 = r * sin (2.0 * pi * u2)
          in go (n - 2) s2 (realToFrac z2 : realToFrac z1 : acc)

    initLayers :: Int -> Int -> Int -> Double -> Double -> Word64 -> ([Float], Word64)
    initLayers 0 _ _ _ _ s = ([], s)
    initLayers k d ff stdBase stdRes s =
      let ln1G       = replicate d 1.0
          (wqkv, s1) = normals (3 * d * d) stdBase s
          (wo,   s2) = normals (d * d)     stdRes  s1
          ln2G       = replicate d 1.0
          (w1,   s3) = normals (ff * d)    stdBase s2
          (w2,   s4) = normals (d * ff)    stdRes  s3
          (rest, s5) = initLayers (k - 1) d ff stdBase stdRes s4
      in (ln1G ++ wqkv ++ wo ++ ln2G ++ w1 ++ w2 ++ rest, s5)
