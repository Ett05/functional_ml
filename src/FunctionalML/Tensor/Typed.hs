{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE GADTs #-}
{-# LANGUAGE KindSignatures #-}
{-# LANGUAGE NoStarIsType #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE StrictData #-}
{-# LANGUAGE TypeApplications #-}
{-# LANGUAGE TypeOperators #-}
module FunctionalML.Tensor.Typed
  ( Tensor (..)
  , TypedMLP (..)
  , TypedNet (..)
  , fromList1D
  , fromList2D
  , fromVec1D
  , fromVec2D
  , dotTyped
  , matVecBiasTyped
  , packTypedMLP
  , vmapTypedMlpPar
  , toModelSpec
  ) where

import Data.Proxy (Proxy (..))
import GHC.TypeLits (KnownNat, Nat, type (*), type (+), natVal)
import FunctionalML.Compiler.Codegen
  ( Activation (..)
  , LayerSpec (..)
  , LossKind (..)
  , ModelSpec (..)
  )
import FunctionalML.Tensor.Storable
  ( Vec
  , dotStorable
  , fromList
  , matVecBiasStorable
  , toList
  , vecLength
  , vmapMlpValueAndGradPar
  )

-- | Phantom-shape-indexed tensor backed by zero-copy Storable Vec.
newtype Tensor (shape :: [Nat]) = UnsafeTensor
  { unTensor :: Vec
  } deriving (Eq, Show)

natInt :: forall n. KnownNat n => Int
natInt = fromIntegral (natVal (Proxy @n))

fromVec1D :: forall n. KnownNat n => Vec -> Either String (Tensor '[n])
fromVec1D v
  | vecLength v == expected = Right (UnsafeTensor v)
  | otherwise = Left $ "fromVec1D: expected length " ++ show expected ++ ", got " ++ show (vecLength v)
  where
    expected = natInt @n

fromVec2D :: forall m n. (KnownNat m, KnownNat n) => Vec -> Either String (Tensor '[m, n])
fromVec2D v
  | vecLength v == expected = Right (UnsafeTensor v)
  | otherwise = Left $ "fromVec2D: expected length " ++ show expected ++ ", got " ++ show (vecLength v)
  where
    expected = natInt @m * natInt @n

fromList1D :: forall n. KnownNat n => [Double] -> Either String (Tensor '[n])
fromList1D xs = fromVec1D (fromList xs)

fromList2D :: forall m n. (KnownNat m, KnownNat n) => [Double] -> Either String (Tensor '[m, n])
fromList2D xs = fromVec2D (fromList xs)

-- | Compile-time dimension-checked dot product.
dotTyped :: Tensor '[n] -> Tensor '[n] -> Double
dotTyped (UnsafeTensor a) (UnsafeTensor b) = dotStorable a b

-- | Compile-time dimension-checked matrix-vector multiply + bias.
matVecBiasTyped
  :: forall m n. (KnownNat m, KnownNat n)
  => Tensor '[m, n]
  -> Tensor '[n]
  -> Tensor '[m]
  -> Tensor '[m]
matVecBiasTyped (UnsafeTensor w) (UnsafeTensor x) (UnsafeTensor b) =
  UnsafeTensor (matVecBiasStorable w x b (natInt @m) (natInt @n))

-- | Compile-time shape-verified 2-layer MLP parameters.
data TypedMLP (i :: Nat) (h :: Nat) (o :: Nat) = TypedMLP
  { tw1 :: !(Tensor '[h, i])
  , tb1 :: !(Tensor '[h])
  , tw2 :: !(Tensor '[o, h])
  , tb2 :: !(Tensor '[o])
  } deriving (Eq, Show)

packTypedMLP :: TypedMLP i h o -> Tensor '[h * i + h + o * h + o]
packTypedMLP (TypedMLP (UnsafeTensor w1) (UnsafeTensor b1) (UnsafeTensor w2) (UnsafeTensor b2)) =
  UnsafeTensor (fromList (toList w1 ++ toList b1 ++ toList w2 ++ toList b2))

-- | Compile-time shape-verified batched vmap(valueAndGrad) over parallel C/NEON kernels.
vmapTypedMlpPar
  :: forall b i h o. (KnownNat b, KnownNat i, KnownNat h, KnownNat o)
  => TypedMLP i h o
  -> Tensor '[b, i]
  -> Tensor '[b, o]
  -> (Tensor '[b], Tensor '[b, h * i + h + o * h + o])
vmapTypedMlpPar mlp (UnsafeTensor xs) (UnsafeTensor ys) =
  let UnsafeTensor packed = packTypedMLP mlp
      (ls, gs) = vmapMlpValueAndGradPar packed xs ys (natInt @b) (natInt @i) (natInt @h) (natInt @o)
  in (UnsafeTensor ls, UnsafeTensor gs)

-- | Arbitrary-depth sequential network GADT enforcing adjacent layer dimensions at compile time.
data TypedNet (i :: Nat) (o :: Nat) where
  NetLayer :: (KnownNat i, KnownNat o) => Activation -> TypedNet i o
  NetSeq   :: (KnownNat i, KnownNat h, KnownNat o) => TypedNet i h -> TypedNet h o -> TypedNet i o

toLayers :: forall i o. TypedNet i o -> [LayerSpec]
toLayers (NetLayer act) = [DenseSpec (natInt @i) (natInt @o) act]
toLayers (NetSeq a b)   = toLayers a ++ toLayers b

toModelSpec :: TypedNet i o -> LossKind -> ModelSpec
toModelSpec net lossKind = ModelSpec (toLayers net) lossKind
