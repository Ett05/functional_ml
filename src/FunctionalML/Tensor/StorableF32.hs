{-# LANGUAGE ForeignFunctionInterface #-}
{-# LANGUAGE StrictData #-}
module FunctionalML.Tensor.StorableF32
  ( VecF32 (..)
  , VecI32 (..)
  , fromListF32
  , toListF32
  , replicateF32
  , sliceF32
  , indexF32
  , vecF32Length
  , withVecF32Ptr
  , fromListI32
  , toListI32
  , sliceI32
  , indexI32
  , vecI32Length
  , withVecI32Ptr
  , writeVecF32File
  , writeVecI32File
  , AdamWConfig (..)
  , AdamWState (..)
  , defaultAdamWConfig
  , initAdamWState
  , adamWStepF32
  ) where

import Data.Int (Int32)
import Foreign.C.Types (CFloat (..), CInt (..))
import Foreign.ForeignPtr (ForeignPtr, mallocForeignPtrArray, withForeignPtr)
import Foreign.Marshal.Array (peekArray, pokeArray)
import Foreign.Ptr (Ptr, castPtr, plusPtr)
import Foreign.Storable (peekElemOff, sizeOf)
import System.IO (IOMode (WriteMode), hPutBuf, withBinaryFile)
import System.IO.Unsafe (unsafePerformIO)

-- | Contiguous, immutable, zero-copy sliceable Storable vector of 32-bit Floats.
data VecF32 = VecF32
  { vecF32Ptr :: !(ForeignPtr Float)
  , vecF32Off :: !Int
  , vecF32Len :: !Int
  }

instance Show VecF32 where
  show v = "VecF32 " ++ show (toListF32 v)

instance Eq VecF32 where
  a == b = toListF32 a == toListF32 b

-- | Contiguous, immutable, zero-copy sliceable Storable vector of 32-bit Ints.
data VecI32 = VecI32
  { vecI32Ptr :: !(ForeignPtr Int32)
  , vecI32Off :: !Int
  , vecI32Len :: !Int
  }

instance Show VecI32 where
  show v = "VecI32 " ++ show (toListI32 v)

instance Eq VecI32 where
  a == b = toListI32 a == toListI32 b

vecF32Length :: VecF32 -> Int
vecF32Length = vecF32Len

vecI32Length :: VecI32 -> Int
vecI32Length = vecI32Len

withVecF32Ptr :: VecF32 -> (Ptr Float -> IO a) -> IO a
withVecF32Ptr (VecF32 fp off _) action =
  withForeignPtr fp $ \p ->
    action (p `plusPtr` (off * sizeOf (0.0 :: Float)))

withVecI32Ptr :: VecI32 -> (Ptr Int32 -> IO a) -> IO a
withVecI32Ptr (VecI32 fp off _) action =
  withForeignPtr fp $ \p ->
    action (p `plusPtr` (off * sizeOf (0 :: Int32)))

sliceF32 :: Int -> Int -> VecF32 -> VecF32
sliceF32 off len (VecF32 fp baseOff baseLen)
  | off < 0 || len < 0 || off + len > baseLen =
      error "sliceF32: slice out of bounds"
  | otherwise = VecF32 fp (baseOff + off) len

sliceI32 :: Int -> Int -> VecI32 -> VecI32
sliceI32 off len (VecI32 fp baseOff baseLen)
  | off < 0 || len < 0 || off + len > baseLen =
      error "sliceI32: slice out of bounds"
  | otherwise = VecI32 fp (baseOff + off) len

indexF32 :: VecF32 -> Int -> Float
indexF32 v@(VecF32 _ _ n) i
  | i < 0 || i >= n = error "indexF32: index out of bounds"
  | otherwise = unsafePerformIO $ withVecF32Ptr v (`peekElemOff` i)

indexI32 :: VecI32 -> Int -> Int32
indexI32 v@(VecI32 _ _ n) i
  | i < 0 || i >= n = error "indexI32: index out of bounds"
  | otherwise = unsafePerformIO $ withVecI32Ptr v (`peekElemOff` i)

fromListF32 :: [Float] -> VecF32
fromListF32 xs = unsafePerformIO $ do
  let n = length xs
  fp <- mallocForeignPtrArray n
  withForeignPtr fp (`pokeArray` xs)
  pure (VecF32 fp 0 n)

toListF32 :: VecF32 -> [Float]
toListF32 v@(VecF32 _ _ n) = unsafePerformIO $
  withVecF32Ptr v (peekArray n)

replicateF32 :: Int -> Float -> VecF32
replicateF32 n val
  | n < 0     = error "replicateF32: negative length"
  | otherwise = fromListF32 (replicate n val)

fromListI32 :: [Int32] -> VecI32
fromListI32 xs = unsafePerformIO $ do
  let n = length xs
  fp <- mallocForeignPtrArray n
  withForeignPtr fp (`pokeArray` xs)
  pure (VecI32 fp 0 n)

toListI32 :: VecI32 -> [Int32]
toListI32 v@(VecI32 _ _ n) = unsafePerformIO $
  withVecI32Ptr v (peekArray n)

writeVecF32File :: FilePath -> VecF32 -> IO ()
writeVecF32File path v =
  withBinaryFile path WriteMode $ \h ->
    withVecF32Ptr v $ \p ->
      hPutBuf h p (vecF32Len v * sizeOf (0.0 :: Float))

writeVecI32File :: FilePath -> VecI32 -> IO ()
writeVecI32File path v =
  withBinaryFile path WriteMode $ \h ->
    withVecI32Ptr v $ \p ->
      hPutBuf h p (vecI32Len v * sizeOf (0 :: Int32))

-- ---------------------------------------------------------------------------
-- Pure Fused NEON AdamW Optimizer
-- ---------------------------------------------------------------------------

foreign import ccall unsafe "kernels.h fml_adamw_step_f32"
  c_adamw_step_f32
    :: Ptr CFloat -> Ptr CFloat -> Ptr CFloat -> Ptr CFloat
    -> Ptr CFloat -> Ptr CFloat -> Ptr CFloat
    -> CInt -> CFloat -> CFloat -> CFloat -> CFloat -> CFloat -> CInt -> IO ()

data AdamWConfig = AdamWConfig
  { awLr          :: !Float
  , awBeta1       :: !Float
  , awBeta2       :: !Float
  , awEps         :: !Float
  , awWeightDecay :: !Float
  } deriving (Eq, Show)

data AdamWState = AdamWState
  { awStep :: !Int
  , awM    :: !VecF32
  , awV    :: !VecF32
  } deriving (Eq, Show)

defaultAdamWConfig :: AdamWConfig
defaultAdamWConfig = AdamWConfig
  { awLr          = 3e-3
  , awBeta1       = 0.9
  , awBeta2       = 0.99
  , awEps         = 1e-8
  , awWeightDecay = 0.01
  }

initAdamWState :: Int -> AdamWState
initAdamWState numParams
  | numParams < 0 = error "initAdamWState: negative numParams"
  | otherwise = AdamWState
      { awStep = 0
      , awM    = replicateF32 numParams 0.0
      , awV    = replicateF32 numParams 0.0
      }

-- | Pure AdamW parameter update backed by fused ARM64 NEON C kernel.
-- Returns (nextState, updatedParams) with zero mutation of inputs.
adamWStepF32 :: AdamWConfig -> AdamWState -> VecF32 -> VecF32 -> (AdamWState, VecF32)
adamWStepF32 cfg st params grads
  | n /= vecF32Len grads = error "adamWStepF32: params/grads length mismatch"
  | n /= vecF32Len (awM st) || n /= vecF32Len (awV st) =
      error "adamWStepF32: optimizer state length mismatch"
  | n == 0 = (st { awStep = awStep st + 1 }, fromListF32 [])
  | otherwise = unsafePerformIO $ do
      let nextStep = awStep st + 1
      pOutFp <- mallocForeignPtrArray n
      mOutFp <- mallocForeignPtrArray n
      vOutFp <- mallocForeignPtrArray n
      withVecF32Ptr params   $ \pp ->
        withVecF32Ptr grads  $ \pg ->
        withVecF32Ptr (awM st) $ \pm ->
        withVecF32Ptr (awV st) $ \pv ->
        withForeignPtr pOutFp  $ \ppo ->
        withForeignPtr mOutFp  $ \pmo ->
        withForeignPtr vOutFp  $ \pvo ->
          c_adamw_step_f32
            (castPtr pp) (castPtr pg) (castPtr pm) (castPtr pv)
            (castPtr ppo) (castPtr pmo) (castPtr pvo)
            (fromIntegral n)
            (CFloat (awLr cfg)) (CFloat (awBeta1 cfg)) (CFloat (awBeta2 cfg))
            (CFloat (awEps cfg)) (CFloat (awWeightDecay cfg))
            (fromIntegral nextStep)
      let nextState = AdamWState
            { awStep = nextStep
            , awM    = VecF32 mOutFp 0 n
            , awV    = VecF32 vOutFp 0 n
            }
      pure (nextState, VecF32 pOutFp 0 n)
  where
    n = vecF32Len params
