#include "../ConvertFpCastOpToLLVM.h"
#include "../TargetInfo.h"
#include "triton/Conversion/TritonGPUToLLVM/FMADotUtility.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"

using namespace mlir;
using namespace mlir::triton;
using namespace ::mlir::triton::gpu;

namespace {

struct DotIntrinsic {
  int vectorSize;
  Type outElemTy;
  StringRef intrinsicName;
  SmallVector<Value> additionalArgs;
  bool promoteOperandsToF32 = false;
  bool useFP16MixedFMA = false;
};

class AMDFMAVectorMultiplier : public FMAVectorMultiplier {
  ConversionPatternRewriter &rewriter;
  Location loc;
  DotIntrinsic intrinsic;

  DotIntrinsic chooseIntrinsic(DotOp op,
                               const mlir::triton::AMD::TargetInfo &targetInfo) {
    auto aOpTy = cast<RankedTensorType>(op.getA().getType());
    auto aElemTy = aOpTy.getElementType();
    auto bElemTy = aOpTy.getElementType();
    assert(aElemTy == bElemTy);
    auto dOpTy = cast<RankedTensorType>(op.getD().getType());
    auto dElemTy = dOpTy.getElementType();
    DotIntrinsic chosenOp;

    auto b = TritonLLVMOpBuilder(loc, rewriter);
    if ((aElemTy.isF16() || aElemTy.isBF16()) && dElemTy.isF32()) {
      // Navi 10 has mixed FP16/FP32 FMA but does not have FP16 V_DOT2.
      // Keep the FP16 source bits, and accumulate each product in FP32.
      // This is a scalar FMA, not a two-product dot or FP16 accumulation.
      if (aElemTy.isF16() && targetInfo.getArch() == "gfx1010") {
        chosenOp.vectorSize = 1;
        chosenOp.outElemTy = f32_ty;
        chosenOp.useFP16MixedFMA = true;
        return chosenOp;
      }

      // Preserve the v0.1 BF16 fallback, including direct conversion
      // without the matmul legalization pass.
      using amdgpu::ISAFamily;
      bool lacksDot2 =
          aElemTy.isBF16() &&
          (targetInfo.getISAFamily() == ISAFamily::RDNA1 ||
           targetInfo.getISAFamily() == ISAFamily::RDNA2);
      if (lacksDot2) {
        chosenOp.vectorSize = 1;
        chosenOp.outElemTy = f32_ty;
        chosenOp.intrinsicName = "llvm.fmuladd.f32";
        chosenOp.promoteOperandsToF32 = true;
        return chosenOp;
      }
      chosenOp.vectorSize = 2;
      chosenOp.outElemTy = f32_ty;
      chosenOp.intrinsicName =
          aElemTy.isF16() ? "llvm.amdgcn.fdot2" : "llvm.amdgcn.fdot2.f32.bf16";
      chosenOp.additionalArgs = {b.false_val()};
      return chosenOp;
    }
    if (aElemTy.isInteger(8) && dElemTy.isInteger(32)) {
      chosenOp.vectorSize = 4;
      chosenOp.outElemTy = i32_ty;
      chosenOp.intrinsicName = "llvm.amdgcn.sdot4";
      chosenOp.additionalArgs = {b.false_val()};
      return chosenOp;
    }
    // choose one of FMA intrinsics
    assert(aElemTy.isIntOrFloat() && !aElemTy.isIntOrIndex());
    assert(aElemTy == dElemTy);
    assert(cast<RankedTensorType>(op.getA().getType()).getElementType() ==
           dElemTy);
    chosenOp.vectorSize = 1;
    chosenOp.outElemTy = aElemTy;
    if (aElemTy.isF64())
      chosenOp.intrinsicName = "llvm.fmuladd.f64";
    if (aElemTy.isF32())
      chosenOp.intrinsicName = "llvm.fmuladd.f32";
    if (aElemTy.isF16())
      chosenOp.intrinsicName = "llvm.fmuladd.f16";
    chosenOp.additionalArgs = {};
    return chosenOp;
  }

  Value packOperand(ArrayRef<Value> scalarValues, int firstElemPos,
                    unsigned vectorSize) {
    if (vectorSize == 1)
      return scalarValues[firstElemPos];
    auto elemTy = scalarValues[firstElemPos].getType();
    auto vecTy = vec_ty(elemTy, vectorSize);
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    Value vec = b.undef(vecTy);
    Value zero = LLVM::ConstantOp::create(rewriter, loc, elemTy,
                                          rewriter.getZeroAttr(elemTy));
    for (int elem = 0; elem < vectorSize; ++elem) {
      int elemPos = firstElemPos + elem;
      Value scalar;
      if (elemPos < static_cast<int>(scalarValues.size())) {
        scalar = scalarValues[elemPos];
      } else {
        scalar = zero;
      }
      vec = b.insert_element(vecTy, vec, scalar, b.i32_val(elem));
    }
    if (elemTy.isInteger(8)) {
      assert(vectorSize == 4);
      vec = b.bitcast(vec, i32_ty);
    }
    return vec;
  }

  Value generateDotInstr(Value a, Value b, Value c) {
    if (intrinsic.useFP16MixedFMA) {
      assert(a.getType().isF16() && b.getType().isF16() &&
             c.getType().isF32());
      auto builder = TritonLLVMOpBuilder(loc, rewriter);
      // Present the exact low-half FP16 bit patterns in 32-bit VGPRs.
      // Do not numerically convert either operand to FP32. The source
      // modifiers select the low 16 bits of A/B and all 32 bits of C.
      Value aBits = builder.zext(i32_ty, builder.bitcast(i16_ty, a));
      Value bBits = builder.zext(i32_ty, builder.bitcast(i16_ty, b));
      SmallVector<Value, 3> args{aBits, bBits, c};
      auto *ctx = rewriter.getContext();
      auto mixed = LLVM::InlineAsmOp::create(
          rewriter, loc, f32_ty, args,
          "v_fma_mix_f32 $0, $1, $2, $3 "
          "op_sel:[0,0,0] op_sel_hi:[1,1,0]",
          "=v,v,v,v", /*has_side_effects=*/false,
          /*is_align_stack=*/false, LLVM::TailCallKind::None,
          LLVM::AsmDialectAttr::get(ctx, LLVM::AsmDialect::AD_ATT),
          /*operand_attrs=*/ArrayAttr::get(ctx, {}));
      return mixed.getRes();
    }
    if (intrinsic.promoteOperandsToF32) {
      auto builder = TritonLLVMOpBuilder(loc, rewriter);
      auto promote = [&](Value v) -> Value {
        if (v.getType().isBF16())
          return mlir::triton::AMD::convertBf16ToFp32(loc, rewriter, v);
        return builder.fpext(f32_ty, v);
      };
      a = promote(a);
      b = promote(b);
    }
    SmallVector<Value> args{a, b, c};
    args.append(intrinsic.additionalArgs.begin(),
                intrinsic.additionalArgs.end());
    SmallVector<Type> argTypes;
    for (auto arg : args)
      argTypes.push_back(arg.getType());
    auto d = LLVM::createLLVMIntrinsicCallOp(
        rewriter, loc, intrinsic.intrinsicName, intrinsic.outElemTy, args);
    return d.getResult(0);
  }

public:
  AMDFMAVectorMultiplier(ConversionPatternRewriter &rewriter, DotOp op,
                         const mlir::triton::AMD::TargetInfo &targetInfo)
      : rewriter(rewriter), loc(op.getLoc()),
        intrinsic(chooseIntrinsic(op, targetInfo)) {}

  Value multiplyVectors(ArrayRef<Value> a, ArrayRef<Value> b,
                        Value c) override {
    auto kSize = a.size();
    assert(b.size() == kSize);
    Value accum = c;
    for (int k = 0; k < kSize; k += intrinsic.vectorSize) {
      auto aOp = packOperand(a, k, intrinsic.vectorSize);
      auto bOp = packOperand(b, k, intrinsic.vectorSize);
      accum = generateDotInstr(aOp, bOp, accum);
    }
    return accum;
  }
};

} // namespace

namespace mlir::triton::AMD {

LogicalResult convertAMDFMADot(DotOp op, DotOp::Adaptor adaptor,
                               const LLVMTypeConverter *typeConverter,
                               ConversionPatternRewriter &rewriter,
                               const TargetInfo &targetInfo) {
  AMDFMAVectorMultiplier multiplier(rewriter, op, targetInfo);
  return parametricConvertFMADot(op, adaptor, typeConverter, rewriter,
                                 multiplier);
}
} // namespace mlir::triton::AMD
