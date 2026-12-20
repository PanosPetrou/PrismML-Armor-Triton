#include <algorithm>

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
  bool useFP16Packed32 = false;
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
      // Experimental gfx1010: accumulate pairs of K terms in two packed
      // FP16 lanes. Merge into the FP32 accumulator every <=32 terms.
      // This deliberately changes the numerical contract of FP16 dot.
      if (aElemTy.isF16() && targetInfo.getArch() == "gfx1010") {
        chosenOp.vectorSize = 2;
        chosenOp.outElemTy = f32_ty;
        chosenOp.useFP16Packed32 = true;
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

  Value multiplyPacked32(ArrayRef<Value> a, ArrayRef<Value> b, Value c) {
    auto builder = TritonLLVMOpBuilder(loc, rewriter);
    auto *ctx = rewriter.getContext();
    assert(a.size() == b.size() && !a.empty() && c.getType().isF32());
    assert(a.front().getType().isF16() && b.front().getType().isF16());
    auto pairTy = vec_ty(a.front().getType(), 2);
    Value accum = c;
    // Each lane accumulates 16 terms at most; together 32 K terms.
    // packOperand zero-pads an odd trailing pair. Never truncate C.
    for (unsigned base = 0; base < a.size(); base += 32) {
      Value packed = builder.i32_val(0);
      unsigned end = std::min<unsigned>(base + 32, a.size());
      for (unsigned k = base; k < end; k += 2) {
        Value ap = builder.bitcast(i32_ty, packOperand(a, k, 2));
        Value bp = builder.bitcast(i32_ty, packOperand(b, k, 2));
        SmallVector<Value, 3> args{ap, bp, packed};
        auto fma = LLVM::InlineAsmOp::create(
            rewriter, loc, i32_ty, args,
            "v_pk_fma_f16 $0, $1, $2, $3 "
            "op_sel:[0,0,0] op_sel_hi:[1,1,1]",
            "=v,v,v,v", /*has_side_effects=*/false,
            /*is_align_stack=*/false, LLVM::TailCallKind::None,
            LLVM::AsmDialectAttr::get(ctx, LLVM::AsmDialect::AD_ATT),
            /*operand_attrs=*/ArrayAttr::get(ctx, {}));
        packed = fma.getRes();
      }
      Value pair = builder.bitcast(pairTy, packed);
      Value lo = builder.fpext(
          f32_ty, builder.extract_element(a.front().getType(), pair,
                                         builder.i32_val(0)));
      Value hi = builder.fpext(
          f32_ty, builder.extract_element(a.front().getType(), pair,
                                         builder.i32_val(1)));
      Value partial = builder.fadd(lo, hi);
      accum = builder.fadd(accum, partial);
    }
    return accum;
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
    if (intrinsic.useFP16Packed32)
      return multiplyPacked32(a, b, c);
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
