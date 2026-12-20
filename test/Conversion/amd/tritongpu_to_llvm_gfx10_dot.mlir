// RUN: triton-opt %s --allocate-shared-memory --convert-triton-amdgpu-to-llvm=gfx-arch=gfx1010 --convert-builtin-func-to-llvm | FileCheck %s --check-prefix=NAVI10 --implicit-check-not=llvm.amdgcn.fdot2
// RUN: triton-opt %s --allocate-shared-memory --convert-triton-amdgpu-to-llvm=gfx-arch=gfx1030 --convert-builtin-func-to-llvm | FileCheck %s --check-prefix=NAVI21 --implicit-check-not=llvm.amdgcn.fdot2.f32.bf16 --implicit-check-not=llvm.amdgcn.fdot2.bf16.bf16 --implicit-check-not=v_fma_mix_f32
// RUN: triton-opt %s --allocate-shared-memory --convert-triton-amdgpu-to-llvm=gfx-arch=gfx1100 --convert-builtin-func-to-llvm | FileCheck %s --check-prefix=GFX11 --implicit-check-not=v_fma_mix_f32

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#vec = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // NAVI10-LABEL: @mixed_fp16_dot
  // NAVI10-NOT: llvm.fpext
  // NAVI10-NOT: llvm.call_intrinsic "llvm.fmuladd.f32"
  // NAVI10: llvm.inline_asm {{.*}} "v_fma_mix_f32 $0, $1, $2, $3 op_sel:[0,0,0] op_sel_hi:[1,1,0]", "=v,v,v,v"
  // NAVI10-NOT: llvm.fpext
  // NAVI10-NOT: llvm.call_intrinsic "llvm.fmuladd.f32"
  // NAVI21-LABEL: @mixed_fp16_dot
  // NAVI21: llvm.call_intrinsic "llvm.amdgcn.fdot2"
  // GFX11-LABEL: @mixed_fp16_dot
  // GFX11: llvm.call_intrinsic "llvm.amdgcn.fdot2"
  tt.func private @mixed_fp16_dot(
      %a: tensor<16x16xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
      %b: tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
      %c: tensor<16x16xf32, #blocked>) -> tensor<16x16xf32, #blocked> {
    %d = tt.dot %a, %b, %c, inputPrecision = ieee : tensor<16x16xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<16x16xf32, #blocked>
    tt.return %d : tensor<16x16xf32, #blocked>
  }

  // NAVI10-LABEL: @mixed_bf16_dot
  // NAVI10-NOT: v_fma_mix_f32
  // NAVI10: llvm.call_intrinsic "llvm.fmuladd.f32"
  // NAVI10-NOT: v_fma_mix_f32
  // NAVI21-LABEL: @mixed_bf16_dot
  // NAVI21: llvm.call_intrinsic "llvm.fmuladd.f32"
  tt.func private @mixed_bf16_dot(
      %a: tensor<16x16xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
      %b: tensor<16x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
      %c: tensor<16x16xf32, #blocked>) -> tensor<16x16xf32, #blocked> {
    %d = tt.dot %a, %b, %c, inputPrecision = ieee : tensor<16x16xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<16x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<16x16xf32, #blocked>
    tt.return %d : tensor<16x16xf32, #blocked>
  }

  // NAVI10-LABEL: @fp32_dot
  // NAVI10-NOT: v_fma_mix_f32
  // NAVI10: llvm.call_intrinsic "llvm.fmuladd.f32"
  // NAVI10-NOT: v_fma_mix_f32
  tt.func private @fp32_dot(
      %a: tensor<16x16xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
      %b: tensor<16x16xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
      %c: tensor<16x16xf32, #blocked>) -> tensor<16x16xf32, #blocked> {
    %d = tt.dot %a, %b, %c, inputPrecision = ieee : tensor<16x16xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<16x16xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<16x16xf32, #blocked>
    tt.return %d : tensor<16x16xf32, #blocked>
  }

  // NAVI10-LABEL: @bf16_mulf
  // NAVI10: llvm.fmul {{.*}} : f32
  // NAVI21-LABEL: @bf16_mulf
  // NAVI21: llvm.fmul {{.*}} : f32
  // GFX11-LABEL: @bf16_mulf
  // GFX11: llvm.call_intrinsic "llvm.amdgcn.fdot2.bf16.bf16"
  tt.func private @bf16_mulf(%a: tensor<64xbf16, #vec>, %b: tensor<64xbf16, #vec>) -> tensor<64xbf16, #vec> {
    %d = arith.mulf %a, %b : tensor<64xbf16, #vec>
    tt.return %d : tensor<64xbf16, #vec>
  }
}
