// RUN: triton-opt %s --tritonamdgpu-accelerate-matmul="gfx-arch=gfx1010" | FileCheck %s --check-prefix=NAVI10
// RUN: sed 's/hip:gfx1010/hip:gfx1030/g' %s | triton-opt - --tritonamdgpu-accelerate-matmul="gfx-arch=gfx1030" | FileCheck %s --check-prefix=NAVI21

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "hip:gfx1010"} {
  // NAVI10-LABEL: @mixed_fp16_dot
  // NAVI10-NOT: tt.fp_to_fp
  // NAVI10: tt.dot {{.*}} : tensor<16x16xf16, {{.*}}> * tensor<16x16xf16, {{.*}}> -> tensor<16x16xf32, {{.*}}>
  // NAVI10-NOT: tt.fp_to_fp
  // NAVI21-LABEL: @mixed_fp16_dot
  // NAVI21-NOT: tt.fp_to_fp
  // NAVI21: tt.dot {{.*}} : tensor<16x16xf16, {{.*}}> * tensor<16x16xf16, {{.*}}> -> tensor<16x16xf32, {{.*}}>
  tt.func private @mixed_fp16_dot(
      %a: tensor<16x16xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
      %b: tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
      %c: tensor<16x16xf32, #blocked>) -> tensor<16x16xf32, #blocked> {
    %d = tt.dot %a, %b, %c, inputPrecision = ieee : tensor<16x16xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<16x16xf32, #blocked>
    tt.return %d : tensor<16x16xf32, #blocked>
  }

  // NAVI10-LABEL: @mixed_bf16_dot
  // NAVI10: tt.fp_to_fp
  // NAVI10: tt.fp_to_fp
  // NAVI10: tt.dot {{.*}} : tensor<16x16xf32, {{.*}}> * tensor<16x16xf32, {{.*}}> -> tensor<16x16xf32, {{.*}}>
  // NAVI21-LABEL: @mixed_bf16_dot
  // NAVI21: tt.fp_to_fp
  // NAVI21: tt.fp_to_fp
  // NAVI21: tt.dot {{.*}} : tensor<16x16xf32, {{.*}}> * tensor<16x16xf32, {{.*}}> -> tensor<16x16xf32, {{.*}}>
  tt.func private @mixed_bf16_dot(
      %a: tensor<16x16xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
      %b: tensor<16x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
      %c: tensor<16x16xf32, #blocked>) -> tensor<16x16xf32, #blocked> {
    %d = tt.dot %a, %b, %c, inputPrecision = ieee : tensor<16x16xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<16x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<16x16xf32, #blocked>
    tt.return %d : tensor<16x16xf32, #blocked>
  }
}
