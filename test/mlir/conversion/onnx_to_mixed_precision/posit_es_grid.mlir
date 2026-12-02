// RUN: env MIXEDP_NODE_FORMATS="P4E0:w=p4e0,P4E2:w=p4e2,P4E3:w=p4e3,P16E1:w=p16e1,P32E2:w=p32e2,A4E2:a=p4e2,A4E0:a=p4e0,A16E1:a=p16e1" onnx-mlir-opt --convert-onnx-to-mixed-precision %s -split-input-file 2>&1 | FileCheck %s --implicit-check-not=warning
// RUN: env MIXEDP_NODE_FORMATS="P8E3:w=p8e3" onnx-mlir-opt --convert-onnx-to-mixed-precision %s -split-input-file 2>&1 | FileCheck %s --check-prefix=NOTNATIVE

// The posit (nbits, es) grid of the native posit runtime: 4-7 and 9 bits with
// es 0-3; 8, 10-16 and 32 bits with es 0-2. The same nbits with another es is
// another value set, so the same weights round differently. Expected values
// were produced by sw::universal::posit<N,ES> itself (float -> posit ->
// float), not by the pass: up to 8 bits the pass uses its rounding table
// (bit-exact with Universal), above it Universal's own conversion.

// Same weights, four es values of a 4-bit posit. p4e0: minpos 0.25, maxpos 4,
// 0.75 representable; p4e2: minpos 2^-8, maxpos 256, 0.75 -> 1; p4e3: maxpos
// 2^16 and 5 -> 16 (bit-string rounding, not nearest value).
func.func @p4e0(%arg0: tensor<1x2xf32>) -> tensor<1x2xf32> {
  %w = onnx.Constant dense<[[0.001, 0.75], [5.0, 3.0e38]]> : tensor<2x2xf32>
  %0 = "onnx.MatMul"(%arg0, %w) {onnx_node_name = "P4E0"} : (tensor<1x2xf32>, tensor<2x2xf32>) -> tensor<1x2xf32>
  return %0 : tensor<1x2xf32>
}
// CHECK-LABEL: func.func @p4e0
// CHECK: %[[W:[0-9]+]] = onnx.Constant dense<{{\[\[}}2.500000e-01, 7.500000e-01], [4.000000e+00, 4.000000e+00]]> : tensor<2x2xf32>
// CHECK: "onnx.MatMul"(%arg0, %[[W]])

// -----

func.func @p4e2(%arg0: tensor<1x2xf32>) -> tensor<1x2xf32> {
  %w = onnx.Constant dense<[[0.001, 0.75], [5.0, 3.0e38]]> : tensor<2x2xf32>
  %0 = "onnx.MatMul"(%arg0, %w) {onnx_node_name = "P4E2"} : (tensor<1x2xf32>, tensor<2x2xf32>) -> tensor<1x2xf32>
  return %0 : tensor<1x2xf32>
}
// CHECK-LABEL: func.func @p4e2
// CHECK: %[[W:[0-9]+]] = onnx.Constant dense<{{\[\[}}3.906250e-03, 1.000000e+00], [4.000000e+00, 2.560000e+02]]> : tensor<2x2xf32>
// CHECK: "onnx.MatMul"(%arg0, %[[W]])

// -----

func.func @p4e3(%arg0: tensor<1x2xf32>) -> tensor<1x2xf32> {
  %w = onnx.Constant dense<[[0.001, 0.75], [5.0, 3.0e38]]> : tensor<2x2xf32>
  %0 = "onnx.MatMul"(%arg0, %w) {onnx_node_name = "P4E3"} : (tensor<1x2xf32>, tensor<2x2xf32>) -> tensor<1x2xf32>
  return %0 : tensor<1x2xf32>
}
// CHECK-LABEL: func.func @p4e3
// CHECK: %[[W:[0-9]+]] = onnx.Constant dense<{{\[\[}}3.906250e-03, 1.000000e+00], [1.600000e+01, 6.553600e+04]]> : tensor<2x2xf32>
// CHECK: "onnx.MatMul"(%arg0, %[[W]])

// -----

// Wider than the table: Universal's conversion element by element. p16e1:
// 0.001 -> 0x3A830000, 0.3 -> 0x3E999800, +-maxpos = +-2^28.
func.func @p16e1(%arg0: tensor<1x2xf32>) -> tensor<1x2xf32> {
  %w = onnx.Constant dense<[[0.001, 0.3], [-1.0e9, 3.0e38]]> : tensor<2x2xf32>
  %0 = "onnx.MatMul"(%arg0, %w) {onnx_node_name = "P16E1"} : (tensor<1x2xf32>, tensor<2x2xf32>) -> tensor<1x2xf32>
  return %0 : tensor<1x2xf32>
}
// CHECK-LABEL: func.func @p16e1
// CHECK: %[[W:[0-9]+]] = onnx.Constant dense<{{\[\[}}9.99450683E-4, 0.299987793], [0xCD800000, 0x4D800000]]> : tensor<2x2xf32>
// CHECK: "onnx.MatMul"(%arg0, %[[W]])

// -----

// p32e2: 0.1 and -0.3 are kept, 1e-30 -> 0x0DA00000, maxpos = 2^120.
func.func @p32e2(%arg0: tensor<1x2xf32>) -> tensor<1x2xf32> {
  %w = onnx.Constant dense<[[0.1, -0.3], [1.0e-30, 3.0e38]]> : tensor<2x2xf32>
  %0 = "onnx.MatMul"(%arg0, %w) {onnx_node_name = "P32E2"} : (tensor<1x2xf32>, tensor<2x2xf32>) -> tensor<1x2xf32>
  return %0 : tensor<1x2xf32>
}
// CHECK-LABEL: func.func @p32e2
// CHECK: %[[W:[0-9]+]] = onnx.Constant dense<{{\[\[}}1.000000e-01, -3.000000e-01], [9.86076131E-31, 1.329228E+36]]> : tensor<2x2xf32>
// CHECK: "onnx.MatMul"(%arg0, %[[W]])

// -----

// Activations: up to 8 bits one posit.round_f32 with the format's own es
// (an inlined table after --convert-posit-to-krnl), so p4e0 and p4e2 are
// different ops; wider formats keep the posit.from_f32 / to_f32 pair of the
// posit runtime.
func.func @act_p4e2(%arg0: tensor<1x4xf32>) -> tensor<1x4xf32> {
  %0 = "onnx.Relu"(%arg0) {onnx_node_name = "A4E2"} : (tensor<1x4xf32>) -> tensor<1x4xf32>
  return %0 : tensor<1x4xf32>
}
// CHECK-LABEL: func.func @act_p4e2
// CHECK: posit.round_f32 %arg0 {es = 2 : i64, nbits = 4 : i64}
// CHECK: "onnx.Relu"
// CHECK: posit.round_f32 {{.*}} {es = 2 : i64, nbits = 4 : i64}

// -----

func.func @act_p4e0(%arg0: tensor<1x4xf32>) -> tensor<1x4xf32> {
  %0 = "onnx.Relu"(%arg0) {onnx_node_name = "A4E0"} : (tensor<1x4xf32>) -> tensor<1x4xf32>
  return %0 : tensor<1x4xf32>
}
// CHECK-LABEL: func.func @act_p4e0
// CHECK: posit.round_f32 %arg0 {es = 0 : i64, nbits = 4 : i64}

// -----

func.func @act_p16e1(%arg0: tensor<1x4xf32>) -> tensor<1x4xf32> {
  %0 = "onnx.Relu"(%arg0) {onnx_node_name = "A16E1"} : (tensor<1x4xf32>) -> tensor<1x4xf32>
  return %0 : tensor<1x4xf32>
}
// CHECK-LABEL: func.func @act_p16e1
// CHECK: posit.from_f32 %arg0 {qalign_key = {{[0-9]+}} : i64} : tensor<1x4xf32> -> tensor<1x4x!posit.type<16, 1>>
// CHECK: posit.to_f32
// CHECK-NOT: posit.round_f32

// -----

// Not a native format (8 bits have es 0-2): the weight is left as it is.
func.func @p8e3(%arg0: tensor<1x2xf32>) -> tensor<1x2xf32> {
  %w = onnx.Constant dense<[[0.001, 0.75], [5.0, 3.0e38]]> : tensor<2x2xf32>
  %0 = "onnx.MatMul"(%arg0, %w) {onnx_node_name = "P8E3"} : (tensor<1x2xf32>, tensor<2x2xf32>) -> tensor<1x2xf32>
  return %0 : tensor<1x2xf32>
}
// NOTNATIVE: warning: MIXEDP_NODE_FORMATS names 'P8E3' with an unsupported weight format; leaving weight untouched.
