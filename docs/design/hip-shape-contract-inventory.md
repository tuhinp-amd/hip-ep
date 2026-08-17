<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# HIP shape contract inventory

This leaf ledger is the reviewed classification for every HIP DPS operation.
Contract meanings, implementation policy, and authoring guidance live in
[hip-shape-inference.md](hip-shape-inference.md).

| HIP control op | Classification | Destination/result policy |
|---|---|---|
| `if` | `control_flow_dps` | Each tensor result is tied to the matching `o_init`; memref mode writes branch results through those destinations |

| HIP op | Contract | Shape rule / payload policy | Status |
|---|---|---|---|
| `abs` | `same_shape` | Result shape equals `input` | shared named-source base |
| `add` | `broadcast` | NumPy right-aligned broadcast over declared inputs | shared |
| `and` | `broadcast` | NumPy right-aligned broadcast over declared inputs | shared |
| `bias_gelu` | `same_shape` | Result shape equals `data` | shared named-source base |
| `cast` | `same_shape` | Result shape equals `input` | shared named-source base |
| `causal_conv_with_state` | `semantic` | Runtime-supported 1D: output=input; state `[B,C,weight.K-1]` | shared infer/reify/verifier |
| `ceil` | `same_shape` | Result shape equals `input` | shared named-source base |
| `compress` | `payload` | Selected count comes from condition payload; outs/reify policy | audited payload policy |
| `conv` | `semantic` | N from input, C from weights, ONNX spatial convolution formula | shared infer/reify/verifier |
| `conv_transpose` | `semantic` | N from input, C=weights[1]*group, ONNX transpose formula | shared |
| `cos` | `same_shape` | Result shape equals `input` | shared named-source base |
| `cumsum` | `same_shape` | Result shape equals `x` | shared named-source base |
| `div` | `broadcast` | NumPy right-aligned broadcast over declared inputs | shared |
| `equal` | `broadcast` | NumPy right-aligned broadcast over declared inputs | shared |
| `exp` | `same_shape` | Result shape equals `input` | shared named-source base |
| `expand` | `payload` | Target shape tensor; constant fold or synchronized readback | audited payload policy |
| `fast_gelu` | `same_shape` | Result shape equals `input` | shared named-source base |
| `gather` | `semantic` | data prefix + indices shape + data suffix | shared infer/reify/verifier |
| `gather_block_quantized` | `semantic` | Gather over logical data; byte-packed int4 doubles the surviving quantize-axis extent | shared infer/reify/verifier |
| `gather_elements` | `same_shape` | Result shape equals `indices` | shared named-source base |
| `gather_nd` | `semantic` | data batch prefix + indices outer dims + data tail | shared infer/reify/verifier; dynamic tuple width uses outs fallback |
| `gelu` | `same_shape` | Result shape equals `input` | shared named-source base |
| `gemm` | `semantic` | Transpose-aware M/N from A/B; C validates only | shared |
| `global_pool` | `semantic` | N/C from input; every spatial result extent is 1 | shared infer/reify/verifier |
| `gqa` | `semantic` | Output follows query; present BNSH capacity is `max(matching past dim 2, total_seq_len)` (or logical length alone without past); optional QK stays `[B,H,Sq,logical Skv]` | shared converter extent utility + payload fallback + partial static verifier |
| `hipdnn_graph` | `outs_authoritative` | Outlined hipDNN graph owns output metadata | audited outs-authoritative |
| `layer_norm` | `semantic` | Y=input shape; Mean/InvStdDev=keepdims reduction at axis | shared |
| `leaky_relu` | `same_shape` | Result shape equals `x` | shared named-source base |
| `less` | `broadcast` | NumPy right-aligned broadcast over declared inputs | shared |
| `linear_attention` | `semantic` | Output `[B,T,max(Hq,Hkv)*Dv]`; state `[B,Hkv,Dk,Dv]` | shared infer/reify/verifier |
| `log` | `same_shape` | Result shape equals `input` | shared named-source base |
| `matmul` | `semantic` | Broadcasted batch + M from A + N from B | shared |
| `matmul_nbits` | `semantic` | A leading dims plus static N attribute | shared infer/reify/verifier |
| `max` | `broadcast` | NumPy right-aligned broadcast over declared inputs | shared |
| `min` | `broadcast` | NumPy right-aligned broadcast over declared inputs | shared |
| `miopen.add` | `broadcast` | NumPy right-aligned broadcast over declared inputs | shared |
| `miopen.softmax` | `same_shape` | Result shape equals `input` | shared named-source base |
| `mod` | `broadcast` | NumPy right-aligned broadcast over declared inputs | shared |
| `mul` | `broadcast` | NumPy right-aligned broadcast over declared inputs | shared |
| `multi_head_attention` | `semantic` | Default runtime: separate rank-3 fp16 Q/K/V; output exactly query shape; no optional inputs/outputs | shared infer/reify/verifier; GQA forms routed before default |
| `neg` | `same_shape` | Result shape equals `input` | shared named-source base |
| `nonzero` | `payload` | Capacity from input numel; true count produced at runtime | audited payload policy |
| `not` | `same_shape` | Result shape equals `input` | shared named-source base |
| `one_hot` | `payload` | Inserted axis extent comes from depth payload readback | audited payload policy |
| `or` | `broadcast` | NumPy right-aligned broadcast over declared inputs | shared |
| `pad` | `payload` | Dense carrier pads use exact affine input extents; runtime pads use synchronized converter readback and outs reify | affine refinement complete |
| `pool` | `semantic` | N/C from input plus ONNX pooling spatial formula; optional indices match values | shared infer/reify/verifier |
| `qmoe` | `same_shape` | Result shape equals `input` | shared named-source base |
| `range` | `payload` | Length depends on start/limit/delta payload values | audited payload policy |
| `reciprocal` | `same_shape` | Result shape equals `input` | shared named-source base |
| `reduce_l2` | `reduction` | ONNX axes/keepdims/noop reduction shape | shared |
| `reduce_max` | `reduction` | ONNX axes/keepdims/noop reduction shape | shared |
| `reduce_mean` | `reduction` | ONNX axes/keepdims/noop reduction shape | shared |
| `reduce_min` | `reduction` | ONNX axes/keepdims/noop reduction shape | shared |
| `reduce_prod` | `reduction` | ONNX axes/keepdims/noop reduction shape | shared |
| `reduce_sum` | `reduction` | ONNX axes/keepdims/noop reduction shape | shared |
| `resize` | `semantic` | N/C from input; static spatial extents from imported output template because sizes/scales are not carried | shared infer/reify/verifier |
| `rms_norm` | `same_shape` | Result shape equals `input` | shared named-source base |
| `rope` | `same_shape` | Result shape equals `input` | shared named-source base |
| `scatter_elements` | `same_shape` | Result shape equals `data` | shared named-source base |
| `scatter_nd` | `same_shape` | Result shape equals `data` | shared named-source base |
| `sigmoid` | `same_shape` | Result shape equals `input` | shared named-source base |
| `sign` | `same_shape` | Result shape equals `input` | shared named-source base |
| `silu` | `same_shape` | Result shape equals `input` | shared named-source base |
| `sin` | `same_shape` | Result shape equals `input` | shared named-source base |
| `size` | `semantic` | Rank-zero scalar result | shared infer/converter/verifier |
| `skip_rms_norm` | `semantic` | Output and optional residual equal input; training stats unsupported | shared infer/reify/verifier |
| `slice` | `payload` | Constant controls use exact static/SSA normalization; runtime i32/i64 controls use one grouped readback and exact extents | complete; exact grouped control readback |
| `softplus` | `same_shape` | Result shape equals `input` | shared named-source base |
| `sqrt` | `same_shape` | Result shape equals `input` | shared named-source base |
| `sub` | `broadcast` | NumPy right-aligned broadcast over declared inputs | shared |
| `tanh` | `same_shape` | Result shape equals `input` | shared named-source base |
| `tile` | `payload` | Each extent=inputDim*repeats payload | refinement complete; shared constant rule + one bulk runtime readback |
| `top_k` | `payload` | Selected axis extent comes from K payload | audited payload policy |
| `transpose` | `semantic` | output[i] = input[perm[i]] | shared infer/reify/verifier |
| `where` | `broadcast` | NumPy right-aligned broadcast over declared inputs | shared |
