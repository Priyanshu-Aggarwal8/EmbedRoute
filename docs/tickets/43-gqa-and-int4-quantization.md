# Ticket 43: Grouped-Query Attention (GQA) & INT4 Group-Wise Quantization (I4Packed)

Status: done

## Goal
Support asymmetric `num_kv_heads` (`GQA`) across `ModernBertConfig`, `ModernBertWeights`, CPU golden ops, and `attention_varlen.wgsl` / `attention_paged.wgsl`, plus `pack_i4_matrix_row_major` / `matmul_bias_i4.wgsl` (`WeightPrecision::I4Packed`, `EMBEDROUTE_PRECISION=i4`) with `8x` VRAM savings and differential parity.
