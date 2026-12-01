sudo nvpmodel -q

# do_bench1.py 统计算子

单算子的有效带宽利用率由torch.compile的约71%提升至约92%，单算子加速约 1.30×
#USE_TORCH_COMPILE=1 python do_bench1.py


# 统计核函数
# 1. 严格采集 @torch.compile 版本（跳过前 15 次预热，采样 20 次稳态）
sudo env "USE_TORCH_COMPILE=1" "PATH=$PATH" "LD_LIBRARY_PATH=$LD_LIBRARY_PATH" "CPATH=$CPATH" "TRITON_PTXAS_PATH=$TRITON_PTXAS_PATH" \
  ncu --kernel-name "regex:triton_red_fused.*" \
      --launch-skip 15 \
      --launch-count 20 \
      --cache-control all \
      --clock-control none \
      --metrics lts__t_bytes.sum,gpu__time_duration.sum \
      python do_bench.py

# 2. 严格采集手写 Triton 版本（跳过前 15 次预热，采样 20 次稳态，参数完全一致）
sudo env "USE_TORCH_COMPILE=0" "PATH=$PATH" "LD_LIBRARY_PATH=$LD_LIBRARY_PATH" "CPATH=$CPATH" "TRITON_PTXAS_PATH=$TRITON_PTXAS_PATH" \
  ncu --kernel-name "regex:_fused_add_rmsnorm_kernel.*" \
      --launch-skip 15 \
      --launch-count 20 \
      --cache-control all \
      --clock-control none \
      --metrics lts__t_bytes.sum,gpu__time_duration.sum \
      python do_bench.py

#  Add+RMSNorm 流量 67.20 MB vs 84.7 MB（减少 21%，达到理论下限），耗时 ~364 µs vs ~460 µs（提速约 1.27×），有效带宽利用率 ~90% vs ~71%。


算子	              有效带宽	             利用率（峰值 204.8 GB/s）
Add+RMSNorm	   67.1MB / ~550µs ≈ 122 GB/s	      ~60%        使用triton  90.96%
SiluAndMul	   151MB  / ~935µs ≈ 162 GB/s	      ~79%
经验法则：利用率 <70% 且耗时占比 >10% 才值得手写；>85% 的 kernel 重写通常只能换来 guard 开销的消除（几 µs）。

add_rms_forward 这个算子 → 编译后变成 triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_0 这个核函数。
SiluAndMul.forward 这个算子 → 编译后变成 triton_poi_fused_mul_silu_split_0 这个核函数
memory-bound、无跨行依赖、逐元素或行内归约 的算子可以使用Triton 而不是所有挂@torch.compile的算子