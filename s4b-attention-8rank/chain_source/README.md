# Attention → WoB 源码索引

此目录保存 S4b 实际重放所用的链路实现，入口是 [MQALayer.forward](sglang/srt/models/deepseek_v4.py)。边界从已经准备好的 BF16 `x`、位置、批次信息与层状态开始，包含 WoA 与 WoB 的投影调用，到 WoB 输出及该层持久状态更新结束。

| 阶段 | 从这里开始改 |
| --- | --- |
| Q/KV 投影、Norm、RoPE 与准备调度 | [模型实现](sglang/srt/models/deepseek_v4.py)的 `_forward_prepare*` 与 `forward`，[HCU 路径](sglang/srt/models/deepseek_common/amd/deepseek_v4_hip.py)，[QK Norm/RoPE](sglang/kernels/ops/attention/dsv4/elementwise.py) |
| 压缩器、Indexer、候选集、打分与 TopK | [DS4.1 压缩器与 Indexer](sglang/srt/layers/attention/dsv4/dsv41_sparse.py)的 `DeepseekV41Compressor`、`DeepseekV41Indexer`，以及 [v41_indexer/](sglang/srt/layers/attention/dsv4/v41_indexer/) 中的打分与 TopK |
| KV 布局、取页、广播、CP gather 与等待 | [CP 缓存](sglang/srt/mem_cache/cp_cache_layer_split/)、[KV pool](sglang/srt/mem_cache/deepseek_v4_memory_pool.py)、[CP interleave](sglang/srt/layers/cp/interleave.py) |
| SWA/CSA 工作区、稀疏 attention 的输入组装与分派 | [backend](sglang/srt/layers/attention/deepseek_v4_backend.py)、[HCU radix backend](sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py)、[sparse_prefill_utils.py](sglang/srt/layers/attention/dsv4/sparse_prefill_utils.py) |
| FlashMLA 内核与调度 | [生产封装](plugins/)、[C ABI](../../api/launch.cu)、[gfx936 内核](../../kernels/gfx93/prefill/sparse/phase1.cuh) |
| inverse RoPE、WoA 与 WoB | [模型投影](sglang/srt/models/deepseek_v4.py)中 `forward` 尾部和 `_project_wo_b`，[Linear 层](sglang/srt/layers/linear.py)、[INT8 量化与投影](sglang/srt/layers/quantization/w8a8_int8.py)、[INT8 GEMM 分派](sglang/kernels/ops/gemm/dsv41_int8.py)、[WoA 辅助路径](sglang/kernels/ops/gemm/dsv4_wo_a.py) |
| 线上保留的路径变换 | [导入入口](overlay/subchain_entry.py)、[R14 attention 变换](overlay/r14_attention_live_entry.py)、[overlay/](overlay/) 中的分阶段源码与配置 |

## 修改和重放

直接修改对应文件，然后按[八卡重放说明](../README.md)运行。启动时将本目录中 [manifest.json](manifest.json) 登记的源码覆盖到私有的运行目录。模型和 backend 保留原 Python 模块名，已有快照仍可按原类型反序列化。每个 rank 的结果会记录本次使用的源码摘要、修改文件和实际加载的链路模块。新增 Python 或 JIT 文件时，在清单中登记相对路径。

部分保留优化由导入变换应用。如果修改了变换定位的语句，也需要修改 `overlay/` 中对应的定位逻辑。重放在导入时遇到无法匹配的变换会报错。

FlashMLA 内核改动使用根目录 `build.sh` 编译。重放默认使用生成的 `build/libflashmla_hcu.so`，也可用 `--flashmla-library` 指定另一个本地构建。DG-THREE 历史打分的 HIP 源码位于 [native/dg_hist_score/](native/dg_hist_score/)，可在 Hygon DTK 下编译并重放：

```bash
mkdir -p build
"${AICC:-/opt/dtk/bin/aicc}" -std=c++17 -O3 --offload-arch=gfx936 \
  -fPIC -shared -fvisibility=hidden \
  s4b-attention-8rank/chain_source/native/dg_hist_score/score.hip -o build/score.so
bash s4b-attention-8rank/run_case.sh "$REPLAY_BUNDLE" \
  --case length-130000-v6/layer2 --indexer-score-library build/score.so \
  --output indexer-130k
```

数据包继续提供真实张量、原生 `.so`、快照兼容的通用框架文件和控制文件。RCCL、LightOp、hipBLAS(Lt) 等库保留原调用接口。`sglang/` 下的源文件从交付包的冻结 SGLang 复本导出。原始版权头和 [SGLang Apache 2.0 许可证](LICENSE-SGLang.txt)随源码保留。保留优化的源码和其原许可证见 `overlay/`。
