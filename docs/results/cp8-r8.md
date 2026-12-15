# FlashMLA 八卡 Attention 第八轮优化

分支 `opt/cp8-fusion-r8` 从 `origin/opt/cp8-fusion-r7` 的 `f5d1fdfa2e0619eeda96a115349d4e601435bdb8` 开始。运行目录为 `FlashMLA-HCU/build/8rank-baseline/source`。对照是 `CP8_VARIANT=r7final` 对应的 [R7 配方](../../experiments/cp8_fusion/r7/recipe.sh)，原始对照为 `2bfb081f1e461320a2ea4d317ddbff15bf2ccd7d`。所有测试沿用冻结的原始库与抽取的运行环境。详细过程、未采纳的代码和原始作业号见 [实验日志](cp8-r8-log.md)。

## 计时边界

每个请求回放最后一个 prefill 分块的一个 Attention 模块。从 hidden states 到 WoB，包含本模块内的 KV 写回、压缩、Indexer、跨卡通信、同步、主机发射与设备执行。快照载入和参考结果比较在计时区间外。权重、输入和缓存状态每轮重新载入。结果只适用于这些快照，不能据此给出完整 DeepSeek V4.1 的 TTFT、吞吐或跨层收益。

- N 是原请求到本次快照为止的总 token 数，含历史前缀。T 是当前分块在本卡执行的行数，含必要补齐。N 控制历史 KV 范围，T 决定投影行数。例如 524288 的 L2 每卡计算 4096 行，历史压缩宽度为 262144。262147 的 L2 是 T=8 的短尾，每卡 3 行有效、5 行补齐。不能用 N 除以八来推断 T。
- 16 个请求长度各取 L0 SWA、L2 CSA Full、L3 CSA Reuse、L24 CSA Reindexer。真实行共 852366，补齐行共 514，均按每例八卡合计一次。长 Full 在实验前固定为 L2 的 130000、131072、260000、262144、524288。另列包括 262147 尾块的全部 N≥130000 和完整 L2，避免仅列有利形状。
- 每组八个分片，每片同一独占节点八张卡依次测两个版本，逐轮交替 AB 和 BA。首例预热 20 次，其余 5 次，每例每版正式 9 次。一次取八卡 GPU event 最大值，每例取九次中位数，各例求和。降幅为 1 减去两版耗时和的比值。墙钟独立统计。各实验组用各自配对对照。所有慢例均保留。
- 主指标两侧都只在换例时清分配器缓存。另有 R7 与原始版本两组对照，双方均逐轮清空闲缓存。保留缓存允许复用空闲显存，不能跨次复用真实数据。

## 五个主要环节

下图标出计算依赖。实线表示数据，虚线表示事件或等待。每次分支判断取决于当前运行模式、形状、布局和 dtype。图内的局部图与联合原生发射仍跨多个 kernel。

```mermaid
flowchart LR
  X["BF16 hidden · T × 5120"] --> A["① WqA 与 KV 投影"]
  A --> R["Q 1280 · RMSNorm 与 INT8 量化"]
  A --> K["KV 512 · 归一化与旋转 · SWA 写入"]
  R --> B["② WqB · BF16 舍入 · RoPE"]
  R --> I["Index Q 与头权重"]
  X --> I
  X --> C["压缩与 CP 交换"]
  C --> S["FP4 Key · BF16 Score · 精确 Top-K"]
  I --> S
  C --> G["压缩 KV 广播"]
  K --> W["SWA 广播"]
  S --> P["逻辑列号与物理页映射"]
  P --> D["KV 收集与解量化"]
  G -.-> D
  W -.-> D
  B --> H["③ 稀疏 Attention"]
  D --> H
  H --> F["逆 RoPE 与 8 组 INT8 量化"]
  F --> O["④ WoA · BF16 中间结果"]
  O --> Q["8192 列按行重量化"]
  Q --> V["⑤ WoB · BF16 hidden"]
```

SWA 只读局部窗口，跳过压缩和 Indexer。Full 生产当前层压缩状态及 Top-K，Reuse 使用已有历史及选择结果，Reindexer 在已有候选块上重新选择。各条路径仍按输入元数据和层配置保留相应的广播、重映射及缓存副作用。

### 各段实现和边界

|环节|T 为 1 至 16 的专用路径|大行与通用路径|
|---|---|---|
|① WqA、KV、RMSNorm、Quant|[手写 HIP](../../experiments/cp8_fusion/r8/front.hip) 动态绑定输入、INT8 权重和尺度。一次局部图发射包括行量化、联合 5120→1792 投影、拆分及 Lightop 的 `rms_norm_dynamic_per_token_quant_sglang`。非 CP 写缓存路径保留所需的原始拼接。|沿用 R7 手写 HIP 行量化。SGLang 的 `triton_scaled_mm` 优先调用 `torch.ops.lmslim.lightop_channel_int8_mm`，转到 Lightop `gemm_w8a8_smooth` 和汇编 GEMM，能力检查不通过时走 Triton。Q 部分用 [Lightop 原算子与可复用缓冲](../../s4b-attention-8rank/python/cp8_r8_rms.py)。|
|② WqB 与 RoPE|[局部 HIP Graph](../../s4b-attention-8rank/python/cp8_r8_graph.py) 的后半段使用手写 HIP 1280→32768，按 BF16 舍入后旋转每头尾部 64 维。需要时同次提交 1280→4096 Index Q，复用 Q 的 INT8 和尺度。|[手写 Triton expand](../../s4b-attention-8rank/python/cp8_query.py) 融合 GEMM、缩放与 RoPE。候选 C 在 T≥3072 且布局满足条件时改用 [hipBLASLt 缩放 GEMM 加独立 Triton RoPE](../../s4b-attention-8rank/python/cp8_r8_lt.py)。T≥1026 时符合要求的主 Q 在副流提前发射。|
|③ Attention、逆 RoPE、Quant|原生稀疏 Attention，保留原窗口、掩码、Softmax、sink 和值累加规则。L24 在单请求且已有候选块时调用 [Lightop 原生准备、分页打分、ragged Top-K 和写回](../../s4b-attention-8rank/python/cp8_r8_sparse.py)。逆 RoPE、分组量化由原打包路径承担。|[gfx93 FlashMLA 手写 HIP 模板](../../kernels/gfx93/prefill/sparse/phase1.cuh) 在符合条件的 128 或 640 槽位路径使用 [R7 融合末端](../../s4b-attention-8rank/python/cp8_r4.py)。逆 RoPE 后按每组 4096 列产出 INT8 和尺度。640 槽位可改用 wave 投票和前缀计数确定同桶内次序。|
|④ WoA 与 Requant|[手写 HIP](../../experiments/cp8_fusion/r8/joint.hip) 分 8 组做 4096→1024，保留 BF16 结果，再对整行 8192 列求尺度并重量化。|[手写 Triton grouped_mm](../../s4b-attention-8rank/python/cp8_fusion.py) 仍执行 8 个组。T≥1024 用 Triton `requant_bf16`，中等行数走逐行量化入口。缓存已编译的调用参数与工作区。|
|⑤ WoB|[联合原生入口](../../s4b-attention-8rank/python/cp8_r8_joint.py) 把④及手写 HIP 8192→5120 一起提交。只在 `attn_tp_size==1` 且权重、布局和尺度符合要求时启用。|保留原通道缩放 INT8 GEMM 分发，输出 BF16。TP 及延迟归约按原调用契约处理。|

局部图每次重新绑定描述符。记录的常驻对象为图、工作区和编译结果。只有本次 forward 已经计算好的中间量可传给消费者。联合提交没有删除 RMSNorm 的 BF16 输出或 WoA 到 WoB 间整行尺度归约。Attention 到 WoA 已有的融合也不能重复计入 R8 相对 R7 的收益。

### Score 到精确 Top-K

[分发与校验](../../s4b-attention-8rank/python/cp8_r8_bands.py) 先验证单请求、张量布局、长度、范围与已有分带计划。对符合条件的大行输入，合并带后一次提交选择和状态回读。长序列对所有行都有效的 Key 前部做可逆矩形转置，令最前面的 4096 列对应分散的原始列。先打这 4096 列，再用 [1024 桶直方图](../../experiments/cp8_fusion/r8/bound.inc) 为每行选门槛。C 按列宽选择样本排名 64、48、32。两端饱和桶会用原高两字节方法细化。**样本只决定筛选门槛**。剩余有效 Key 仍执行 BF16 点积和原顺序的激活与加权累加。

1. [打分内核](../../s4b-attention-8rank/chain_source/native/dg_hist_score/score.hip) 保留 32×128 块和两段直接载入 LDS。FP4 Key 每 CTA 解码后驻留 VGPR，跨多个 32 行查询块复用。按头整理权重，穿插下一头的读取与上一头的 ReLU 累加。[写回](../../experiments/cp8_fusion/r8/emit.inc) 直接读 MMAC 累加器，一条 lane 的同一行最多八个候选共用一次原子申请。
2. 当所有有效列均已处理、候选全都满足分数不低于门槛、数量至少 512 且未溢出时，被排除的值严格小于第 512 大值。此时 [四组分桶选择](../../experiments/cp8_fusion/r7/select.hip) 可在候选中精确选择。恢复原始列号后仍经 R7 排序和物理页映射发布。门槛本身的近似不会导致遗漏。
3. 不足 512 项或第 512 名边界有并列时，按原始列序完整重算对应行，使用匹配的原选择器。超过 32 行、非有限分值、列范围或长度异常、溢出等情形放弃该次紧凑结果，回原路径。首次预热另用参考实现校验结果和索引。单独的 [并列重建试验](cp8-r8-tiereal.csv) 未纳入 C。
4. 连续取最前 4096 列会造成分布偏差，[真实负例](cp8-r8-sample-real.csv) 最长形状有 128 至 180 行需要修复，整段回退使五例慢 36.38%。[分散采样](cp8-r8-spread-real.csv) 在相同五例上消除了整段回退。不能以构造分布的通过率估计真实收益。

### 每卡逻辑访存

以 524288 的 L2 为例，T=4096，压缩宽度 262144，FP32 密集矩阵为 4096 MiB。R7 分四带，各带前缀 64 MiB，候选值和列号容量 256 MiB，累加四带为 1280 MiB。C 前缀为 4096×4096×4 即 64 MiB，候选容量为 4096×16384×8 即 512 MiB。按全部容量写满计算，C 比密集矩阵少 3520 MiB，比 R7 四带累计少 704 MiB。若再各遍历一遍，两者读写差分别为 7040、1408 MiB。实际只写命中项，选择会多轮遍历。此处未计计数、状态、修复、尺度、页表、重排与对齐，**不是 HBM 实测节省**。合并分带还会使同时分配的候选容量超过 R7 单带。

- 4096 行的 WqB 输出是 256 MiB BF16，只有每头尾部 64/512 维参加旋转。Triton 内联 RoPE 相对独立尾部旋转少一次 32 MiB 读和一次 32 MiB 写。独立旋转配合更快的 GEMM 仍需按整链路取舍。
- 相同行数的 Attention 中间 BF16 也是 256 MiB。与显式写 BF16 后再读回做逆旋转及量化相比，R7 已有的末端融合可省 512 MiB 逻辑往返，仍会产生 128 MiB 的 INT8 和 128 KiB 的 8 组 FP32 尺度。
- WoA 的 BF16 中间输出为 64 MiB，随后产生 32 MiB 的 INT8 及 16 KiB 的 FP32 行尺度。把三个 kernel 一起提交不能直接按少 128 MiB 的往返记账。小行图同理。
