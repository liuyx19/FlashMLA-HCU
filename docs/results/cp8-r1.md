# 八卡注意力链路第一轮融合优化

起点为 GitHub origin/dev/flashmla-8rank 的 2bfb081f1e461320a2ea4d317ddbff15bf2ccd7d。分支 opt/cp8-fusion-r1，冻结 FlashMLA 库 SHA256 为 efa66de664164628b2b53b37d4aa084cf37b470f8a1b32599d414524783aa605。共筛选 8 个候选，第 7 个 bfwide 用于全量测量。保持原版为默认，通过 CP8_VARIANT=bfwide 启用。

## 八卡配对结果

从 hidden states 到 WoB 输出，包含 CP 通信、索引和调度。每个输入为最后一个 prefill 分块的单层快照。每轮取八卡 GPU event 最大值，再取 7 轮中位数，表内为逐例中位数之和。样例等权，不能外推为整模型 TTFT。每轮重载同一快照，交替两种顺序。两版共用回放与诊断入口，正式测量关闭 trace 和中间结果核对。

| 范围 | 例数 | 原版 ms | bfwide ms | 耗时下降 |
|---|---:|---:|---:|---:|
| 触发融合 | 27 |539.017|441.468|18.10%|
| 其中 L0 SWA |9|138.005|106.061|23.15%|
| 其中 L2 CSA Full |9|267.295|234.146|12.40%|
| 其中 L3 CSA Reuse |9|133.717|101.261|24.27%|
| 首测，预热 3 轮 |64|1616.986|1819.843|−12.55%|
| 4096、4099 复测，预热 8 轮 |8|71.186|71.282|−0.14%|
| 其余原始样例 |56|805.528|707.082|12.22%|
| 合并，56 例首测加 8 例复测 |64|876.714|778.365|11.22%|
| 合并中走原路径的样例 |37|337.698|336.897|0.24%|

融合路径 27/27 例更快，耗时降幅中位数 20.92%，墙钟合计 540.283 → 442.557 ms。原路径含 L24、短输入和仅少数有效行的尾块。八个分片首例恰好覆盖 4096 和 4099，全部未触发融合。4099 L0 首测从 87.82 ms 到 332.35 ms，复测两版都约 9 ms。事后对八个首例整体复测，保留两版所有原始值。首测波动与启动阶段相关，不能确定唯一成因。合并数值来自两批作业，优先依据 27 个实际命中的配对结果评估收益。

## 八个候选

作业 1408754、1408765 使用真实激活在 rank 0 测 WoA 输入量化、分组 GEMM 到 WoB 输入准备。每项取去掉前两次间隔后的 12 个 event 间隔中位数，单位 ms。两批在不同作业中各带基线。单项筛选不代表全链路收益。

| 编号 | 方案 | 1024 行 | 2049 行 | 4096 行 |
|---|---|---:|---:|---:|
| 基线 A | 原版 |2.376|3.233|6.261|
| 1 group | 显式转置，FF1 读取分组布局 |2.502|3.598|6.919|
| 2 pack | 量化时直接写分组布局 |2.434|3.255|6.247|
| 3 mm128 | Triton 128×128×64，INT32 写回 |0.513|1.092|2.169|
| 4 mm64 | Triton 64×128×64，INT32 写回 |0.542|0.985|1.874|
| 基线 B | 原版 |2.440|3.253|6.260|
| 4 复测 | mm64 |0.510|0.985|1.884|
| 5 bf64 | 64×128×64，融合缩放和 BF16 写回 |0.618|0.937|1.746|
| 6 bf128 | 128×128×64，融合写回 |0.537|1.006|1.844|
| 7 bfwide | 64×256×64，融合写回 |0.527|0.864|1.635|
| 8 bfk | 64×128×128，融合写回 |0.473|0.928|1.753|

4096 行同一批次中，替换 GEMM 后 6.260 → 1.884 ms。固定 64×128×64 并融合写回后进一步降至 1.746 ms，再扩大 N 分块降至 1.635 ms。主要收益来自分组 GEMM 实现。1024 行 bfk 最快，首轮统一选 bfwide，尚未按尺寸调度。

原 FF1 已融合缩放与重量化。新实现把缩放移入 GEMM，在 INT32 累加结束后按原顺序乘行尺度和通道尺度，舍入 BF16 写回。下一核对 8192 列做行最大值归约与 INT8 重量化。4096 行时中间缓冲由 128 MiB 降到 64 MiB，写一次读一次合计减少 128 MiB 逻辑流量。保留原逆 RoPE、输入量化、注意力、通信和 WoB GEMM。只在 FF1 启用、T≥1024、BF16 输入及输出、8 组、K=4096、N=1024、默认 token 优先布局生效。尾行用取模加载和掩码写回。

## 峰值与精度

gfx936 单卡作业 1408832 实测 v_mmac_i32_16x16x32_i8，8 条独立累加链，10 次预热后取 31 次中位数，5497.558 GOP / 5.712647 ms = 962.349 TOPS。WoA 有效操作数按 2×T×8×4096×1024 计算。4096 行基线 B 和 bfwide 分别为 43.91、168.10 TOPS，约占实测 INT8 峰值 4.56%、17.47%。分母含量化和写回时间。这是 WoA 子链有效利用率，混合精度全链路不采用统一 INT8 峰值。

27 例 × 8 卡的首轮候选执行均在同一输入上额外调用原版。输入量化值、输入尺度、缩放舍入后的 BF16、WoB 输入 INT8 和尺度逐元素相等。核对失败将抛错。所有回放输出有限，两版形状、FlashMLA 调用数相同。独立回放不保证位相等。命中组 L0 逐元素一致，L2/L3 最大差 0.05078125。原版对原版作业 1408812 的 4 个 CSA 案例 224 对均存在差异，最大差 0.046875。这说明独立回放有波动，不能将所有差异归因于同一原因。原路径尾块的独立比较最大差 1.9765625。与采集状态比较时，L2 的 4099、8193、16385 两版分别均有 2、2、1 次失败，保留原判据。当前结论限定于改动边界，未证明整条回放逐位一致。

## 复现

在 FlashMLA-HCU/build/8rank-baseline/source 运行，使用现有集群环境和数据包。以 CP8_VARIANT=bfwide 单独运行时建议保留至少一次预热。默认仅基线。原始记录在 ../replay-results/fusion-作业号，日志在 build/cp8-作业号.log。使用 compare.py 读取 rank 记录，默认 summary.json 只汇总第一种版本。

```bash
env CP8_SCREEN=baseline,group,pack,mm128,mm64 CP8_CASES=length-32768-v6/layer0,length-16385-v6/layer3,length-8192-v6/layer2 WARM=1 REPS=1 sbatch experiments/cp8_fusion/run.sbatch
env CP8_SCREEN=baseline,mm64,bf64,bf128,bfwide,bfk CP8_CASES=length-32768-v6/layer0,length-16385-v6/layer3,length-8192-v6/layer2 CP8_PAIR=baseline,mm64 WARM=2 REPS=5 sbatch experiments/cp8_fusion/run.sbatch
env CP8_SHARDS=8 CP8_PAIR=baseline,bfwide WARM=3 REPS=7 sbatch --array=0-7 experiments/cp8_fusion/run.sbatch
env CP8_PAIR=baseline,bfwide CP8_CASES=length-4096-v6/layer0,length-4096-v6/layer2,length-4096-v6/layer3,length-4096-v6/layer24,length-4099-v6/layer0,length-4099-v6/layer2,length-4099-v6/layer3,length-4099-v6/layer24 CP8_SHARDS=2 WARM=8 REPS=7 sbatch --array=0-1 experiments/cp8_fusion/run.sbatch
env CP8_PAIR=baseline,control CP8_CASES=length-8192-v6/layer2,length-16385-v6/layer3,length-131072-v6/layer2,length-131072-v6/layer3 WARM=2 REPS=5 sbatch experiments/cp8_fusion/run.sbatch
sbatch experiments/cp8_fusion/peak.sbatch
python3 experiments/cp8_fusion/compare.py ../replay-results/fusion-14087{82,87,88,89,90,91,92,93} --csv docs/results/cp8-r1-raw.csv
python3 experiments/cp8_fusion/compare.py ../replay-results/fusion-140884{0,7} --csv docs/results/cp8-r1-warm.csv
python3 experiments/cp8_fusion/compare.py ../replay-results/fusion-14087{82,87,88,89,90,91,92,93} --replace-first-eight ../replay-results/fusion-140884{0,7} --csv docs/results/cp8-r1-combined.csv
```

[首测](cp8-r1-raw.csv) · [首例复测](cp8-r1-warm.csv) · [合并数据](cp8-r1-combined.csv) · [原版重复](cp8-r1-control.csv) · [mm64 先导](cp8-r1-mm64.csv)

CSV 中 hits 表示单次回放触发次数。unequal_pairs 包括预热及正式计时，按 rank 和轮次计数。state_fail 为首尾轮对采集状态的失败次数。capture_max 与 max_delta 分别对应采集输出偏差及同轮两次独立回放的最大绝对差。
