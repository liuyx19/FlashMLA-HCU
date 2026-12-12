# CP8 第三轮优化

以 GitHub 2bfb081 的第二轮提交 9f2ef06 为起点，分支 opt/cp8-fusion-r3。基准 r2paired，动态库保持原版。每个序列长度取最后一个 prefill 分块的单层快照，hidden states 至 WoB，含 CP 通信、调度及等待。八卡在同一节点交替跑父版与候选，运行前重新加载同一份快照，先取每轮最慢卡 GPU event 时间，再取七轮中位数。各分片首例每版预热 16 轮，其他案例预热 4 轮。全量汇总为逐例中位数之和。不能当作整模型 TTFT 或按真实请求频率加权的结果。

## 第 50 个组合的配对结果

[64 例完整表](cp8-r3-final.csv)来自 1409518 的 8 个分片、512 份逐卡记录，无事后替换。使用 CP8_VARIANT=r3final。原版开关不变。GPU 合计下降 1.04%，墙钟 725.195 → 717.628 ms。52/64 个案例的中位数更低，343/448 个配对轮次更快。第 43 项[对照表](cp8-r3-safe.csv)相对于其同节点父版为 707.220 → 700.659 ms，下降 0.93%。两次采用不同节点和独立基线，不能把两次降幅的差额视为显著改善。

| 范围 | 例数 | 第二轮 ms | 第三轮 ms | 降幅 |
|---|---:|---:|---:|---:|
| 全部 |64|722.552|715.054|1.04%|
| 调度或实现改变 |52|622.341|614.699|1.23%|
| 其中 1 至 16 行 |25|164.953|159.892|3.07%|
| 其中 2048、2049 行 |6|60.847|60.458|0.64%|
| 其中 3828 至 4096 行 |21|396.542|394.349|0.55%|
| 延用原分块 |12|100.211|100.355|−0.14%|
| L0 |16|146.520|144.594|1.31%|
| L2 |16|328.076|326.833|0.38%|
| L3 |16|145.508|144.398|0.76%|
| L24 |16|102.448|99.229|3.14%|

第三轮中实际改变的 52 例有 47 例加速。每例每卡第一个预热轮核对同输入的改动边界。25 个小输入核对合并的 WqA/KV 投影，39 个中大输入核对旋转后的 Q，所有 64 个输入核对送入 WoB 的 INT8 和缩放因子。小输入的 WoB 参照为分组原版投影加 lightop 原生量化。全部通过逐元素比较。输出均有限，形状和 FlashMLA 调用次数未变。

独立回放仍有差异。两版与采集状态对比在 L2 的 4099 和 8193 各有两次失败，第二轮在 L2 的 16385 多一次失败，总计 5 对 4。[原版重复诊断](cp8-r3-control.csv)在五例中均有不一致，32769 L0、32769 L3 和 65539 L3 曾复现与第 43 项相同的最大差值。第 43 和 50 项的尾块最大差为 3.04296875，原版重复的 262147 L2 只观测到 0.017578125。不能把波动完全归因于基线，也不能宣称整链逐位一致。未放宽判据，保留实验开关。原版重复诊断未用于性能结论。

## 实验记录

50 次按不同内核配置或组合计数。相同配置跨尺寸或跨算子运行、原版对照、诊断、重复验证均不重复计数。[筛选数据](cp8-r3-screen.csv)列出作业号、行数、配置、可解析的卡数、不等元素数和各卡时间中位数。每卡先预热再取 13 个事件间隔的中位数。筛选仅用于选型。正式测量关闭诊断和子链测试。

| 编号 | 作业 | 内容 |
|---|---|---|
| 1–12 | 1409375 | cp8_tune.tiles 中 0–11，WqA 与 WoB 的公共 INT8 分块、M/N 方向、分组映射、流水及缩放顺序 |
| 13–15 | 1409375 | tiles 12–14，小 M 的 32×128×64、16×256×64、16×128×128 |
| 16–23 | 1409396 | Q 的 vendor，direct 的行数与 wave 数为 4/1、8/1、8/2、16/2、32/4、64/4、64/8 |
| 24–28 | 1409396 | Q 融合的 pair64、pair128、pair256、pair1、pairk |
| 29–35 | 1409410 | 小行数 WoA 的 m16、m16k、m16w、m32k、m16s、m16x、m32x |
| 36–39 | 1409411 | 中大 WoA 的 n128、m256、wide1、m128k |
| 40 | 1409451 | 小 WqA 与 m16k 合并。16 行 rank 3 同输入不一致，预热断言中止 |
| 41 | 1409452 | 在 40 基础上尝试扩展尾块预取。三例 L0 均未命中新条件，不计通信收益 |
| 42 | 1409453 | 同时替换小 Q 升维。16 行 WqA 校验中止 |
| 43 | 1409486 | r3safe，全量验证。保留原 WqA、WoB，小行数融合，大行数调整 Q 与 WoA |
| 44–49 | 1409498 | tiles 15–20，对 13–15 各测先乘行尺度和先乘通道尺度 |
| 50 | 1409518 | r3final，43 叠加 44 的小 WqA，完整八卡验证 |

第 41 项保留[三例记录](cp8-r3-cp.csv)，该版本同时替换了小输入投影，不能据此评估单独调整通信的效果。40–42 已隔离在 CP8_REJECTED_DIAGNOSTIC 诊断开关后。未修改 FlashMLA 的归一化核，未改变集合通信顺序，也没有确认跨卡通信量下降。直接在 FlashMLA 内产生 WoA 的 INT8 输入仍涉及每 8 个 head 的统一规约、逆旋转顺序和寄存器驻留，此轮保留现有边界。

## 分阶段诊断

[首次](cp8-r3-stages.csv)和[延长预热](cp8-r3-warmstages.csv)记录分别来自 1409374、1409387。每个阶段在进入时的 GPU 流上计事件，包含 CPU 调度形成的空隙。外层和内层有嵌套，最大值可能来自不同卡，不能累加。第一例 L0 在延长预热后仍有明显跨卡启动偏差，不能据此估计常态通信成本。131072 L3 的 Q 核、FlashMLA、WoA 分别约 2.270、2.616、2.173 ms，显式 SWA 等待约 0.011 ms。32769 L0 尾块只有 8 行，FlashMLA 约 0.147 ms，SWA 显式等待约 0.628 ms。524288 L2 全链约 69.28 ms，单次 score 阶段观测约 8.61 ms，仍需要更细的索引和调度分析。没有用事件时间代替动态 VM 等待或硬件带宽计数器。

## 选型依据

| 算子和尺寸 | 对照 ms | 候选 ms | 变化 |
|---|---:|---:|---|
| Q 4096 行 |1.37760|1.25560|128×256×64 改为 256×128×64 |
| Q 3962 行 |1.33120|1.22928|同上 |
| Q 513 行 |0.20688|0.22648|保留原分块 |
| WoA 4096 行 |1.26528|1.23184|128×256×64 改为 128×128×128 |
| WoA 3962 行 |1.26200|1.19056|同上 |
| WoA 2049 行 |0.70608|0.65944|同上 |
| 小 WqA 16 行 |0.19560|0.11848|第 44 项，32×128×64 |
| 小 WqA 8 行 |0.19696|0.11880|同上 |

按第一轮单卡 INT8 的 962.349 TOPS 实测参考，4096 行 Q 的有效计算量为 2×4096×1280×32768，约 25.9% → 28.4%。WoA 为 2×4096×8×4096×1024，约 22.6% → 23.2%。仅反映子链有效吞吐。Q 统计含旋转，WoA 含逆旋转、量化和 WoB 输入准备。

[反汇编统计](cp8-r3-asm.csv)来自实际 hsaco 与编译器元数据。Q 256×128×64 使用 181 VGPR，32 KiB LDS，静态全局加载 50 条。WoA 128×128×128 使用 77 VGPR，32 KiB LDS，原 128×256×64 为 97 VGPR。两者 scratch 均为 0。WoA 静态全局加载数仍是 26，ds_read 从 24 增至 28，含 vmcnt 的等待从 9 增至 15，不能从指令条数推断等待时间更短。小 WqA 使用 58 VGPR 和 10 KiB LDS。此轮依据实际计时和精度选型。

两套组合都对 1–16 行启用 M77 逆 RoPE 量化加 m16k 分组 GEMM，2048 行起用 m128k，3072 行起用 pair256。512、513、1024、1025 行保留第二轮路径。第 50 项额外改变小 WqA。16 行小 WqA 的先合并尺度方案与先乘通道尺度方案均出现单元素差异。第 44 项按先乘输入尺度、再乘通道尺度执行，筛选的 1、3、8、16 行均逐元素相等。精度校验针对同输入比较，独立回放与采集状态的差异另列。

## 复现

在 FlashMLA-HCU/build/8rank-baseline/source 的本集群原生环境中使用以下命令。配对作业的原始 rank 记录在 ../replay-results/fusion-作业号，日志在 build/cp8-作业号.log。独立使用时 CP8_VARIANT 选择版本，保留至少一次预热以执行同输入检查。脚本默认的 summary.json 仅包含对照版本，使用 compare.py 提取配对结果。screen.py 中的作业号对应本次数据。

```bash
env CP8_PROFILE=1 CP8_VARIANT=r2paired CP8_CASES=length-32768-v6/layer0,length-131072-v6/layer3,length-524288-v6/layer2,length-32769-v6/layer0,length-4096-v6/layer24 WARM=4 REPS=3 sbatch experiments/cp8_fusion/run.sbatch
env CP8_PROFILE=1 CP8_VARIANT=r2paired CP8_CASES=length-32768-v6/layer0,length-131072-v6/layer3,length-524288-v6/layer2,length-32769-v6/layer0,length-4096-v6/layer24 CP8_FIRST_WARM=16 WARM=6 REPS=5 sbatch experiments/cp8_fusion/run.sbatch
env CP8_TUNE_MM=1 CP8_VARIANT=r2paired CP8_CASES=length-32768-v6/layer0,length-4099-v6/layer3,length-16385-v6/layer0,length-32769-v6/layer0,length-4096-v6/layer24 WARM=1 REPS=1 sbatch experiments/cp8_fusion/run.sbatch
env CP8_Q_SCREEN=paired,vendor,direct_4_1,direct_8_1,direct_8_2,direct_16_2,direct_32_4,direct_64_4,direct_64_8,pair64,pair128,pair256,pair1,pairk CP8_VARIANT=r2paired CP8_CASES=length-32768-v6/layer0,length-4099-v6/layer3,length-16385-v6/layer0,length-130000-v6/layer0 WARM=1 REPS=1 sbatch experiments/cp8_fusion/run.sbatch
env CP8_VARIANT=r2paired CP8_SMALL_SCREEN=1 CP8_R2_SCREEN=m16,m16k,m16w,m32k,m16s,m16x,m32x CP8_CASES=length-32769-v6/layer0,length-4096-v6/layer24,length-32769-v6/layer24,length-65539-v6/layer24 WARM=1 REPS=1 sbatch experiments/cp8_fusion/run.sbatch
env CP8_VARIANT=r2paired CP8_R2_SCREEN=eight,n128,m256,wide1,m128k CP8_CASES=length-32768-v6/layer0,length-4099-v6/layer3,length-130000-v6/layer0,length-16385-v6/layer0 WARM=1 REPS=1 sbatch experiments/cp8_fusion/run.sbatch
env CP8_PAIR=r2paired,r3safe CP8_SHARDS=8 CP8_FIRST_WARM=16 WARM=4 REPS=7 sbatch --array=0-7 experiments/cp8_fusion/run.sbatch
env CP8_TUNE_MM=1 CP8_SCALE_SCREEN=1 CP8_VARIANT=r2paired CP8_CASES=length-4096-v6/layer24,length-32769-v6/layer0,length-32769-v6/layer24,length-65539-v6/layer24 WARM=1 REPS=1 sbatch experiments/cp8_fusion/run.sbatch
env CP8_PAIR=r2paired,r3final CP8_SHARDS=8 CP8_FIRST_WARM=16 WARM=4 REPS=7 sbatch --array=0-7 experiments/cp8_fusion/run.sbatch
python3 experiments/cp8_fusion/screen.py
python3 experiments/cp8_fusion/disasm.py docs/results/cp8-r3-asm.csv
python3 experiments/cp8_fusion/compare.py ../replay-results/fusion-14094{86,91,92,93,94,95,96,97} --csv docs/results/cp8-r3-safe.csv
python3 experiments/cp8_fusion/compare.py ../replay-results/fusion-1409518 ../replay-results/fusion-1409528 ../replay-results/fusion-1409529 ../replay-results/fusion-1409530 ../replay-results/fusion-1409531 ../replay-results/fusion-1409532 ../replay-results/fusion-1409533 ../replay-results/fusion-1409549 --csv docs/results/cp8-r3-final.csv
env CP8_PAIR=r2paired,r2control CP8_CASES=length-262147-v6/layer2,length-32769-v6/layer0,length-32769-v6/layer2,length-32769-v6/layer3,length-65539-v6/layer3 WARM=1 REPS=4 sbatch experiments/cp8_fusion/run.sbatch
python3 experiments/cp8_fusion/compare.py ../replay-results/fusion-1409572 --csv docs/results/cp8-r3-control.csv
python3 experiments/cp8_fusion/summary_r3.py docs/results/cp8-r3-final.csv
```
