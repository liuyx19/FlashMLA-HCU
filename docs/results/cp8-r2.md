# CP8 注意力第二轮融合

GitHub 2bfb081 → 第一轮 1b51c1b → opt/cp8-fusion-r2。对照为 1b51c1b 的 bfwide，同作业使用相同的 2bfb081 FlashMLA 动态库。每例为最后一个 prefill 分块的单层八卡回放，从 hidden states 至 WoB，计入 CP 通信和 CPU 发射空隙。各轮先取最慢卡 GPU event，再取七轮中位数，按案例等权求和。数据不能代表整模型 TTFT。

## 推荐第 20 个组合

[第 20 个组合的 64 例配对数据](cp8-r2-final.csv)。预先指定每个分片首例预热 14 轮，其余 3 轮。全部来自同一作业数组，无事后替换。使用 CP8_VARIANT=r2paired。第一轮与第二轮墙钟时间合计为 770.430 和 713.192 ms。

|范围|例数|第一轮 ms|第二轮 ms|降幅|
|---|---:|---:|---:|---:|
|全部|64|767.812|710.719|7.44%|
|命中两项融合|39|604.532|549.292|9.14%|
|其中 512、513 行|6|54.899|46.870|14.63%|
|其中 M80|6|112.733|104.036|7.71%|
|其中第一轮已命中|27|436.900|398.387|8.82%|
|原路径，波动不归因于优化|25|163.279|161.426|1.14%|
|L0|16|162.913|143.968|11.63%|
|L2|16|341.017|323.580|5.11%|
|L3|16|161.394|141.697|12.20%|
|L24|16|102.488|101.473|0.99%|

共读取 512 个逐卡文件。39/39 命中案例更快。每个案例每张卡首次预热时对同输入计算原版和融合版，比较旋转后 Q、WoB 输入 INT8 和 FP32 尺度，均逐元素相等。512、513 行以原始分组 GEMM 加 lightop 量化作参照，M80 以原始补齐路径作参照，其余以第一轮 bfwide 作参照。正式回放结果均有限，输出形状、注意力调用次数一致。独立回放有差异，命中组最大绝对差 0.05078125。对采集状态检查时两版在 L2 的 4099、8193 分别各失败 2 次，共各 4 次。保留原判据，不能宣称整个链路与采集结果逐位一致。

## 候选与选择

共 20 个候选，重复运行、复核和同一配置的其他尺寸不重复计数。下表为 rank 0 真实输入上的子链测量，单位 ms。每个配置热身后取 13 个连续 GPU event 间隔中位数。

|序号|WoA 方案 M×N×K|wave 数|流水级数|512 行|3962 行|4096 行|
|---|---|---:|---:|---:|---:|---:|
|1 wide|64×256×64|4|2|0.279|1.581|1.611|
|2 deep|64×128×128|4|2|0.274|1.669|1.730|
|3 narrow|64×128×64|4|2|0.331|1.684|1.948|
|4 small|32×128×64|4|2|0.549|2.247|2.324|
|5 single|64×256×64|4|1|0.513|1.685|1.706|
|6 eight|128×256×64|8|2|0.286|1.268|1.254|
|7 pre|64×128×64|4|3|0.295|1.674|1.718|

1–7 均直接调用仓库已有的 M77 逆 RoPE 加量化 HIP 核，使用原始行数和 4096 字节行距。后接第一轮的融合缩放 GEMM。取消了 M80 的 4096 行补齐、4160 字节行距及权重打包。普通路径也省掉了逆 RoPE 结果在全局存储的独立写回。512、513 行沿用 lightop 对 WoB 输入做量化以保留舍入行为。1024 行以上使用 FF1 的 BF16 再量化。实际调度在 512 至 1023 行使用 deep，其余 1024 至 4096 行使用 eight。实际测过的尺寸以明细为准。

|序号|Q 升维与正向 RoPE|4096 行 ms|与原版不同的元素数|
|---|---|---:|---:|
|对照|hipBLASLt 加独立旋转|1.879|0|
|8 q128|128×256×64，独立旋转|2.279|597|
|9 q64|64×256×64，独立旋转|2.632|597|
|10 qdeep|64×128×128，独立旋转|2.750|597|
|11 rot128|128×256×64，融合旋转|1.415|597|
|12 rot64|64×128×64，融合旋转|2.129|597|
|13 rotwide|64×256×64，融合旋转|1.844|597|
|14 weight|128×256×64，先乘权重尺度|1.416|379|
|15 scales|128×256×64，先合并尺度|1.417|0|
|16 r2|15 与 WoA 尺寸调度组合|见全链路|核对两端|
|17 masked|只加载最后 64 维的相位|1.410|0|
|18 paired|相邻 sin/cos 合并读取|1.381|0|
|19 pair3|18 改三级流水|1.909|0|
|20 r2paired|18 与 WoA 尺寸调度组合|见全链路|核对两端|

8–14 未通过逐元素检查，均未进入全链路候选。复现当前 Q 升维的舍入顺序时，先算出行尺度与输出通道尺度的 FP32 乘积，随后乘 INT32 累加值并舍入到 BF16，再旋转每个 512 维 head 的最后 64 维。BF16 中间舍入不可省略。18 在每个 head 的末块中只载入 64 个 FP32 相位值，按偶奇拆分再配对复用。第一轮 Q 的独立旋转额外读写 4096×64×64×2×2 字节，融合节约 64 MiB 逻辑流量。普通 WoA 逆旋转也节省同等逻辑流量。M80 已有融合逆旋转，不能重复计入节省。上述为张量流量，实际 HBM 流量取决于缓存。

| Q 128×256×64 | 静态全局加载指令 | VGPR/线程 | LDS/CTA | scratch | 4096 行 ms |
|---|---:|---:|---:|---:|---:|
| 原融合两级 |98|约157|32 KiB|0|1.418|
| 合并相邻读取两级 |50|182|32 KiB|0|1.381|
| 合并相邻读取三级 |53|194|48 KiB|0|1.909|

合并读取减少了加载指令，但增加 VGPR 压力。按 64 KiB LDS/CU 单独估算，32 KiB 最多允许 2 个 CTA，48 KiB 最多允许 1 个。实际驻留还取决于寄存器与硬件分配粒度。未采集动态占用计数器，不能仅凭这些值对耗时差做定量归因。

## 反汇编与有效峰值

使用 llvm-objdump -d --mcpu=gfx936 检查已编译 hsaco，编译器元数据提供寄存器、LDS 与 scratch。见 [静态统计](cp8-r2-asm.csv)，缓存含同尺寸不同特化版本。WoA 128×256×64 的 8-wave 版本每线程 VGPR 97、LDS 32 KiB、scratch 0。64×256×64 两级流水版本静态 v_mmac 为 64 条、含 vmcnt 的等待 9 条，一级为 32 和 6。一级在 4096 行耗时增加，静态指令数还受循环展开影响，不能用它推断动态等待占比。扩大 M 块使同一份权重可供更多行复用。Q 融合由两级加至三级反而慢，保留两级。CP 路径已在 Q 升维前启动 SWA 及额外 KV 预取，维持原有顺序与同步。此次没有改变跨卡载荷和集合通信，不声称降低网络字节或实测增加了通信重叠率。未做 CSA Full 独有的索引重排。

单卡 INT8 有效峰值比例沿用第一轮 gfx936 微基准 962.349 TOPS。按 T=4096，Q 以 2×T×1280×32768 除以 Q 升维和旋转时间，1.879 → 1.381 ms 对应约 183 → 249 TOPS、19.0% → 25.9%。WoA 以 2×T×8×4096×1024 除以逆旋转、量化、GEMM 与 WoB 输入准备总时间，方案 1 → 6 为 1.611 → 1.254 ms，对应约 171 → 219 TOPS、17.7% → 22.8%。方案 1 已包含逆旋转融合。以上只计有用矩阵乘操作，不能用统一 INT8 峰值衡量整条混合精度链。

## 第 16 个组合

八个分片各自的首个案例均为 4096 或 4099。首测预热 6 轮，64 例合计 780.373 → 938.928 ms，慢 20.32%。其中未改动的 25 例也从 164.424 增至 236.975 ms。八个首例整体预热 12 轮复测，原始结果全部保留。复测 8 例与其余 56 例合并后，765.460 → 712.488 ms，下降 6.92%。其中 39 个命中案例全部加速，604.636 → 551.475 ms，下降 8.79%。合并结果跨作业，不能用它直接判定第 16 和 20 个组合的细小差异。

[原始记录](cp8-r2-raw.csv) · [首例复测](cp8-r2-warm.csv) · [合并明细](cp8-r2-combined.csv)

## 复现

从工程内 FlashMLA-HCU/build/8rank-baseline/source 执行，使用相邻的原始数据包与集群环境。默认保留原路径，CP8_VARIANT=bfwide 为第一轮，r2 和 r2paired 分别为组合 16 和 20。首次预热做同输入比较，正式运行需至少一次预热。输入恢复和校验不计入正式耗时。作业日志位于 build/cp8-作业号.log，原始记录位于 ../replay-results/fusion-作业号。配对数据使用 compare.py 汇总，回放器默认 summary.json 仅包含父版本。

```bash
env CP8_VARIANT=bfwide CP8_R2_SCREEN=wide,deep,narrow,small,single,eight,pre CP8_CASES=length-4096-v6/layer0,length-4099-v6/layer3,length-130000-v6/layer0,length-260000-v6/layer2,length-32768-v6/layer0,length-16385-v6/layer3,length-8192-v6/layer0 WARM=1 REPS=1 sbatch experiments/cp8_fusion/run.sbatch
env CP8_VARIANT=bfwide CP8_Q_SCREEN=parent,q128,q64,qdeep,rot128,rot64,rotwide CP8_CASES=length-32768-v6/layer0,length-4099-v6/layer3,length-130000-v6/layer2,length-16385-v6/layer0 WARM=1 REPS=1 sbatch experiments/cp8_fusion/run.sbatch
env CP8_VARIANT=bfwide CP8_Q_SCREEN=parent,weight,scales CP8_CASES=length-32768-v6/layer0,length-4099-v6/layer3,length-130000-v6/layer2,length-16385-v6/layer0 WARM=1 REPS=1 sbatch experiments/cp8_fusion/run.sbatch
env CP8_SHARDS=8 CP8_PAIR=bfwide,r2 WARM=6 REPS=7 sbatch --array=0-7 experiments/cp8_fusion/run.sbatch
env CP8_PAIR=bfwide,r2 CP8_CASES=length-4096-v6/layer0,length-4096-v6/layer2,length-4096-v6/layer3,length-4096-v6/layer24,length-4099-v6/layer0,length-4099-v6/layer2,length-4099-v6/layer3,length-4099-v6/layer24 CP8_SHARDS=2 WARM=12 REPS=7 sbatch --array=0-1 experiments/cp8_fusion/run.sbatch
env CP8_VARIANT=bfwide CP8_Q_SCREEN=parent,scales,masked,paired,pair3 CP8_CASES=length-32768-v6/layer0,length-4099-v6/layer3,length-130000-v6/layer2,length-16385-v6/layer0 WARM=1 REPS=1 sbatch experiments/cp8_fusion/run.sbatch
env CP8_SHARDS=8 CP8_PAIR=bfwide,r2paired CP8_FIRST_WARM=14 WARM=3 REPS=7 sbatch --array=0-7 experiments/cp8_fusion/run.sbatch
python3 experiments/cp8_fusion/compare.py ../replay-results/fusion-14090{85,93,94,95,96,97,98,99} --csv docs/results/cp8-r2-raw.csv
python3 experiments/cp8_fusion/compare.py ../replay-results/fusion-14091{29,31} --csv docs/results/cp8-r2-warm.csv
python3 experiments/cp8_fusion/compare.py ../replay-results/fusion-14090{85,93,94,95,96,97,98,99} --replace-first-eight ../replay-results/fusion-14091{29,31} --csv docs/results/cp8-r2-combined.csv
python3 experiments/cp8_fusion/disasm.py docs/results/cp8-r2-asm.csv
python3 experiments/cp8_fusion/compare.py ../replay-results/fusion-1409{181,187,188,189,197,198,199,200} --csv docs/results/cp8-r2-final.csv
```

筛选日志依次为 1409004、1409042、1409065、1409145，组合 16 的全量与复测作业数组为 1409085 和 1409129，组合 20 为 1409181。
