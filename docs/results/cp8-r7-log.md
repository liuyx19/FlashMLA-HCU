# CP8 第七轮实验记录

分支 opt/cp8-fusion-r7 从 7ef947f 开始，比较 r6final，冻结库和 R5/R6 的独立库保留。八卡节点 hx1hdnormal01，编译目标 gfx936。正式目标是 64 例配对合计耗时下降 8% 以上，挑战 20%。筛选实验不计入全量结果。

## A. 分阶段计时与 Score 流水

- 1423948 以 r6final 测量九个算例。每个阶段先在一轮单卡内合计，再取八卡最大值，最后取轮次中位数。嵌套区间不能相加。
- 1423992 在五个长度的首个匹配分块，比较三种新编译的 Score 和 R6 的同输入 FP32 输出。每个 rank 在预跑后取 13 次中位数。只用各卡逐位一致的结果做后续候选。
- 原始源码缺少 lds_even_wrap.hpp。实验提供固定 32 行 4 wave 的线性 LDS 布局，关闭 m0 高位旋转，配套修改读坐标。linear 保留原时序，static 固定头数 32，pair 采用两头一组、每组一次屏障，Q LDS 从 16 增加至 32 KiB。所有实验均保留 K32 的顺序、ReLU、权重累加次序和无效列填充。R6 仍由原包内的 score.so 运行。
- 脚本从八卡源码根目录执行，原始记录位于上一级 replay-results 下，库和日志在 build 下。

```bash
bash experiments/cp8_fusion/r7/build.sh linear static pair
env CP8_VARIANT=r6final CP8_PROFILE=1 CP8_CASES=length-32768-v6/layer0,length-32768-v6/layer3,length-524288-v6/layer2,length-262144-v6/layer2,length-260000-v6/layer2,length-65536-v6/layer2,length-4096-v6/layer0,length-32769-v6/layer3,length-4096-v6/layer24 CP8_FIRST_WARM=15 WARM=4 REPS=7 sbatch --time=00:30:00 experiments/cp8_fusion/run.sbatch
env CP8_VARIANT=r7 CP8_R7_SCREEN=score CP8_CASES=length-524288-v6/layer2,length-262144-v6/layer2,length-131072-v6/layer2,length-65536-v6/layer2,length-32768-v6/layer2 WARM=1 REPS=1 sbatch --time=00:12:00 experiments/cp8_fusion/run.sbatch
python3 experiments/cp8_fusion/r7_stages.py ../replay-results/fusion-1423948 --csv docs/results/cp8-r7-stages.csv
```

## B. 手写投影与单卡检查

WqB 采用 INT8 输入、INT32 MMAC、FP32 尺度先相乘、BF16 中间舍入和尾 64 维旋转。WoA 沿用 8 组及按行再按通道缩放。每次取 K64，寄存器预取下一块，两个 K32 的 MMAC 分别取各 lane 的低 8 和高 8 字节，保留所有乘积。LDS 使用行号异或处理相邻分组。五组配置依次为 128×128 四 wave 双缓冲、相同的单缓冲、128×128 八 wave、128×256 八 wave、256×128 八 wave。1424018 为八卡筛选。

- 1424045 首次单卡加载。Score 两组输入和两种分片次序共 12 项逐位一致。投影配置 0、1 通过，配置 2 至 4 启动 512 线程超出隐含 256 上限，半数输出未写。修正为基于模板设置 launch bounds，单卡检查遇到差异即失败。
- 1424067 重测 257、2048 行，两种投影各五组，共 20 项均无差异、无未写入输出。投影参考采用整数小范围确保 FP32 可精确累计，单卡数据不代表八卡真实激活。
- gfx936 原始 Score 用 179 至 181 个 VGPR，linear 用 161 至 163 个，static 用 170 至 171 个，pair 用 223 至 224 个。pair 的 LDS 增加至 32 KiB。投影 3、4 的 private segment 为 8 至 20 字节，0 至 2 为零。build/r7-isa/summary.csv 记录静态计数，不能解释为动态执行次数。

```bash
bash experiments/cp8_fusion/r7/build.sh proj
sbatch experiments/cp8_fusion/r7/smoke.sbatch
env CP8_VARIANT=r7 CP8_R7_SCREEN=proj CP8_CASES=length-32768-v6/layer0,length-16384-v6/layer0,length-16385-v6/layer0,length-130000-v6/layer0,length-260000-v6/layer0 WARM=1 REPS=1 sbatch --time=00:12:00 experiments/cp8_fusion/run.sbatch
python3 experiments/cp8_fusion/r7/isa.py ../replay-bundle/repo/runtime/standalone/dg-three/score.so build/libr7_linear.so build/libr7_static.so build/libr7_pair.so build/libr7_proj.so
```

## C. Score 写回和 Top-K 联合筛选

在有效列从零开始的分块，先用原库算前 16384 列，按 FP32 排序键的高两字节查找包含第 512 名的桶，桶下界不大于全局第 512 大值。保留达到下界的所有 FP32 值和原位置，后续 K 块在写回前筛选，用计数器预留输出。单卡试验把容量设为原宽度的 1/8，最终取 513 项检测边界同分。非零起点、前缀不足、非有限值、溢出和边界同分都报告不可用，必须退回密集实现。该实验未默认接入八卡路径。

- 1424105 初测，1424117 增加逐段耗时。三个大形状的已存值均与原始得分逐位一致，候选数量与稠密阈值检查一致。64×4096 人工溢出、短行、全同分均被拒绝。
- 1024×262144 的 R6 Score 加 M19 为 11.071 ms，压缩版为 21.197 ms。前缀 0.588 ms、分配与筛选写回 18.470 ms、最终 Top-K 1.963 ms、检查及还原约 0.200 ms。各段独立取中位数。2048×131072 为 9.987 对 20.235 ms。4096×65536 出现同分，19.414 ms 尚未含密集回退。
- 在相同输入上，未压缩的 linear 和 static 约 19.1 ms，pair 约 20.4 ms，R6 约 7.6 至 8.4 ms。反汇编显示原版 wave w 写入时 m0 叠加 w 左移 17 位，读取按 1 KiB 区间循环偏移 16w 个 BF16 元素。rot、rotpair、rotcompact 恢复该映射做对照。
- 1424129 用 cProfile 记录 R6 主机调用，排除在配对计时外。

```bash
bash experiments/cp8_fusion/r7/build.sh compact rot rotpair rotcompact
env R7_TEST=compact sbatch experiments/cp8_fusion/r7/smoke.sbatch
env CP8_VARIANT=r6final CP8_R7_CPU=1 CP8_CASES=length-32768-v6/layer0,length-524288-v6/layer2,length-131072-v6/layer3,length-32769-v6/layer24,length-4096-v6/layer0,length-4099-v6/layer2 WARM=4 REPS=1 sbatch --time=00:10:00 experiments/cp8_fusion/run.sbatch
```

## D. 恢复 LDS 旋转与精确基数选择

- 单卡 1424152 旋转版 Score 的三组耗时依次为 8.410、7.671、7.586 ms，逐位一致。双头版为 11.750、10.325、9.884 ms，减少同步未抵消资源代价。压缩后调用 Torch 排序的总时间为 11.120、10.744、11.314 ms。
- 单卡 1424195 使用四次 8 位基数筛选。每个 CTA 处理一行，选中第 512 个值所在桶并保留跨越边界同分的拒绝标记。最长两组 Score 加 Top-K 对比原库加 M19 为 11.029 → 9.255、9.984 → 9.312 ms。第三组有边界同分，不计入有效加速。分别对所有候选值、阈值计数、接受时 Top-K 索引集合核对。另测零、重复值及长度 511、512、513、1024、1025。候选缓冲含值和列号，单卡上限按 n/8 分配。原框架 scratch 仍可存在，无法据此声称峰值分配减少。
- R7 首次提取反汇编时 llvm-objcopy 未指定输出 ELF，导致包内 standalone 的 score.so 文件哈希改变，1423948 在验证时中止。已将受影响文件备份到 build/r7-isa/score-rewritten.so，使用 runtime/dg-three/score.so 原副本恢复，原清单 15 项验证通过，SHA256 为 96ba60b87aeb467d0ff7be73b9c525f4e5a93eb2a298fb4f5953c7e2dcd161e3，与 R6 作业 1423517 一致。未改清单和验证器。提取脚本改为显式输出并检查输入哈希。1424172 为替代测量。运行包恢复前单卡数据限作诊断，1424195 已用恢复后的原库重验。
- 1424223 为长 L2 首轮八卡整链配对。候选仅对无候选掩码、单请求且不发布/消费块的两个已验证形状尝试。额外检查起点、长度与 ke，以及索引输出。任何不满足条件的分块沿用 R6。首轮预热对接受分块重算稠密 FP32、Top-K 多重集、页号和原始列号。

```bash
env R7_TEST=compact R7_COMPACT=rotcompact CP8_R7_LIBS=rot,rotpair sbatch experiments/cp8_fusion/r7/smoke.sbatch
bash experiments/cp8_fusion/r7/build.sh select
env R7_HIP_SELECT=1 R7_TEST=compact R7_COMPACT=rotcompact CP8_R7_LIBS=rot,rotpair sbatch experiments/cp8_fusion/r7/smoke.sbatch
env CP8_PAIR=r6final,r7 CP8_R7_COMPACT=1 CP8_CASES=length-524288-v6/layer2,length-262144-v6/layer2,length-131072-v6/layer2 CP8_FIRST_WARM=12 WARM=4 REPS=9 sbatch --time=00:15:00 experiments/cp8_fusion/run.sbatch
```

## E. 三版投影与跨算例开销

- [八卡筛选](cp8-r7-screen.csv) 记录 1423992 和 1424018，若交错日志不能还原完整八卡则 valid=0，不能选用。单卡 1424244、1424276、1424299 在相同随机输入上交替测量，覆盖 WqB 和 WoA、2049、3828、4096 行，共 [282 组](cp8-r7-proj.csv) 全部与 Triton 逐位一致。
- 第一版到第二版换用多种 LDS 映射和 CTA 遍历顺序。第三版用 buffer_load_dwordx4 直写 LDS，省去中间寄存器。4096 行 WqB 最快分别为 2.262、1.612、2.143 ms，Triton 约 1.26 ms。4096 行 WoA 最快分别为 1.969、1.195、1.055 ms，Triton 约 0.736 ms。专用投影保留实验用途。[ISA](cp8-r7-isa.csv) 由修复后的脚本重新生成，所有输入文件提取前后哈希不变。
- 1424129 的 cProfile 提示大输入 torch.empty 和 empty_like 耗时明显。1424346 尝试每例保留 Q、FlashMLA 与 WoA 的临时存储，在下一轮各分配点以相同形状和类型重新写入。第二次同名申请回退分配，按例释放，记录持有的字节数。保留每轮重载、同步、回放、清缓存等原协议。在正常服务中分配器会自然复用内存，需分开评价。
- SWA 索引融合将 8 路轮转位置、当前写入位置、历史页及无效索引合并为一个 Triton 内核。1424318 单卡 30 项检查通过，包含重复调用及修改后的输入。1424354 独立配对。未改变载荷、广播和 KV 写回顺序。

```bash
bash experiments/cp8_fusion/r7/build.sh proj swz direct
env R7_TEST=proj sbatch experiments/cp8_fusion/r7/smoke.sbatch
env R7_TEST=proj R7_PROJ_LIB=swz sbatch experiments/cp8_fusion/r7/smoke.sbatch
env R7_TEST=proj R7_PROJ_LIB=direct sbatch experiments/cp8_fusion/r7/smoke.sbatch
python3 experiments/cp8_fusion/r7/screen.py --projection build/cp8-1424244.log build/cp8-1424276.log build/cp8-1424299.log --csv docs/results/cp8-r7-proj.csv
python3 experiments/cp8_fusion/r7/isa.py ../replay-bundle/repo/runtime/standalone/dg-three/score.so build/libr7_linear.so build/libr7_static.so build/libr7_pair.so build/libr7_proj.so build/libr7_swz.so build/libr7_direct.so build/libr7_rot.so build/libr7_rotpair.so build/libr7_rotcompact.so
env R7_TEST=wire sbatch experiments/cp8_fusion/r7/smoke.sbatch
env CP8_PAIR=r6final,r7 CP8_R7_REUSE=1 CP8_R7_STATE=1 CP8_CASES=length-32768-v6/layer0,length-131072-v6/layer3,length-524288-v6/layer2,length-4096-v6/layer0,length-32769-v6/layer24,length-4099-v6/layer2,length-8193-v6/layer2,length-16385-v6/layer2,length-4099-v6/layer3,length-65536-v6/layer2 CP8_FIRST_WARM=15 WARM=4 REPS=7 sbatch --time=00:26:00 experiments/cp8_fusion/run.sbatch
env CP8_PAIR=r6final,r7 CP8_R7_WIRE=1 CP8_CASES=length-32768-v6/layer0,length-131072-v6/layer3,length-4096-v6/layer0,length-4099-v6/layer3,length-32769-v6/layer0,length-65536-v6/layer2 CP8_FIRST_WARM=16 WARM=5 REPS=9 sbatch --time=00:18:00 experiments/cp8_fusion/run.sbatch
```

## F. 八卡筛选、预热与同分修复

- R6 九例有效测量为 [1424172](cp8-r7-stages.csv)。524288 L2 的 Score 四段合计中位数 31.548 ms，全链路 59.058 ms。首例 32768 L0 预热 15 次仍不足，迭代 15 至 18 SWA 预取约 34 至 45 ms，19 至 21 缩至 2.5 ms，首例不作性能依据。正式测量保持首例预热 20 次。
- [1424223](cp8-r7-compact.csv) 三例总计 121.617 → 157.450 ms。524288、262144 的计时分块分别有 81/288、63/144 次因第 512 名同分整块重算。131072 原路径。1424407 单卡检查增加非零起点、长度不匹配、非有限值、溢出和同分。1424495 用额外状态缓冲记录同分行，仅对 1 至 32 行重新计算所有键，沿用原 M19 采样和线程数。抽取 1、3、32 行和实际同分行测试通过。1424510 加入按行修复并延迟分配稠密 scratch。
- [1424354](cp8-r7-wire.csv) 六例 61.618 → 60.538 ms。命中的 32768 L0、131072 L3、4096 L0 节省 2.00%、2.31%、5.38%，其余三例未命中。状态 0/96 对 0/96 失败。
- [1424346](cp8-r7-reuse.csv) 十例 157.251 → 152.716 ms，L0 和 L3 合计分别下降 11.93% 和 11.96%，五例 L2 下降 0.23%。状态 4/160 对 5/160 失败，均为 rank 0 的 state['kv'][2][0] 第 0 页。16385 L2 末轮 R7 有 146 字节不同，R6 历史 1423522 该位置也曾有差异，1424502 关闭全部 R7 优化做双路对照。
- 1424426 和 1424449 单卡脚本变量冲突导致测量中止。修正后 1424459 测 WqB、WoA 与重量化，4096 行常规缓存 2.1584 → 2.1437 ms，逐轮 empty_cache 3.1099 → 2.1475 ms。2049 行分别节省 1.12% 和 23.99%，1024 行为 2.12% 和 1.95%。1424483 八卡两侧都仅在换例时清缓存。各轮继续重新加载、计时及检查。常规缓存结果单列。

```bash
python3 experiments/cp8_fusion/r7_stages.py ../replay-results/fusion-1424172 --csv docs/results/cp8-r7-stages.csv
bash experiments/cp8_fusion/r7/build.sh select
env R7_HIP_SELECT=1 R7_TEST=edges R7_COMPACT=rotcompact CP8_R7_LIBS=rot,rotpair sbatch experiments/cp8_fusion/r7/smoke.sbatch
env R7_TEST=cache sbatch --output=build/r7cache-%j.log experiments/cp8_fusion/r7/smoke.sbatch
env CP8_PAIR=r6final,r7 CP8_R7_REUSE=1 CP8_R7_KEEP_CACHE=1 CP8_R7_STATE=1 CP8_CASES=length-32768-v6/layer0,length-131072-v6/layer3,length-524288-v6/layer2,length-4096-v6/layer0,length-32769-v6/layer24,length-4099-v6/layer2,length-8193-v6/layer2,length-16385-v6/layer2,length-4099-v6/layer3,length-65536-v6/layer2 CP8_FIRST_WARM=20 WARM=5 REPS=9 sbatch --time=00:36:00 experiments/cp8_fusion/run.sbatch
env CP8_PAIR=r6final,r7 CP8_R7_STATE=1 CP8_CASES=length-16385-v6/layer2,length-4099-v6/layer2,length-8193-v6/layer2 CP8_FIRST_WARM=20 WARM=5 REPS=9 sbatch --time=00:18:00 experiments/cp8_fusion/run.sbatch
env CP8_PAIR=r6final,r7 CP8_R7_COMPACT=1 CP8_R7_REPAIR=1 CP8_R7_LAZY=1 CP8_R7_STATE=1 CP8_CASES=length-524288-v6/layer2,length-262144-v6/layer2,length-131072-v6/layer2 CP8_FIRST_WARM=20 WARM=5 REPS=9 sbatch --time=00:22:00 experiments/cp8_fusion/run.sbatch
```

## G. 按行修复与第 0 页定位

- [1424510](cp8-r7-repair.csv) 长 L2 三例 120.677 → 116.942 ms。524288 从 59.217 降至 54.891 ms。262144 从 35.932 升至 36.642 ms。初版延迟分配把容量当成分块实际行数，未命中。计时轮 432 个分块全部压缩，无整块回退。81 和 63 个同分分块各只需对 1 至 3 行重算。131072 仍走原路径。
- [1424555](cp8-r7-lazy.csv) 修正延迟分配判断。M19 的容量分别为 1113、2227，实际均分成 1024、2048 行。524288 层 2 为 59.727 → 53.388 ms，262144 层 2 为 36.353 → 35.068 ms，各 9 轮均快。计时轮八卡的最大 PyTorch 已分配显存分别降低 792、730 MiB。两例状态检查均通过，独立回放有输出差异，与采集参考的最大绝对误差分别均为 0.046875 和 0.03125。
- [1424483](cp8-r7-warm-reuse.csv) 保留分配器缓存十例，140.728 → 140.660 ms，降幅 0.05%，工作区复用的收益高度依赖清缓存方式。两侧状态各失败 5、6 次。
- [1424502](cp8-r7-null.csv) 未启用 R7 优化的同版配对，三例状态各 5/48 失败，均在 rank 0 的 state['kv'][2][0]。独立回放输出也可不同。[1424543](cp8-r7-kv.csv) 采集 R6 四例八卡物理索引。4099、8193、16385 的压缩写入分别每卡有 2050、4097、8193 个槽位 0。源码 _low_ratio_compress_torch 将无效负位置映射到 0。三例的重映射前物理索引和最终 c2_sparse_page_indices 均未引用前 128 个槽位。16384 对照无槽位 0 写入。该证据支持无效槽位重复写入的解释，不能据此跳过状态检查或推定其它输入的结果。诊断作业不纳入性能统计。

```bash
env CP8_PAIR=r6final,r7 CP8_R7_COMPACT=1 CP8_R7_REPAIR=1 CP8_R7_LAZY=1 CP8_R7_STATE=1 CP8_CASES=length-524288-v6/layer2,length-262144-v6/layer2 CP8_FIRST_WARM=20 WARM=5 REPS=9 sbatch --time=00:22:00 experiments/cp8_fusion/run.sbatch
env CP8_VARIANT=r6final CP8_R7_KV=1 CP8_R7_STATE=1 CP8_CASES=length-16385-v6/layer2,length-4099-v6/layer2,length-8193-v6/layer2,length-16384-v6/layer2 WARM=1 REPS=1 sbatch --time=00:12:00 experiments/cp8_fusion/run.sbatch
python3 experiments/cp8_fusion/r7/kv.py ../replay-results/fusion-1424543 docs/results/cp8-r7-kv.csv
```

## H. 非整齐分块和单请求分页元数据

- 1424608 单卡检查 130000 列、1920 和 1908 行。尾块列与行均开启边界保护，分组 8，跨步分配，M19 用 1024 线程、4096 采样。同分修复后 9.066 → 8.958 ms、9.046 → 8.728 ms。1424622 检查 260000 L2 八卡。
- 单请求分页元数据将查询位置、实际长度、SWA 地址映射、窗口与偏移量写入同一 int32 存储。八卡 1424586 在 c0_combined_indices 首次对比失败，1424612 确认 HCU 路径在未使用列写零，Triton 通用路径写 -1。修正后只在 HCU 组件启用时进入，1424629 重测，保持所有字段检查。

```bash
bash experiments/cp8_fusion/r7/build.sh tails
env R7_HIP_SELECT=1 R7_TEST=edges R7_COMPACT=tails CP8_R7_LIBS=rot,rotpair sbatch experiments/cp8_fusion/r7/smoke.sbatch
env CP8_PAIR=r6final,r7 CP8_R7_COMPACT=1 CP8_R7_REPAIR=1 CP8_R7_LAZY=1 CP8_R7_TAILS=1 CP8_R7_STATE=1 CP8_CASES=length-260000-v6/layer2 CP8_FIRST_WARM=20 WARM=5 REPS=9 sbatch --time=00:22:00 experiments/cp8_fusion/run.sbatch
env CP8_PAIR=r6final,r7 CP8_R7_META=1 CP8_CASES=length-32768-v6/layer0,length-4099-v6/layer3 WARM=1 REPS=1 sbatch --time=00:10:00 experiments/cp8_fusion/run.sbatch
env CP8_PAIR=r6final,r7 CP8_R7_META=1 CP8_R7_STATE=1 CP8_CASES=length-32768-v6/layer0,length-131072-v6/layer3,length-4096-v6/layer0,length-4099-v6/layer3,length-32769-v6/layer0,length-65536-v6/layer2 CP8_FIRST_WARM=20 WARM=5 REPS=9 sbatch --time=00:26:00 experiments/cp8_fusion/run.sbatch
```

## I. 首次全量组合筛选和额外验证

- 1424622 的 260000 L2 为 33.094 → 32.587 ms，144 个分块全部命中。1424629 的单请求元数据在 32768、4096 L0 节省 3.62%、7.01%。
- 1424638 阵列的 0、4 分片 1424649、1424653 在 1024 和 1025 行的未使用 C0 列发现任意旧值。HCU 并非总是填零，修正前述判断。新增双预填校验，分别用 305419896 和 -12345678 预填，要求原 HCU 对有效区按位写出一致的索引与长度，其余位置保留预填。R7 为未使用列写零。重跑 1424674 的两个分片均通过。
- [A 组](cp8-r7-a.csv) 64 例，676.109 → 620.206 ms，下降 8.27%，墙钟下降 8.23%，58 例更快。状态失败 5 对 4，最大采集差异均 2.78125。A 组只用于筛选，6 个完整原分片和 2 个复测分片，未拼接分片内部结果。最终组合独立测试。
- [1424704](cp8-r7-rows.csv) 同版双路七例。4195 个有效行最大差异 0.0390625，293 个补齐行最大 2.140625。分组比较在计时外另存，检查 max(real,pad) 恢复原指标。回放有 sparse_prefill_cache 时用其真实查询数，单请求 CP 否则按轮转规则，无法确定时全数计入有效行。
- [1424720](cp8-r7-pages.csv) HIP 直接统计每页索引计数，沿用原始 all-reduce 后用 4 个 wave 作有序扫描，固定容量时与 nonzero_static 逐项比较。8 例 70.249 → 68.731 ms，命中的 3 例节省 5.46%、8.74%、8.97%。
- 1424672 两版三段预取均逐位一致。1024×262144 由 8.412 ms 变为 12.552、10.830 ms，压缩版含选择 13.116 ms。两段压缩版 179 个 VGPR、16 KiB LDS，三段压缩版 207 个 VGPR、24 KiB，均无寄存器溢出。[静态计数](cp8-r7-isa-pipeline.csv)包含两种 vmcnt 等待深度、尾块及基数选择。
- K128 的 [216 组投影](cp8-r7-proj128.csv) 1424755、1424761 均逐位一致。4096 行寄存器预取最快 WqB 1.971、WoA 0.943 ms，仍慢于 1.255、0.735 ms。K128 直接写 LDS 也未超过原实现。

```bash
env CP8_PAIR=r6final,r7 CP8_R7_STATE=1 CP8_R7_WIRE=1 CP8_R7_META=1 CP8_R7_REUSE=1 CP8_R7_COMPACT=1 CP8_R7_REPAIR=1 CP8_R7_LAZY=1 CP8_SHARDS=8 CP8_FIRST_WARM=20 WARM=5 REPS=9 sbatch --time=00:45:00 --array=0-7 experiments/cp8_fusion/run.sbatch
env CP8_PAIR=r6final,r7 CP8_R7_STATE=1 CP8_R7_WIRE=1 CP8_R7_META=1 CP8_R7_REUSE=1 CP8_R7_COMPACT=1 CP8_R7_REPAIR=1 CP8_R7_LAZY=1 CP8_SHARDS=8 CP8_FIRST_WARM=20 WARM=5 REPS=9 sbatch --time=00:45:00 --array=0,4 experiments/cp8_fusion/run.sbatch
python3 experiments/cp8_fusion/r7/results.py 1424676 1424650 1424651 1424652 1424674 1424654 1424655 1424638 --full --csv docs/results/cp8-r7-a.csv
bash experiments/cp8_fusion/r7/build.sh triple2 triple3 tripcompact pages wide dw
env R7_HIP_SELECT=1 R7_TEST=edges R7_COMPACT=tripcompact CP8_R7_LIBS=triple2,triple3 sbatch experiments/cp8_fusion/r7/smoke.sbatch
python3 experiments/cp8_fusion/r7/isa.py build/libr7_rot.so build/libr7_rotcompact.so build/libr7_tails.so build/libr7_select.so build/libr7_triple2.so build/libr7_triple3.so build/libr7_tripcompact.so
env CP8_PAIR=r6final,r7 CP8_R7_ROWS=1 CP8_R7_STATE=1 CP8_CASES=length-32769-v6/layer2,length-65539-v6/layer2,length-32769-v6/layer3,length-65539-v6/layer3,length-262147-v6/layer3,length-32769-v6/layer0,length-4099-v6/layer2 WARM=3 REPS=5 sbatch --time=00:18:00 experiments/cp8_fusion/run.sbatch
env CP8_PAIR=r6final,r7 CP8_R7_PAGES=1 CP8_R7_STATE=1 CP8_R7_ROWS=1 CP8_CASES=length-32769-v6/layer24,length-4096-v6/layer24,length-524288-v6/layer24,length-4099-v6/layer2,length-32768-v6/layer2,length-32769-v6/layer3,length-131072-v6/layer3,length-4096-v6/layer0 CP8_FIRST_WARM=20 WARM=5 REPS=9 sbatch --time=00:32:00 experiments/cp8_fusion/run.sbatch
env R7_TEST=proj R7_PROJ_LIB=wide sbatch experiments/cp8_fusion/r7/smoke.sbatch
env R7_TEST=proj R7_PROJ_LIB=dw sbatch experiments/cp8_fusion/r7/smoke.sbatch
python3 experiments/cp8_fusion/r7/screen.py --projection build/cp8-1424755.log build/cp8-1424761.log --csv docs/results/cp8-r7-proj128.csv
env CP8_PAIR=r6final,r7 CP8_R7_PAGES=1 CP8_R7_META=1 CP8_R7_GEOMETRY=1 CP8_R7_STATE=1 CP8_R7_ROWS=1 CP8_CASES=length-32769-v6/layer24,length-4096-v6/layer24,length-524288-v6/layer24,length-4099-v6/layer2,length-32768-v6/layer2,length-32769-v6/layer3,length-131072-v6/layer3,length-4096-v6/layer0 CP8_FIRST_WARM=1 WARM=1 REPS=1 sbatch --time=00:12:00 experiments/cp8_fusion/run.sbatch
```

## J. 页号写回、寄存器选择和压力诊断

- [1424851](cp8-r7-publish.csv) 在 512 个线程内用 wave 内 shuffle 和跨 wave LDS 双调 排序，写出页号和可选原始索引，消去排序输出与 int64 转换。长 L2 三例 129.703 → 120.786 ms，27/27 轮更快，576 个块全部命中，包含压缩和末行修复的总收益。无整块回退。
- 1424892 与 1424925 单卡验证每页计数、静态列表、两种槽位类型和非连续输出。寄存器基数选择和 M19 及 Torch 比较。对 4096 行、8192/16384/32768 列，512 线程 0.413/0.800/1.716 ms，M19 0.724/1.169/2.011 ms。65536 列 1024 线程 6.791 对 2.246 ms，[私有段](cp8-r7-isa-additional.csv) 120 字节，不选。1424928 为中等宽度真实八卡试验，短行与同分行走原选择器。
- B 组 1424800 的分片 0（1424809）在 260000 L0 的 R7 首次校验中断，rank 2 的 FlashMLA 到 WoA 有 5424 个 INT8 元素、1 个尺度不同，最大值与归一化均相同。失败分片不计入性能，1424905 为完整分片重测。另有保留缓存的 1424803。对齐假设没有定论。1424879 和 1424880 分别用 256 字节对齐、原有连续布局，在 260000、130000、32768 L0 做压力复测。每组两版各 8 卡，3 例各 32 次同输入调用，共 3072 次，比较原算子输出、重复打包和融合打包，未复现上述异常。所有正式组继续使用原始逐位校验。

```bash
env CP8_PAIR=r6final,r7 CP8_R7_STATE=1 CP8_R7_WIRE=1 CP8_R7_META=1 CP8_R7_REUSE=1 CP8_R7_COMPACT=1 CP8_R7_REPAIR=1 CP8_R7_LAZY=1 CP8_R7_TAILS=1 CP8_R7_ROWS=1 CP8_R7_PAGES=1 CP8_SHARDS=8 CP8_FIRST_WARM=20 WARM=5 REPS=9 sbatch --time=00:45:00 --array=0-7 experiments/cp8_fusion/run.sbatch
env CP8_PAIR=r6final,r7 CP8_R7_STATE=1 CP8_R7_WIRE=1 CP8_R7_META=1 CP8_R7_REUSE=1 CP8_R7_COMPACT=1 CP8_R7_REPAIR=1 CP8_R7_LAZY=1 CP8_R7_TAILS=1 CP8_R7_ROWS=1 CP8_R7_PAGES=1 CP8_R7_KEEP_CACHE=1 CP8_SHARDS=8 CP8_FIRST_WARM=20 WARM=5 REPS=9 sbatch --time=00:45:00 --array=0-7 experiments/cp8_fusion/run.sbatch
env CP8_PAIR=r6final,r7 CP8_R7_STATE=1 CP8_R7_WIRE=1 CP8_R7_META=1 CP8_R7_REUSE=1 CP8_R7_COMPACT=1 CP8_R7_REPAIR=1 CP8_R7_LAZY=1 CP8_R7_TAILS=1 CP8_R7_ROWS=1 CP8_R7_PAGES=1 CP8_SHARDS=8 CP8_FIRST_WARM=20 WARM=5 REPS=9 sbatch --time=00:45:00 --array=0 experiments/cp8_fusion/run.sbatch
bash experiments/cp8_fusion/r7/build.sh publish dense
env CP8_PAIR=r6final,r7 CP8_R7_COMPACT=1 CP8_R7_REPAIR=1 CP8_R7_LAZY=1 CP8_R7_TAILS=1 CP8_R7_PUBLISH=1 CP8_R7_ROWS=1 CP8_R7_STATE=1 CP8_CASES=length-524288-v6/layer2,length-262144-v6/layer2,length-260000-v6/layer2 CP8_FIRST_WARM=20 WARM=5 REPS=9 sbatch --time=00:22:00 experiments/cp8_fusion/run.sbatch
env CP8_PAIR=r6final,r7 CP8_R7_STATE=1 CP8_R7_WIRE=1 CP8_R7_META=1 CP8_R7_REUSE=1 CP8_R7_COMPACT=1 CP8_R7_REPAIR=1 CP8_R7_LAZY=1 CP8_R7_TAILS=1 CP8_R7_ROWS=1 CP8_R7_PAGES=1 CP8_R7_STRESS=32 CP8_CASES=length-260000-v6/layer0,length-130000-v6/layer0,length-32768-v6/layer0 WARM=1 REPS=2 sbatch --time=00:16:00 experiments/cp8_fusion/run.sbatch
env CP8_PAIR=r6final,r7 CP8_R7_STATE=1 CP8_R7_WIRE=1 CP8_R7_META=1 CP8_R7_REUSE=1 CP8_R7_COMPACT=1 CP8_R7_REPAIR=1 CP8_R7_LAZY=1 CP8_R7_TAILS=1 CP8_R7_ROWS=1 CP8_R7_PAGES=1 CP8_R7_ALIGN=1 CP8_R7_STRESS=32 CP8_CASES=length-260000-v6/layer0,length-130000-v6/layer0,length-32768-v6/layer0 WARM=1 REPS=2 sbatch --time=00:16:00 experiments/cp8_fusion/run.sbatch
env R7_TEST=dense sbatch experiments/cp8_fusion/r7/smoke.sbatch
env CP8_PAIR=r6final,r7 CP8_R7_DENSE=1 CP8_R7_STATE=1 CP8_R7_ROWS=1 CP8_CASES=length-32768-v6/layer2,length-65536-v6/layer2,length-16384-v6/layer2 CP8_FIRST_WARM=20 WARM=5 REPS=9 sbatch --time=00:20:00 experiments/cp8_fusion/run.sbatch
python3 experiments/cp8_fusion/r7/isa.py build/libr7_dense.so build/libr7_pages.so build/libr7_publish.so build/libr7_wide.so build/libr7_dw.so
```

## K. 量化和 SWA 跨 wave 读写

- [B 组保留缓存](cp8-r7-b-warm.csv) 1424803，593.445 → 565.744 ms（4.67%），57 例更快。B 组正常清缓存的分片 0 复跑 1424905 在 65536 L0 的 rank 1 再现 7383 个 INT8、2 个尺度不同。A、B 均为筛选，不能作为最终验收。
- [1424928](cp8-r7-dense.csv) 实际未命中驻留选择。补上真正的入口后，[1424992](cp8-r7-resident.csv) 的三例 L2 全链路由 50.389 增至 52.875 ms，27 次全慢。保留实验，关闭此选项。
- Lightop 量化同输入测试 1424967 和 1424978 覆盖 1280、5120、8192 列。八例 [Triton 缓存](cp8-r7-quant.csv) 1424962 从 70.687 到 69.922 ms，下降 1.08%。[HIP](cp8-r7-hipquant.csv) 1425015 从 70.593 到 68.718，下降 2.66%，8 例更快，68/72 轮胜出。选 HIP。
- 每轮逐位比较原始 BF16 加独立打包与融合输出，1425005 和 1425007 分别在 a02r4n10 和 a02r3n02 复现 R7 的异常。原始重复稳定，同输入融合输出发生变化。索引和长度表基地址模 256 分别为 (28,28) 和 (60,108)。元数据各视图按 256 字节对齐，1425035 和 1425039 在 a02r4n10 和 a02r3n01 均完成 3 例各 4 轮预热和 9 轮测试，每轮 6 次重复检查。
- SWA 逐项读取索引。对齐影响时序的可能性尚待验证。源码最后一个 PV 块略过第 5 个屏障，原先的最终尺度覆盖了对端可能仍在读取的重缩放因子。试用每个 wave 的 1 KiB 槽内单独的 [160,176) 浮点位置，避开 [128,144) 及第 144 号标志位。只在独立库中启用。原始路径的偏移注入对照为 1425087。

```bash
bash experiments/cp8_fusion/r7/build.sh quant split
env CP8_PAIR=r6final,r7 CP8_R7_QUANT=triton CP8_R7_STATE=1 CP8_R7_ROWS=1 CP8_CASES=length-32769-v6/layer24,length-4096-v6/layer24,length-524288-v6/layer24,length-4099-v6/layer2,length-32768-v6/layer2,length-32769-v6/layer3,length-131072-v6/layer3,length-4096-v6/layer0 CP8_FIRST_WARM=20 WARM=5 REPS=9 sbatch --time=00:32:00 experiments/cp8_fusion/run.sbatch
env CP8_PAIR=r6final,r7 CP8_R7_QUANT=hip CP8_R7_STATE=1 CP8_R7_ROWS=1 CP8_CASES=length-32769-v6/layer24,length-4096-v6/layer24,length-524288-v6/layer24,length-4099-v6/layer2,length-32768-v6/layer2,length-32769-v6/layer3,length-131072-v6/layer3,length-4096-v6/layer0 CP8_FIRST_WARM=20 WARM=5 REPS=9 sbatch --time=00:32:00 experiments/cp8_fusion/run.sbatch
env CP8_PAIR=r6final,r7 CP8_R7_STATE=1 CP8_R7_WIRE=1 CP8_R7_META=1 CP8_R7_REUSE=1 CP8_R7_COMPACT=1 CP8_R7_REPAIR=1 CP8_R7_LAZY=1 CP8_R7_TAILS=1 CP8_R7_ROWS=1 CP8_R7_PAGES=1 CP8_R7_STRESS=6 CP8_R7_STRESS_ALL=1 CP8_CASES=length-32768-v6/layer0,length-65536-v6/layer0,length-260000-v6/layer0 WARM=4 REPS=9 sbatch --nodelist=a02r4n10 --time=00:16:00 experiments/cp8_fusion/run.sbatch
env CP8_PAIR=r6final,r7 CP8_R7_STATE=1 CP8_R7_WIRE=1 CP8_R7_META=1 CP8_R7_REUSE=1 CP8_R7_COMPACT=1 CP8_R7_REPAIR=1 CP8_R7_LAZY=1 CP8_R7_TAILS=1 CP8_R7_ROWS=1 CP8_R7_PAGES=1 CP8_R7_STRESS=6 CP8_R7_STRESS_ALL=1 CP8_CASES=length-32768-v6/layer0,length-65536-v6/layer0,length-260000-v6/layer0 WARM=4 REPS=9 sbatch --exclude=a02r4n10 --time=00:16:00 experiments/cp8_fusion/run.sbatch
env CP8_PAIR=r6final,r7 CP8_R7_STATE=1 CP8_R7_WIRE=1 CP8_R7_META=1 CP8_R7_REUSE=1 CP8_R7_COMPACT=1 CP8_R7_REPAIR=1 CP8_R7_LAZY=1 CP8_R7_TAILS=1 CP8_R7_ROWS=1 CP8_R7_PAGES=1 CP8_R7_STRESS_OFFSET=7,7 CP8_R7_STRESS=6 CP8_R7_STRESS_ALL=1 CP8_CASES=length-32768-v6/layer0,length-65536-v6/layer0,length-260000-v6/layer0 WARM=4 REPS=9 sbatch --exclude=f13r4n06 --time=00:16:00 experiments/cp8_fusion/run.sbatch
```

## L. 缩放地址隔离、零边界与稠密工作区

- 1425087 的原核偏移注入通过。1425153 在 a02r2n03 第 7 卡、3828 行的 **R6** 原核发生偏差，全部输入对齐，重复 BF16 与独立打包稳定，融合打包单次有 22090 个 INT8、6 个尺度不同，最大值和 LSE 相同。单靠对齐无法解决。1425160 在 a02r3n02 通过，R7 注入偏移 (60,108) 字节。1425204 另用原始基线与 R7 做独立重复检查。所有压力组均不计入性能。
- [静态计数](cp8-r7-isa-split.csv) 新旧 SWA 的有长度有 sink 路径均 248 VGPR、128 条静态 MMAC、14 条屏障、无 private segment。两份反汇编对比，收尾 ds_write_b32 和 ds_read_b32 立即数从 512 改到 640 字节。动态 LDS 仍为 20480 字节。CSA 也使用 2x2 单趟模板，另编译保存顺序及回放的两个独立库。
- 前缀分桶统一正负零排序键，保存值的位模式仍分别检查。1425174、1425176 覆盖整齐和非整齐形状，SIGNED_ZERO_OK、REJECTION_OK、M19 同分修复通过。
- 层 2 的 4096×16384、32768、65536 临时得分矩阵只在现有连续串行回放的同算例内复用。开启后 [1425192](cp8-r7-arena.csv) 63.566 → 59.121 ms，下降 6.99%，216 次全部命中。关闭后 [1425195](cp8-r7-noarena.csv) 63.526 → 62.660 ms，下降 1.36%。两组在不同节点，均为各自配对到 R6，非同机单一变量配对。

```bash
env CP8_PAIR=r6final,r7 CP8_R7_STATE=1 CP8_R7_WIRE=1 CP8_R7_META=1 CP8_R7_REUSE=1 CP8_R7_COMPACT=1 CP8_R7_REPAIR=1 CP8_R7_LAZY=1 CP8_R7_TAILS=1 CP8_R7_ROWS=1 CP8_R7_PAGES=1 CP8_R7_SPLIT_LDS=1 CP8_R7_STRESS_OFFSET=7,7 CP8_R7_STRESS=6 CP8_R7_STRESS_ALL=1 CP8_CASES=length-32768-v6/layer0,length-65536-v6/layer0,length-260000-v6/layer0 WARM=4 REPS=9 sbatch --exclude=f13r4n06 --time=00:16:00 experiments/cp8_fusion/run.sbatch
env CP8_PAIR=r6final,r7 CP8_R7_STATE=1 CP8_R7_WIRE=1 CP8_R7_META=1 CP8_R7_REUSE=1 CP8_R7_COMPACT=1 CP8_R7_REPAIR=1 CP8_R7_LAZY=1 CP8_R7_TAILS=1 CP8_R7_ROWS=1 CP8_R7_PAGES=1 CP8_R7_SPLIT_LDS=1 CP8_R7_STRESS_OFFSET=15,27 CP8_R7_STRESS=6 CP8_R7_STRESS_ALL=1 CP8_CASES=length-32768-v6/layer0,length-65536-v6/layer0,length-260000-v6/layer0 WARM=4 REPS=9 sbatch --exclude=f13r4n06 --time=00:16:00 experiments/cp8_fusion/run.sbatch
env CP8_PAIR=baseline,r7 CP8_R7_STATE=1 CP8_R7_WIRE=1 CP8_R7_META=1 CP8_R7_REUSE=1 CP8_R7_COMPACT=1 CP8_R7_REPAIR=1 CP8_R7_LAZY=1 CP8_R7_TAILS=1 CP8_R7_ROWS=1 CP8_R7_PAGES=1 CP8_R7_PUBLISH=1 CP8_R7_QUANT=hip CP8_R7_SPLIT_LDS=1 CP8_R7_STRESS=24 CP8_R7_STRESS_ALL=1 CP8_CASES=length-32768-v6/layer0,length-65536-v6/layer0,length-130000-v6/layer0,length-131072-v6/layer0,length-260000-v6/layer0,length-524288-v6/layer0 WARM=3 REPS=9 sbatch --time=00:45:00 experiments/cp8_fusion/run.sbatch
bash experiments/cp8_fusion/r7/build.sh rotcompact tails split_csa split_replay
env R7_HIP_SELECT=1 R7_TEST=compact R7_COMPACT=rotcompact CP8_R7_LIBS=rot sbatch experiments/cp8_fusion/r7/smoke.sbatch
env R7_HIP_SELECT=1 R7_TEST=compact R7_COMPACT=tails CP8_R7_LIBS=rot sbatch experiments/cp8_fusion/r7/smoke.sbatch
python3 experiments/cp8_fusion/r7/isa.py build/libcp8_pack.so build/libr7_split.so build/libr7_rotcompact.so build/libr7_tails.so build/libr7_quant.so
env CP8_PAIR=r6final,r7 CP8_R7_STATE=1 CP8_R7_WIRE=1 CP8_R7_META=1 CP8_R7_REUSE=1 CP8_R7_COMPACT=1 CP8_R7_REPAIR=1 CP8_R7_LAZY=1 CP8_R7_TAILS=1 CP8_R7_ROWS=1 CP8_R7_PAGES=1 CP8_R7_PUBLISH=1 CP8_R7_QUANT=hip CP8_R7_SPLIT_LDS=1 CP8_R7_ARENA=1 CP8_CASES=length-131072-v6/layer2,length-65536-v6/layer2,length-32768-v6/layer2 CP8_FIRST_WARM=20 WARM=5 REPS=9 sbatch --time=00:25:00 experiments/cp8_fusion/run.sbatch
env CP8_PAIR=r6final,r7 CP8_R7_STATE=1 CP8_R7_WIRE=1 CP8_R7_META=1 CP8_R7_REUSE=1 CP8_R7_COMPACT=1 CP8_R7_REPAIR=1 CP8_R7_LAZY=1 CP8_R7_TAILS=1 CP8_R7_ROWS=1 CP8_R7_PAGES=1 CP8_R7_PUBLISH=1 CP8_R7_QUANT=hip CP8_R7_SPLIT_LDS=1 CP8_CASES=length-131072-v6/layer2,length-65536-v6/layer2,length-32768-v6/layer2 CP8_FIRST_WARM=20 WARM=5 REPS=9 sbatch --time=00:25:00 experiments/cp8_fusion/run.sbatch
```

## M. 9fa09a0 组合验证

- 1425204 完成 6 例 SWA 的 576 组比较，包含 13824 次同输入额外重复，未见打包、尺度、最大值或 LSE 不一致。1425035、1425039、1425087、1425160 日志各有 624 组重复检查。保留 1425153 的原库失败记录。
- 9fa09a0 编译的最后两个库 split_csa、split_replay 的 SHA256 分别为 a918bf139176d69183ff0e05acf2d234c0ceebf6d8f13536367beefe5f14d26f、a1073f6f74e35999dbed73f6981072bb1529ac1fdb1e317a8a320e125bceae06。原始冻结 FlashMLA 库及运行包 Score 再次校验通过。
- 正常 R6 对照 1425394，分片 0 至 7 的作业号 1425404,1425405,1425406,1425407,1425408,1425409,1425410,1425394。原始对照 1425401。保留分配器缓存的 R6 配对 1425415。当前三组使用同一源码和库，首例预热 20，其余 5，测量 9。

```bash
bash experiments/cp8_fusion/r7/final.sh r6final
bash experiments/cp8_fusion/r7/final.sh baseline
bash experiments/cp8_fusion/r7/final.sh warm
```

## N. 第一组 64 例和补充实验

- [1425394](cp8-r7-final.csv) 完整 8 个分片、512 份逐卡文件。R6 682.275 → R7 598.466 ms，下降 12.28%，64/64 例、568/576 轮更快。墙钟 684.838 → 601.075 ms。L0、L2、L3、L24 降幅为 25.34%、5.90%、17.63%、6.82%。长 L2 接受 576 块，189 块同分修复共 297 行，整块回退为 0。
- 有效行 852366、补齐 514，两侧对采集及配对的最大误差分别均为 0.05078125 和 2.78125。L0、L24 有效行对采集和配对完全一致。状态检查各 1024 次，R6 失败 5 次（4099、8193 各 2 次，16385 一次），R7 失败 4 次（4099、8193 各 2 次）。均为层 2、第 0 卡、第 0 页。校验额外检查差异位置，不替代原判定。
- 2000 次每例内配对重采样的 2.5% 和 97.5% 分位为 12.132%、12.478%。逐一去掉 1 例的降幅范围为 12.034% 至 12.751%。
- [1425477](cp8-r7-requant.csv) WoA 输出 8192 列另测重量化，7 个尺寸逐位一致，HIP 均慢于 R6 该处使用的 Triton，保留 R6。与 Lightop 量化替换的结论分别适用于不同入口。
- [1425525](cp8-r7-bounds.csv) 48 组前缀长度和容量，4 组 8192 前缀加宽度的 1/16 容量触发保护，其余逐项通过集合比较。最长的 1024×262144 形状可由 9.274 到 9.134 ms，65536 列对原始选择的最大收益约 0.07 ms。这是单卡随机输入。原始基线配对分片号为 1425432,1425501,1425519,1425520,1425521,1425522,1425523,1425401。

```bash
python3 experiments/cp8_fusion/r7/results.py 1425404 1425405 1425406 1425407 1425408 1425409 1425410 1425394 --release r6final --csv docs/results/cp8-r7-final.csv
python3 experiments/cp8_fusion/r7/stability.py docs/results/cp8-r7-final.csv
env R7_TEST=quant CP8_R7_QUANT=hip sbatch experiments/cp8_fusion/r7/smoke.sbatch
env R7_TEST=bounds sbatch experiments/cp8_fusion/r7/smoke.sbatch
```

## O. 原始基线和单独运行

- [1425401](cp8-r7-baseline.csv) 全部八个分片完成。原始 baseline 869.155 → R7 591.956 ms，下降 31.89%，64 例、576 轮全部更快。墙钟 871.852 → 594.353 ms。R7 对采集的有效行最大误差与原版均为 0.05078125。补齐行两侧分别为 2.78125 和 2.85107421875。后者为 1425501 的 262147 L2，预热轮序号 1，第 0、2、4 卡，每卡 8 行含 3 个有效行，对应有效行最大差异不超过 0.017578125。KV 状态为 4 和 5 次失败，范围同前。1425625 为关闭全部 R7 优化后的补齐行复查。
- 1425593 单独运行 r7final，层 0、2、3、24 共 4 例各 8 卡，2 次预热和 3 次迭代，共 160 份迭代记录，正式开关与配对一致，命中预期且输出均有限，所有状态检查通过。只核对入口。

```bash
python3 experiments/cp8_fusion/r7/results.py 1425432 1425501 1425519 1425520 1425521 1425522 1425523 1425401 --release baseline --csv docs/results/cp8-r7-baseline.csv
env CP8_PAIR=r6final,r7 CP8_R7_ROWS=1 CP8_R7_STATE=1 CP8_CASES=length-262147-v6/layer2,length-65539-v6/layer2,length-32769-v6/layer2 WARM=6 REPS=24 sbatch --time=00:23:00 experiments/cp8_fusion/run.sbatch
env CP8_VARIANT=r7final CP8_CASES=length-32768-v6/layer0,length-524288-v6/layer2,length-32769-v6/layer3,length-4096-v6/layer24 WARM=2 REPS=3 sbatch --time=00:20:00 experiments/cp8_fusion/run.sbatch
```

## P. 保留缓存、逐行追踪和额外试验

- [1425415](cp8-r7-warm.csv) 原始分片 1425541,1425542,1425543,1425592,1425626,1425627,1425628,1425415。保留缓存时 595.727 → 554.965 ms，下降 6.84%，63 例更快，561/576 轮更快。260000 L2 慢 0.070 ms。状态检查 4 / 6 失败，均为前三组记录的 KV 页。三组各 512 份原始 JSON 经过 verify.py 复算，CSV 全部一致。仅看测量轮，三组对照与 R7 全部为有效行最大 0.05078125、补齐行最大 2.78125。
- [1425625](cp8-r7-pad.csv) 关闭所有优化的 R6 双路短尾对照，有效行最大配对差异 0.03515625、补齐行 1.189453125。1425710 使用原始基线对 R7 做 262147 L2 逐行追踪。两侧对采集均达到有效行 0.017578125、补齐行 3.0205078125。重复同输入也有注意力输出和 LSE 差异。逐行检查从未用于计时。
- 1425724 使用 24576（262144 列）或 20480（其余长列）个前缀键，容量按 n/16，单流复用一个缓冲区。1425730 只复用，不改容量。1425824 对相同输入额外采集 R6 与 R7 写入槽和物理索引。以上是补充试验，均与三组正式记录分开。

```bash
python3 experiments/cp8_fusion/r7/results.py 1425541 1425542 1425543 1425592 1425626 1425627 1425628 1425415 --release warm --csv docs/results/cp8-r7-warm.csv
python3 experiments/cp8_fusion/r7/verify.py
python3 experiments/cp8_fusion/r7/stability.py docs/results/cp8-r7-{final,baseline,warm}.csv
env CP8_PAIR=baseline,r7 CP8_R7_STATE=1 CP8_R7_WIRE=1 CP8_R7_META=1 CP8_R7_REUSE=1 CP8_R7_COMPACT=1 CP8_R7_REPAIR=1 CP8_R7_LAZY=1 CP8_R7_TAILS=1 CP8_R7_ROWS=1 CP8_R7_PAGES=1 CP8_R7_PUBLISH=1 CP8_R7_QUANT=hip CP8_R7_SPLIT_LDS=1 CP8_R7_ARENA=1 CP8_R7_SPLIT_CSA=1 CP8_TAIL=1 CP8_CASES=length-262147-v6/layer2 WARM=5 REPS=18 sbatch --time=00:20:00 experiments/cp8_fusion/run.sbatch
python3 experiments/cp8_fusion/r7/tail.py ../replay-results/fusion-1425710
env CP8_PAIR=r6final,r7 CP8_R7_STATE=1 CP8_R7_WIRE=1 CP8_R7_META=1 CP8_R7_REUSE=1 CP8_R7_COMPACT=1 CP8_R7_REPAIR=1 CP8_R7_LAZY=1 CP8_R7_TAILS=1 CP8_R7_ROWS=1 CP8_R7_PAGES=1 CP8_R7_PUBLISH=1 CP8_R7_QUANT=hip CP8_R7_SPLIT_LDS=1 CP8_R7_ARENA=1 CP8_R7_SPLIT_CSA=1 CP8_R7_BAND=both CP8_CASES=length-524288-v6/layer2,length-262144-v6/layer2,length-260000-v6/layer2 CP8_FIRST_WARM=20 WARM=5 REPS=9 sbatch --time=00:28:00 experiments/cp8_fusion/run.sbatch
env CP8_PAIR=r6final,r7 CP8_R7_STATE=1 CP8_R7_WIRE=1 CP8_R7_META=1 CP8_R7_REUSE=1 CP8_R7_COMPACT=1 CP8_R7_REPAIR=1 CP8_R7_LAZY=1 CP8_R7_TAILS=1 CP8_R7_ROWS=1 CP8_R7_PAGES=1 CP8_R7_PUBLISH=1 CP8_R7_QUANT=hip CP8_R7_SPLIT_LDS=1 CP8_R7_ARENA=1 CP8_R7_SPLIT_CSA=1 CP8_R7_BAND=pool CP8_CASES=length-524288-v6/layer2,length-262144-v6/layer2,length-260000-v6/layer2 CP8_FIRST_WARM=20 WARM=5 REPS=9 sbatch --time=00:28:00 experiments/cp8_fusion/run.sbatch
env CP8_PAIR=r6final,r7 CP8_R7_STATE=1 CP8_R7_WIRE=1 CP8_R7_META=1 CP8_R7_REUSE=1 CP8_R7_COMPACT=1 CP8_R7_REPAIR=1 CP8_R7_LAZY=1 CP8_R7_TAILS=1 CP8_R7_ROWS=1 CP8_R7_PAGES=1 CP8_R7_PUBLISH=1 CP8_R7_QUANT=hip CP8_R7_SPLIT_LDS=1 CP8_R7_ARENA=1 CP8_R7_SPLIT_CSA=1 CP8_R7_KV=1 CP8_CASES=length-16385-v6/layer2,length-4099-v6/layer2,length-8193-v6/layer2,length-16384-v6/layer2 WARM=1 REPS=1 sbatch --time=00:15:00 experiments/cp8_fusion/run.sbatch
```

## Q. 候选区与第 0 页双路核对

- [1425824](cp8-r7-kv-pair.csv) 四个 L2 对照的计数与最小物理槽在 R6 和 R7 间完全相同。三例存在第 0 页状态差异的长度上，重映射与最终页号均未引用前 128 槽。
- [1425724](cp8-r7-band-both.csv) 缩容加单流复用三例 129.090 → 116.885 ms，下降 9.45%。[1425730](cp8-r7-band-pool.csv) 保持容量并复用三例 128.959 → 116.277 ms，下降 9.83%。两组分别 576/576 分块命中，27/27 轮更快，两侧有效行峰值 0.046875，双方状态检查无失败。1425394 的同三例 128.347 → 118.558 ms，下降 7.63%。由于跨组节点不同，另在同一对照中直接比较两个 R7 版本。
- 1425927 清缓存，1425930 保留缓存。两侧同一正式配置，实验侧额外复用 Score 前缀、候选分值和原始索引缓冲，新增持有量约 358、384、320 MiB。逐轮核对除 band 和 reuse_band 外的所有命中及 R6 调度一致。

```bash
python3 experiments/cp8_fusion/r7/kv.py ../replay-results/fusion-1425824 docs/results/cp8-r7-kv-pair.csv
python3 experiments/cp8_fusion/r7/results.py 1425724 --details --csv docs/results/cp8-r7-band-both.csv
python3 experiments/cp8_fusion/r7/results.py 1425730 --details --csv docs/results/cp8-r7-band-pool.csv
env CP8_PAIR=r7control,r7 CP8_R7_STATE=1 CP8_R7_WIRE=1 CP8_R7_META=1 CP8_R7_REUSE=1 CP8_R7_COMPACT=1 CP8_R7_REPAIR=1 CP8_R7_LAZY=1 CP8_R7_TAILS=1 CP8_R7_ROWS=1 CP8_R7_PAGES=1 CP8_R7_PUBLISH=1 CP8_R7_QUANT=hip CP8_R7_SPLIT_LDS=1 CP8_R7_ARENA=1 CP8_R7_SPLIT_CSA=1 CP8_R7_BAND=pool CP8_CASES=length-524288-v6/layer2,length-262144-v6/layer2,length-260000-v6/layer2 CP8_FIRST_WARM=20 WARM=5 REPS=15 sbatch --time=00:28:00 experiments/cp8_fusion/run.sbatch
env CP8_PAIR=r7control,r7 CP8_R7_STATE=1 CP8_R7_WIRE=1 CP8_R7_META=1 CP8_R7_REUSE=1 CP8_R7_COMPACT=1 CP8_R7_REPAIR=1 CP8_R7_LAZY=1 CP8_R7_TAILS=1 CP8_R7_ROWS=1 CP8_R7_PAGES=1 CP8_R7_PUBLISH=1 CP8_R7_QUANT=hip CP8_R7_SPLIT_LDS=1 CP8_R7_ARENA=1 CP8_R7_SPLIT_CSA=1 CP8_R7_BAND=pool CP8_CASES=length-524288-v6/layer2,length-262144-v6/layer2,length-260000-v6/layer2 CP8_FIRST_WARM=20 CP8_R7_KEEP_CACHE=1 WARM=5 REPS=15 sbatch --time=00:28:00 experiments/cp8_fusion/run.sbatch
```

## R. 终选

- [1425927](cp8-r7-band-ab.csv) 逐轮清缓存，正式 R7 与额外复用候选区直接配对，120.464 → 117.413 ms，45/45 轮更快。[1425930](cp8-r7-band-ab-warm.csv) 保留缓存，110.986 → 111.038 ms，18/45 轮更快。两组均完整完成，共 1920 个分块全部命中。两侧有效行最大差异 0.046875，各组均无状态失败。第 0 轮预热先运行的一侧创建共享工作区，复核脚本单独验证第一次分配与第二侧的 8 个复用标记，后续轮数逐项核对。
- 额外持有 320 至 384 MiB，只在逐轮清缓存的三例上有稳定收益。保留实验开关。选用 `9fa09a0` 的计算路径，`7b19b7a` 提供独立 `r7final` 入口与正式复算，后续候选区试验未进入配方。已完成全部提交作业。[主报告](cp8-r7.md) 保留三组完整八卡 64 例的独立统计、失败边界和调度条件。

```bash
python3 experiments/cp8_fusion/r7/results.py 1425927 --details --csv docs/results/cp8-r7-band-ab.csv
python3 experiments/cp8_fusion/r7/results.py 1425930 --details --csv docs/results/cp8-r7-band-ab-warm.csv
```
