# CP8 第八轮进度与恢复

## 恢复索引

2026-12-16 02 时 36 分。R8 已完成。推荐 G，计算代码 8a5365f，CP8_VARIANT=r8final。三组 64 例验收数据见 915f38a。主指标降 12.87%，长 Full 五例降 16.21%，L24 降 26.48%。清缓存相对 R7 降 12.36%，相对原始版降 40.18%。第 0 页与非确定性限制见[最终报告](cp8-r8.md#正确性专项复查)。F 的三组验收存于 5234160。

1. 工作分支 opt/cp8-fusion-r8。三组正式测试共 24 个八卡分片和 9 项 G 诊断均已结束。下列命令用于核验已有结果，无需重新提交作业。
2. RAW_IDS 按任务编号 0 至 7 排列。下方默认复算保留缓存组，清缓存和原始基线的原始编号见文末。
3. [复现与核验](cp8-r8.md#复现与核验)列出全部步骤。正式结果文件名带 G，未标版本的三组表属于 F。

```bash
git status -sb
sacct -j 1434480,1434482,1434484,1434492,1434493,1434495,1434501,1434504,1434505,1434519,1434683,1434764 -X -n -P -o JobID,JobIDRaw,State,NodeList,Elapsed
RAW_IDS="1434486 1434487 1434488 1434580 1434581 1434582 1434628 1434480"
python3 experiments/cp8_fusion/r8/accept.py $RAW_IDS --mode warm --verify docs/results/cp8-r8-warmG.csv
python3 experiments/cp8_fusion/r8/release.py docs/results/cp8-r8-{warm,clean,baseline}G.csv
```

工作目录 FlashMLA-HCU/build/8rank-baseline/source，分支 opt/cp8-fusion-r8。起点 f5d1fdfa2e0619eeda96a115349d4e601435bdb8，已核对本地和 origin/opt/cp8-fusion-r7。保留默认库和旧分支。

## 预设统计范围

- 主指标为保留分配器缓存的同节点 R7 对 R8，64 例最慢卡 GPU 事件逐轮取最大，每例 9 轮取中位数后求和。另测清缓存组和 2bfb081 原始基线。首例预热 20，其他 5。保留所有慢例。降幅按本组时间计算。
- Full 长序列按前述专项的 130000、131072、260000、262144、524288 五个 L2 大行数请求统计，另列全体 L2、含 262147 尾块的所有 N≥130000 L2。Reindexer 为全部 16 个 L24。目标依次为整体 10%、Full 长序列 15%、Reindexer 20%。
- 保留有效行、补齐行、首轮及末轮持久状态对照和原有首轮核验。R7 已知异常的具体页、槽位、请求和误差均要复核。按原断言报告。
- 作业日志 build/cp8-编号.log，数据 ../replay-results/fusion-编号/。恢复时先核对 Git 状态、sacct 和实际结果文件。

## 起步

已读项目恢复索引、版本说明、历轮融合结果和 R7 实验记录。1428776 为 10 例 R7 分段诊断，CP8_VARIANT=r7final 启动时 recipe 清除了 CP8_R7_KEEP_CACHE，只用于调用定位。下一步单独加载配方，再选择缓存策略，做同节点成对筛选。

1428830 空白配对，R7、R8 均走 R7 配置。1428834 为保留缓存 CPU 诊断。1428776 的 f11r3n03 有明显等待，32K L0 四轮最慢卡 53.57、774.93、3474.19、840.65 ms。异常跨卡传播且预取段最慢 rank 改变，阶段事件包括主机发射和等待，不作为内核本体结论。运行 experiments/cp8_fusion/r8/stages.py 1428776 查看逐例结果。

### 第一组独立实验

- 3b26eea 引入 R8 配对、slot 校验和独立入口。1428830 [空白配对](cp8-r8-null.csv) 七例合计 136.118 → 136.077 ms，18/35 轮快，KV 0/0，两侧有效行对采集峰值 0.0478515625。L2 和 L3 有 120 对逐卡差异。首例 4096 L24 比历史测试慢很多，筛选不可外推。
- 1428866 以 CP8_R8_Q=rot 运行 T≤16 小行旋转融合，首轮比 R7 完整 BF16 位。1428904 增加 compact 内部事件。1428937 尝试 rank0 设备时间线。诊断模式通过 CP8_R8_TEST=diagnostic 和 CP8_R8_TRACE=cpu、bands、device 选择。
- bash experiments/cp8_fusion/r8/build.sh w qw lanes，分别重排权重、附加 Q 分头布局、Q wave 连续布局。单卡 1428935，sbatch experiments/cp8_fusion/r8/bench.sbatch layout。反汇编用 R7 isa.py 读取独立库，[统计](cp8-r8-isa-layout.csv) 的打分内核分别为 179、179、180 VGPR，16 KiB 静态 LDS，128 条静态 MMAC。

### 第二组独立实验

- [1428866](cp8-r8-q-first.csv) 中 R8 Q 路径未命中，不采信 1.40% 表面降幅。1429002 改为加载后绑定并处理预量化输入。
- 首次 1428935 误用压缩动态库调用 dense 符号，拆分 dense_ 前缀后 [1428998](cp8-r8-layout.csv) 四个尺寸共 12 组分值逐位通过。仅转置权重含打包快约 0.6% 至 0.9%，额外重排 Q 对中等尺寸不利。
- 1429025、1429028 用 CP8_R8_BANDS_MODE=batch、pipe，三个长序列。先发所有分块再一次性读取状态，后者用第二条流执行选择。任何不符合原修复条件的状态均回到逐块路径。
- R8 小行固定 K 的 HIP 内核，分 wave 连续切 K，按通道先发多个加载。1429046 WqA 通过，WqB 16 行第一组差 47111 个元素。1429113 继续检查所有配置。先前未通过的库不得作为正式候选。

### 单卡小行与设备时间线

- [1429113](cp8-r8-tail-first.csv) 首版 78/80 通过，T16 K1280 单 wave 的最后四行有误，含 RoPE 和无 RoPE 均失败。改成双 wave 连续 K 分片后，[1429128](cp8-r8-tail.csv) 共 160 组与独立 FP64 整数乘加参照逐位一致，T16 五批。对照列为旧 HIP 微基准，不能替代实际分发。R8 八卡组合 1429176，QA=2、Q=hip、OB=tail；1429246 仅检查归一化量化与 BF16 再量化差异。
- [1428904](cp8-r8-stages.csv) 为保留缓存阶段事件，存在分段插桩开销，L0 预取明显异常。[1428937](cp8-r8-timeline.csv) 为第 0 卡设备时间线，四个代表例均完成，kernel 间隙取跨流执行区间并集后的空闲时间。CPU 调用含同步等待，不叠加到 GPU 时间。1428834 的 L24 调用 consume_prefill_candidate_sparse 和 sparse_decode_fwd。R7 已有 Q 归一化与量化合并。
- [1429215](cp8-r8-wide.csv) 用 8 wave 共享 Q，K 暂存从 16 增至 32 KiB，[ISA](cp8-r8-isa-wide.csv) 出现私有段。合成四种形状逐位通过，耗时约为原来 2.8 倍，淘汰。

### 首轮八卡筛选和发射实验

- 小行预量化 Q 走 Triton 直发和旋转，[1429002](cp8-r8-rot.csv) 合计降 3.18%，31/35，L24 降 2.89%，有效行相同。32769 L0 补齐最大差 1.21875。
- 合并设备状态回传，[1429025](cp8-r8-batch.csv) 降 1.33%，18/18，跨流版 [1429028](cp8-r8-pipe.csv) 降 1.37%，15/18。不同节点，先用单流。
- 提前发射主 Q [1429258](cp8-r8-early.csv)，6 例合计降 0.88%。512 行慢 2.25%，5 个大行合计快 1.17%。后续将最小行数由 512 调至 1026。
- [1429246](cp8-r8-norm.csv) 仅用于诊断，40 组预量化的 INT8 和 scale 对 BF16 重量化无差异。1429291 尝试传递同一次归一化结果至 Indexer。
- 1429265 单卡 HIP Graph 合成静态权重三段 WoA、重量化、WoB，五种输入逐位核验。T16、1、3、8 计刷新 0.17056、0.160、0.163359、0.16384 ms，图为 0.13776、0.12944、0.1312、0.13424 ms。真实回放重载各层对象和权重，图内固定地址需要额外处理。
- 1429280 单卡筛选前两尺寸通过，第三尺寸 R7 对照失败。脚本给修复行传入了整批权重。已修正，1429294 重跑五种布局和指令排布。

### 打分与投影第二阶段

- 1429294 [打分与选择](cp8-r8-score.csv) 三种尺寸的 18 组输出通过。采用直接从 MMAC 累加器取非连续列并按头重排权重，合成约降 3.4% 至 4.2%。[反汇编](cp8-r8-isa-filter.csv) 相对 R7 的静态 s_waitcnt 157 → 96，VGPR 均为 179。立即累加 148 VGPR，实测变慢。直接权重版 [1429307](cp8-r8-raw.csv)，BANDS_MODE=batch SCORE=raw_w，长三例 111.552 → 107.749 ms，降 3.41%，21/21 轮快，状态无失败。已编译 raw_w 和 raw_w_tails，后者只为 MTail 或 NTail 路由使用。
- [1429176](cp8-r8-tailproj.csv) 小行投影组合降 4.45%，L24 降 3.05%，全组 48/49 轮更快。L24 4096 中位数仍变慢，保留原始数。1429325 使用 joint 输入和输出联合 HIP 发射。[图数据](cp8-r8-graph.csv) 仅为合成。
- [1429291](cp8-r8-index-first.csv) Indexer 未命中，后端传前缀切片。1429327 用作用域内 ContextVar 按视图地址和行数绑定，首轮再对照量化值、scale 和投影。
- 1429337 逐 wave 预取版 FP32 分值错误，未采用。1429346 改用普通权重载入。未通过之前禁止在八卡启用。

### 第二阶段配对和压缩策略

- [1429325](cp8-r8-joint.csv) 小行 CP8_R8_QA=joint、Q=hip、OB=joint。七例 39.983 → 36.967 ms，降 7.54%，四个 L24 降 5.65%。[1429327](cp8-r8-index.csv) INDEX=hip，四个 L24 降 1.46%，三个大行 L2 慢 0.34%，后续 INDEX=tail 限 T≤16。
- [1429346](cp8-r8-wave.csv) 三种尺寸逐位通过，最长 8.932 → 12.639 ms，Q 跨 wave 重复加载增加。1429354 的 64 VGPR 配置出现非有限值。去除后 [1429359](cp8-r8-mask.csv) 共 15 组通过，84 VGPR 配置因严重溢出慢至 150 ms。[ISA](cp8-r8-isa-waves.csv) 480 和 568 字节私有段。pack_w 模式下每 lane 四个候选合并原子计数，最长由 8.932 → 8.718 ms，175 VGPR。
- 筛选中的 job 1429363 BANDS_MODE=batch SCORE=raw_w MEDIUM=1，1429366 BANDS_MODE=batch SCORE=pack_w，1429381 QA=split Q=hip OB=joint，1429387 QA=joint Q=hip OB=joint INDEX=tail RMS=1，1429390 BCAST=1。各变量加前缀 CP8_R8_。八卡均用 experiments/cp8_fusion/r8/run.sh，单卡用同目录 bench.sbatch screen raw_w pack_w。

### 单带、稀疏和跨层诊断

- 大三例 [1429366](cp8-r8-pack.csv) 合并候选原子写入 BANDS_MODE=batch SCORE=pack_w，109.775 → 105.592 ms，降 3.81%，21/21 轮更快。[1429363](cp8-r8-mid.csv) 未命中，中等形状由 attention_c2_dense 处理。加入单带入口后 [1429413](cp8-r8-medium.csv) 65536 L2 降 2.52%，131072 L2 慢 1.52%。MEDIUM=32 只启用宽度 32768 的整块。
- [1429381](cp8-r8-split.csv) Q、KV 连续分区 7 例降 6.49%，实际只有部分形状进入 split，不优于此前联合投影组合。[1429396](cp8-r8-sparse.csv) 单请求稀疏简化 SPARSE=1，五个 L24 降 2.66%，38/45，逐位一致。[1429390](cp8-r8-bcast.csv) CP 组直接广播无收益。
- [1429399](cp8-r8-reuse.csv) 独立快照 L2 输出和 L3 输入，4 个请求 × 8 卡 × 2 版本 × 5 类索引及长度，320 个 SHA256 均一致，L3 未改写。只证明这些快照的元数据一致。不能跨层共用任意权重、KV 或假设 TTFT 收益。
- 单卡合成 [1429404](cp8-r8-pipeline.csv) 与 [1429418](cp8-r8-pipe-repeat.csv)，[分段](cp8-r8-pipe-stages.csv)。固定 SWA 缓存和已量化输入，五段串行、主流前两段、主流前三段按 split_mode 0、1、2 区分。13 项中间及最终结果逐位相同。4096 拆两段单流快，2048 和 1024 不拆更快，真实 WqB 条带版 1429430。1429436 组合小行 QA=joint Q=hip OB=joint RMS=1 INDEX=tail SPARSE=1。

### 组合效果与精确整数打分

- [1429387](cp8-r8-front.csv) 9 例组合降 10.23%，四个 L24 降 17.39%。加 SPARSE=1 后 [1429436](cp8-r8-small.csv) 六个 L24 33.784 → 26.861 ms，降 20.49%，54/54，逐位一致。小行最佳组合 CP8_R8_QA=joint CP8_R8_Q=hip CP8_R8_OB=joint CP8_R8_RMS=1 CP8_R8_INDEX=tail CP8_R8_SPARSE=1。
- [1429430](cp8-r8-stripe.csv) 真实大行 WqB 分两片慢 0.08%，不保留。[1429444](cp8-r8-join.csv) CP8_R8_BANDS_MODE=batch CP8_R8_SCORE=pack_w CP8_R8_JOIN=16，三个最大 Full 111.798 → 104.981 ms，降 6.10%，21/21 轮更快。
- [1429460](cp8-r8-shard.csv) 八卡合成精确分片候选与并列检测。4096 行、262144 列，每卡 Q 汇集和候选回传理论载荷 238780416、117669888 字节，通信加合并约 5.20 ms，未含打分。现有路径在本卡读全 K，暂不选择此方法。
- 1429472 五例真实输入范围，R8SPAN 记录 Q、K 不能直接用单一 INT8 比例精确编码的向量数。Q 有约 1%，K 未见。gfx936 编译 fp8 探针缺 hcu-mmop4-insts。1429507 单卡 integer，尝试每 128 维按 2 的整数次幂无损编码，保留 Q 的低位余项。未满足严格范围或还原检查应回退 BF16。
- 正式验证脚本 experiments/cp8_fusion/r8/accept.py 接收各分片的 Slurm 原始 job ID，支持 --mode warm、clean、baseline 和 --save、--verify。正式测试尚未开始。

### 八卡第一组合及单卡指令筛查

- 1429507、1429516 单卡 INT8 内联汇编在全矩阵出现差异，弃用。[1429532](cp8-r8-intrinsic.csv) 编译器 MMAC 内建函数、[1429538](cp8-r8-d2l.csv) 直接载入 LDS、[1429554](cp8-r8-bucket.csv) 余项分组。与原分值逐位相同才计时。1024×262144 的 1% 余项构造下分组约 8.44 ms，仍慢于原 BF16。见 [ISA](cp8-r8-isa-int.csv)。
- [1429588](cp8-r8-pairs.csv) 21 组通过，权重双发和限制占用均无稳定收益，见 [ISA](cp8-r8-isa-pair.csv)。[1429606](cp8-r8-bins.csv) 用保守单遍 1024 桶前缀，4096×65536 相比 pack_w 9.608 → 9.155 ms。
- [1429560](cp8-r8-combo1.csv) QA=joint Q=hip OB=joint RMS=1 INDEX=tail SPARSE=1 BANDS_MODE=batch SCORE=pack_w JOIN=16 MEDIUM=32 EARLY=1，均有 CP8_R8_ 前缀。十例 62.306 → 56.341 ms，66/70。[1429568](cp8-r8-combo1long.csv) 六例 Full 170.607 → 160.725 ms，41/42。各例中位数均改善。1429616 将 SCORE 改为 bin_w。
- [1429570](cp8-r8-kv.csv) 第 0 页实测。未在五例两侧的 c2_sparse_page_indices 和 remap_extra_indices_for_read 发现前 128 项读取。三例低比率写入槽 0 相同。262147 的写入未被此诊断覆盖，保留空列。
- 1429599 压力测试两种 WqB 在含全零行时相对手写 rotary 逐位有差，1429610 实际供应商 Triton 入口的 positions 长度有误。1429622 重跑覆盖实际 cfg=3。

### 边界细化和真实单带

- [1429622](cp8-r8-stress.csv) 六组形状、两种实现、各 60 次，720 次对 FP64 整数积及实际供应商 Triton RoPE 逐位通过，含 T=1 到 16、随机与全零、极值。1429599 的全零行差异未在实际参照复现。
- [1429648](cp8-r8-sched.csv) 分离无余项组、延迟整数转换和加权累加、循环展开，36 组 FP32 全分值通过，含余项时未胜原 BF16。
- 1429616 和 1429635 的 bin_w 在 262144 和 131072 各有 56 次整块回退。发布库按需加载造成卡间哈希清单不同，拒绝用作性能依据。[1429662](cp8-r8-bounds.csv) 含极值、负分、正负混合、并列和非有限值，边界桶细化修复全部 7 种输入。单带入口扩大到 32768 至 65536 列，行尾和列尾用受保护打分。首轮用稠密分值和原始选择复核。
- [1429673](cp8-r8-refine.csv) 在第一组合上改 SCORE=refine_w MEDIUM=range。六个真实 Full 172.511 → 158.443 ms，42/42，0 回退。前缀 16384，最小宽度 8192，容量宽度的 1/8 或 1/4。后续筛查 1429728。
- [1429687](cp8-r8-ahead.csv) AHEAD=1 将 Indexer 查询和头权重提前至压缩器通信前，七例全部命中，但 153.464 → 156.132 ms，3/49，弃用。
- [1429701](cp8-r8-dual.csv) 双投影合并单卡 24 组，T16 约 0.118 → 0.110 ms，1429715 在小行组合新增 DUAL=1。1429716 用 1429673 组合 TRACE=tail，在原 Attention 相同输入上独立重跑两次，不以打包句柄代替输出。

### 发射、工作区和局部图

- [1429715](cp8-r8-dualchain.csv) 六个 L24 33.693 → 27.060 ms，19.69%，54/54，逐位一致。T16 的单内核优势未在整个小行组进一步放大，暂不取代独立发射版。
- [1429716](cp8-r8-rows.csv) 三个短尾 R7、R8 各 16 轮，有效行查询与实际 KV 行相对首轮零差异。C2 原始 Attention 对同一输入重复运行仍有非确定性。262147 例补齐行 R8 达 4.75，R7 为 3.0205078125，1429777 关闭全部 R8 优化做双路控制。
- [1429728](cp8-r8-sweep.csv) 177 个单卡合成配置，状态码非零的未计时，最佳形状收益均不足 1%。[1429791](cp8-r8-finish.csv) 精确选择与页映射融合，15 组通过。1429800 整块及尾块 GPU 长度检查，正常、注入不一致分别返回 0、32。[反汇编](cp8-r8-isa-joint.csv)。
- [1429825](cp8-r8-frontgraph.csv) 局部图与直接调用都刷新动态输入、权重、位置地址，批次内按行使用分区 WqA、原版 LightOP 归一化、双投影，8 组各 12 次切换通过。最大显式固定区 1342144 字节，图资源另计。1429879 在小行组合上启用 FRONT=graph。
- 1428937 的[关联时间线](cp8-r8-parent-cost.csv)、[通信](cp8-r8-parent-collectives.csv) 是第 0 卡诊断。最长 Full 四次状态 DtoH 共 32 字节，设备耗时 138.076 微秒，HIP 调用内传输开始前等待约 31855.684 微秒。含之前 GPU 打分执行，不可重复计算。
- 现有最可靠组合为 1429673。1429758 大行 DIRECT=both，1429759 FAST=both，1429813 在 1429673 基础上 SCORE=guard_w FINISH=1 ARENA=1。八卡优先级排队。1429894 比较[四种分段调度](cp8-r8-isa-staged.csv)。

### 计算上界与首组全量提交

- [1429894](cp8-r8-staged.csv) 18 组分段调度、[1429971](cp8-r8-weights.csv) 15 组 LDS 权重预取及合并读取均正确。4096×65536 上四种分段 9.316 至 9.349 ms，原 refine_w 9.126 ms，权重三版 9.214 至 9.611 ms，同作业对照 9.152 ms。保留原调度。[指令](cp8-r8-isa-weights.csv)。
- [1429994](cp8-r8-roof.csv) 单卡 gfx936 连续 MMAC 及 512 MiB 复制，INT8 960.493 TOPS，BF16 480.206 TFLOPS，读写合计 1.076 TB/s。HIP [理论驻留](cp8-r8-residency.csv) 每 CU 2560 线程，主核 4 块×256，40%。用 budget.py [复算算量](cp8-r8-budget.csv)，最长矩形每卡 8.796 T 次运算，按该 BF16 速率为 18.317 ms，不含 FP4 解码、选择及指令等待。逻辑字节量不能代替 HBM 计数器。
- 1429906 数组 0 到 7，最多并行三节点，第一批正式保留缓存。沿用 1429673 配置，20+5 预热和 9 测，等验证后决定最终对照。新增 stability.py 汇总配对不确定性。排队期间独立微基准，锁定链路源码及已使用 DSO。

### 分列投影和扩大打分共享范围

- [1429758](cp8-r8-direct.csv) DIRECT=both 配 QA、OB 为 joint，七例真实 WqA 和 WoB 直发均命中，79.506 → 79.132 ms，降 0.47%，29/49，L2 合计降 0.01%。[1430068](cp8-r8-qslice.csv) 将每个头尾部 64、128 或 256 列单独发射，104 组 WqB 随机输入逐位通过，4096 行最快 1.337 ms，对照 1.257 ms，保留原融合版。
- [1430055](cp8-r8-width.csv) 扩大整数版每 wave 的列宽或翻倍 wave 数，30 组通过，4096×65536 含余项下最快加宽版 8.805 ms，原 BF16 约 7.58 ms。[指令](cp8-r8-isa-width.csv)。
- 对先前 8 wave BF16 宽版[改写累加顺序和 MMAC 原地输出](cp8-r8-isa-wide2.csv)后，整块 VGPR 溢出从 71 降至最低 24，仍舍弃。引入独立 panels.hip 预展开 K，按 MMAC 输入重排 Q、K，4 和 8 wave 直接载入 LDS，90 或 109 VGPR，16 KiB LDS，0 溢出，见[指令](cp8-r8-isa-panels.csv)。1430097 测试全分值。

### 全量排队期间的八卡与指令校验

- [1429759](cp8-r8-fast.csv) FAST=both 缓存大行 WqB 及 WoA 发射，5 例 65.644 → 64.967 ms，29/35，全部命中，L2 降 0.30%。[1429777](cp8-r8-nullpad.csv) 双 R7 控制，L2、L3 各 23 次含预热，两个标签均不启用 R8 算法。有效行 Q 和 KV 不变，L2 原生 Attention 重跑差异分别 211 和 213 行，补齐峰值均 2.78125。L3 两侧补齐峰值 1.7109375 和 2.203125。此前 4.75 仍需继续核查。
- [1429813](cp8-r8-finish-chain.csv) guard_w + FINISH + ARENA 六个 Full 171.963 → 158.177 ms，42/42。最高工作区 2023.2 MiB，对照 1429673 为 1511.2 MiB。临时分配减少，常驻增大，待 1430139 单独 guard、1430142 guard 加 FINISH。
- [1429879](cp8-r8-graph-chain.csv) 仅 4096 L24 命中 FRONT=graph，该例 R7 47.342 ms，对照预热不足，不能把合计 62.80% 当作收益。其他 5 例回退到小行组合。1430123 为 eager，1430163 为 20 轮首例预热和 FRONT_TRACE=1。局部图专用模块增加可选观测，不用于 1429906。
- 1430097 直接 BF16 MMAC 内联汇编结果不符，禁用。[1430111](cp8-r8-panels-b.csv) 切换编译器内建函数，16 组逐位通过，[指令](cp8-r8-isa-panels-b.csv)。[1430133](cp8-r8-panelpipe.csv) 权重预取 16 组通过，4096×65536 原实现 7.58 ms，重排版最快含转换 10.82 ms，尚慢。[仅供诊断](cp8-r8-panelprobe.csv) 的每线程 16 元素归并输出，核时间 10.74 → 8.90 ms，仍未胜出。

### 主机耗时和设备计数器

- [1428834](cp8-r8-parent-host.csv) 各卡调用栈自耗时中位数，附最大调用方和含下级时间。cProfile 有扰动，L0 和 L3 的 fused_k_norm_rope_flashmla 均有数十毫秒异常，禁止替代正式 GPU 计时。
- [1430178](cp8-r8-pmc.csv) 单卡 rocprof 合成，counters.txt 逐组启动，pmc.py 校验派发顺序和两次 512 MiB copy16。FetchSize、WriteSize 单位 KiB，L2CacheHit 为原始值，LDSBankConflict 为工具计算值。4096×65536 的前缀打分、边界筛选、过滤、选择、修复五个核合计读 1019.607 → 752.839 MiB，写 330.421 → 330.433 MiB。排除通信和重排。边界筛选读 768 → 512 MiB，LDS 冲突 24.27 → 9.84。select512 仍约 30，1430218 测 4、8、16 份局部桶和 wave 聚合计数。
- [1430139](cp8-r8-guard.csv) 单独 guard_w 四例降 8.83%，[1430142](cp8-r8-map.csv) 加 FINISH 降 8.89%。各 28/28，差异不足以认为有额外收益。1430205 五组小行短尾消融依次测试 QA 与 Q、OB、RMS、INDEX 和组合。
- 正式保留缓存第一组合 1429906 已完成前三个分片。1430115 SWA 降 6.46%，1430127 Full 降 4.60%，1430165 Reuse 降 4.94%。1430127 的 262147 L2 两侧补齐行峰值 2.78125 和 4.75，测量和预热均需检查。

### 图入口、短尾消融和选择核

- [1430123](cp8-r8-eager.csv) FRONT=eager 实测六例降 16.12%，42/42。充分预热的 [1430163](cp8-r8-fprobe.csv) 图模式六个 L24 降 20.10%，53/54，逐位相同。仅 T16 三个 CP 样本实际命中图，分别降 27.71、27.64、27.07%。T1、3、8 无 CP 元数据，缓存写入需要未拆开的 QKV 投影。
- 增加可选 FRONT_LOCAL=1，在图中将 Q 和 KV 合回原始布局后再归一化，最多多用 56 KiB。1430241 的 T1 QKV 首轮核验失败，发现参照 Q 视图已连续导致归一化可原地修改母张量，改用独立副本，1430281 重试。其他输入及内核检查不变。
- [1430218](cp8-r8-select.csv) 共 40 个点，含负值、并列、全零、无效行长度，四份桶化 4096 行 2112 候选由 0.29936 → 0.224 ms，8937 候选由 1.130 → 1.031 ms。wave 单次申请输出位置无收益。[1430249](cp8-r8-finish4.csv) 加页映射融合 15 组通过，最大形状比拆开略慢。[反汇编](cp8-r8-isa-hist.csv)。
- 1430273 复用 MMAC 操作数的 reuse_w 分值失败，禁止使用。1430283 复测其余六种[调度](cp8-r8-isa-mmac.csv)。短尾按卡及顺序复算 [padding.py](../../experiments/cp8_fusion/r8/padding.py)，输出 [padding.csv](cp8-r8-padding.csv)。1430237 前两段投影启用，4.75 限预热，1430254 单独 OB，R7 达 3.90625，R8 为 2.78125。补齐行未见 Q 差异。

### 首个全量保留缓存配对 A

- 1429906，分片原始编号 1430115 1430127 1430165 1430176 1430197 1430236 1430250 1429906。运行 python3 experiments/cp8_fusion/r8/accept.py 后接这些编号和 --mode warm --verify docs/results/cp8-r8-warmA.csv 可复核。[64 例](cp8-r8-warmA.csv) 558.928 → 509.842 ms，降 8.78%，58/64、527/576。L0、L2、L3、L24 分别降 7.28、6.35、5.65、22.12%。五个长 Full 155.299 → 142.379，降 8.32%，45/45。
- 512 份记录使用相同链路哈希 b8e6f524e311347443804c814c4134c39b6d6ba2d882d439860b19f73de81af4。9216 条逐卡测量、7040 预热、2048 次状态检查，4099 和 8193 L2 的 rank0 状态失败 4/4。有效行测量峰值两侧 0.05078125，补齐峰值 2.78125 和 3.890625。更正 1430127 的 4.75 只在预热，另一次 1429716 的 4.75 在测量也出现。
- [1430283](cp8-r8-mmac.csv) 24 组候选分值和集合正确，六种内建指令版均未胜原调度。下一版对照保持同一测试设置，候选开关 SCORE=guard_w、BINS=4、FAST=both、FRONT=graph、FRONT_LOCAL=1。

### 非 CP 局部图与第二组合 B

- 修正单行参照别名后，[1430281](cp8-r8-front-local.csv) 所有命中 CP 和非 CP 图。7 例 39.720 → 31.481 ms，63/63。L24 四例降 24.44%。四种 T 都验证了 QKV、归一化、量化、主 Q 及可选 Indexer Q。262147 L2 峰值未超过两边的 2.78125。短尾消融 1429777、1429716、1430237、1430254、1430264、1430274、1430261、1430310、1430205 顺序见 [padding](cp8-r8-padding.csv)。
- B 使用 experiments/cp8_fusion/r8/recipe.sh。相对 A 改 guard_w、BINS=4、FAST=both、FRONT=graph、FRONT_LOCAL=1。单独入口 CP8_VARIANT=r8final，默认保留缓存，清缓存加 CP8_CLEAR_CACHE=1。配对入口 CP8_R8_RELEASE=1 配 CP8_R8_TEST=warm、clean、baseline。
- [1430331](cp8-r8-trial-timeline.csv) 单卡插桩在同步上严重偏斜，[最长 Full 仅一次 8 字节 DtoH](cp8-r8-trial-cost.csv)。不能把诊断通信时长用于比较。1430357、1430358 改为八卡同步后各自采样。1430329 九例大行组合，1430339 分段事件。

### B 的大行消融和同步采样

- [1430329](cp8-r8-bchain.csv) 9 例大行组合降 8.46%，6 个 Full 172.919 → 157.568 ms，42/42，未回退。[1430339](cp8-r8-stagesB.csv) 分段事件，130000 和 524288 的 Full 分带部分为 8.27 和 31.9 ms，此外均有约 13 ms。
- aligned.py 1430357 1430358，核验 r8_measured 同步后八张卡各一次。比较 [R7](cp8-r8-aligned-r7-cost.csv) 和 [B](cp8-r8-aligned-r8-cost.csv)，524288 Full 各卡单项中位数，Score 32.03 → 29.98 ms，前缀直方图 2.06 → 0.63 ms，选择 0.81 → 0.55 ms。[R7 通信](cp8-r8-aligned-r7-collectives.csv) 和 [B 通信](cp8-r8-aligned-r8-collectives.csv) 包括等待，插桩本身会放大跨卡偏斜，不能当作实际通信净收益。
- 1430360 为 B 首个全量保留缓存配对，8 分片并发 3。等待期间继续独立微基准、正确性复查和热点归因。

### B 的硬件计数与第二轮大行实验

- 1430392 计数脚本误用旧签名，1430402 两次 512 MiB 复制只报约 256 MiB 写入，均不采信。[1430437](cp8-r8-pmcB.csv) 换节点后 FetchSize 和 WriteSize 校准均通过。合成五核读 1021.378 → 760.255 MiB，写 330.359 → 330.546 MiB。选择核 LDS 1536 → 5632 B，LDSBankConflict 30.00 → 16.75。复核命令 python3 experiments/cp8_fusion/r8/pmc.py 1430437 docs/results/cp8-r8-pmcB.csv。
- [1430416](cp8-r8-heads.csv) 整数打分按 1、2、4 个头预取权重和 Q，相邻头共用屏障。36 个点均通过，4096×65536 的含余项最佳总耗时 8.897 ms，原 BF16 为 7.575 ms。[ISA](cp8-r8-isa-heads.csv) 共享区依次 8、16、32 KiB，预取版分别 110、121、172 VGPR，均无私有段。
- [1430398](cp8-r8-lt.csv) LightOP 的 hipblaslt_w8a8_gemm 加独立 RoPE 在五个大中行尺寸逐位相同。T=4096 的 1.25616 → 1.08864 ms，T=512 慢，channelwise 入口没通过形状或状态检查。1430454 仅设缩放模式时返回 0 个算法。1430476 测 WoA 局部最大值融合。1430408 为 B 补齐行复查。
- 1430360 首 3 个分片 1430370、1430371、1430372 已完成，有效行最大值相同，补齐行 32769 L0 的 R7 为 0、B 为 2.421875，262147 L2 为 3.0390625 和 4.75。其余分片还在排队。

### 短前缀、WoA 与稳定桶内次序

- [1430476](cp8-r8-epi.csv) 在 WoA GEMM 末尾算 BF16 局部最大值后再跨 8 组归并，216 组均正确。T=4096 最快 0.835 ms，未胜旧 0.817 ms。1430484 直接查询 hipblasLtMatmulAlgoGetHeuristic，补传尺度指针、变更描述符后仍返回 0 个解。继续保留实际能运行的 LightOP 包装。
- [1430528](cp8-r8-sample.csv) 短前缀门槛只做建议。合并全范围所有不小于门槛的 FP32 候选，只要有 512 个，则任一被拒绝的元素严格小于第 512 名。候选不足和边界并列合并进原始稠密修复队列，超过 32 行或溢出走通用回退。偏高前缀和全并列各 32 行均精确修复，溢出状态 18。数值、计数和集合核验见 sample.py。
- [1430545](cp8-r8-samplebig.csv) 合成 4096×262144 的 16384/512 → 4096/32，33.316 → 31.497 ms。容量从 32768 降至 16384，实际 883 至 3606，2 行重算。候选数组从 1024 MiB 减至 512 MiB，前缀从 256 MiB 减至 64 MiB。真实输入分布可能使阈值不合适，需完整配对再判断。
- [1430576](cp8-r8-stable.csv) 640 槽 CSA 保留原 64 桶，wave 投票及逐段偏移代替桶内原子争用。稳定版 6 组输入各 8 次附加调用，索引、量化、尺度、max 和 LSE 均无差异。独立 split_replay 和 M77 按相同顺序逐字节复核。T=4096 定长 2.9864 → 2.9784 ms，变长 1.68512 → 1.69664 ms。[反汇编](cp8-r8-isa-stable.csv)。

### 带隔离副本的筛查

- 080a2a6 后，B 的 1430360 与 1430408 继续使用主目录的 Python 和原有动态库。试验目录 build/r8trial 中保留 s4b-attention-8rank/{python,src,chain_source} 副本，build 链接指向主目录的 build。4 个入口差异见 experiments/cp8_fusion/r8/trial.patch，在下一个提交的干净副本上使用 git apply --unidiff-zero。trial.sbatch 打印逐文件 SHA256，仅用于筛选。
- 1430599 仅 CP8_R8_LT=1026，1430604 B 的分带、合并、guard_w、BINS=4 加 SAMPLE=mild，1430607 仅 STABLE=1，各 10/3 次预热、7 次计时。1430619 B 全组合 EDGES=1，10/4 次预热、4 次计时，读数用 edges.py JOB docs/results/cp8-r8-edges.csv，不参与正式配对。四项均为保留缓存。
- 运行中和排队状态通过 sacct -j 1430360,1430408,1430599,1430604,1430607,1430619 -X -n -P -o JobID,JobIDRaw,State,NodeList,Elapsed。

### 局部图复查和写回合并

- [1430647](cp8-r8-back.csv) 小行 WoA、再量化和 WoB，4 组独立输入及输出两条流交叉使用，各形状比对 40 次。动态描述符图约 0.19 至 0.27 ms，原生联合调用 0.13 至 0.19 ms，继续原路径。[1430686](cp8-r8-stable-tail.csv) CSA 排序还覆盖 T=1、3、8、16 和有效长度为 0 或 1 的行，均与独立 BF16、M77 同序结果相符。
- 1430661 省略 budget_bytes 暴露接口默认值问题，1430679 构造实验传入 128 行页与实际 64 行布局不符，设备报错。1430705 仅做元数据准备，验证 8 组页号、块号和有效长度。[1430725](cp8-r8-sparse-graph.csv) 修正后 sparse_graph.py run 8 组图均验证，含频繁变动的 KV、候选和 Q，刷新后收益不稳定。后续在主目录 CP8_R8_SPARSE 使用上游默认值并校验页长。
- [1430714](cp8-r8-emit.csv) 4 种写回共 18 个点逐位正确。interioreight_w 把同一行八个候选合并申请，整块可跳过逐列边界判断，1024×262144 的 8.567 → 8.366 ms。[ISA](cp8-r8-isa-emit.csv) VGPR 177，LDS 16 KiB。
- [1430743](cp8-r8-emitbig.csv) 4096×262144 八候选版 16384/512 与 4096/32 两种前缀同作业 32.505 → 30.674 ms，后一种容量减半，2 行重算。1430747 合成尾块漏掉正式路径的权重补齐，1430765 重试。正式验收新增拒绝诊断插桩和可选路径命中检查，已对 A 完整复核。

### 第二份隔离实验与 B 部分进度

- [1430765](cp8-r8-emittail.csv) 3962×65000、3828×130000、4096×65536 共 21 点，计时包含尾行补齐。各点保留短缺行数、修复行数和拒绝状态。
- c9c568e 对应 trial.patch 后加 next.patch，目录 build/r8next，作业 1430800 和 1430804 加 CP8_R8_STAGE=r8next，分别为 B + STABLE=1 PACK_SMALL=1 七例短尾，以及 1430604 同设置加 EMIT=8 的五例 Full。原目录的 B 不变。
- B 分片 3 和 4 原始编号 1430718 和 1430719。L24 首八例降低 26.02%，测量 72/72 更快，全量无差异。L0 累计 16 例 95.675 → 87.426 ms，有效行无差异。仍需 5、6、7 三片才能整体复核。

### 真实分布与短前缀拒绝重算

- 隔离筛选器通过 runpy 调用冻结启动器时缺收集脚本路径，1430599、1430604、1430607、1430619、1430800、1430804 在八卡回放后均以 ModuleNotFoundError 收尾。保留 Slurm FAILED 标记。按原命令 python3 ../../../experiments/flashmla8rank_baseline/collect_replay.py ../replay-results/fusion-JOB --output ../replay-results/fusion-JOB/summary 补收。这些试验均不作正式验收。已在 trial.sbatch 修复后续作业。
- [1430599](cp8-r8-lt-real.csv) 单独 LT=1026 六例降低 0.79%，32/42，L0 整体慢 0.68%。[1430607](cp8-r8-stable-real.csv) STABLE=1 五例降 0.23%，20/35，主要价值在桶内顺序。[1430800](cp8-r8-smallpacked.csv) 小行 B 加稳定排序与 PACK_SMALL，七例降 16.90%，49/49，补齐峰值 2.78125 和 4.75。[1430408](cp8-r8-rowsB.csv) B 对 R7 三例短尾，262147 L2 有效 Q、索引、KV 不变，B 有 400 个补齐行观测的索引和 KV 相对该版本首次不同。两侧有效行原生同输入 Attention 重复均可不一致。
- [1430619](cp8-r8-edges.csv) 6 例 322 行事件。524288 L2 的 B，GPU 45.42 ms，打分选择在 7.89 至 39.79 ms，SWA 和压缩缓存预取在其后。嵌套 CPU 与 GPU 时间不能相加。
- [1430604](cp8-r8-sample-real.csv) 和 [1430804](cp8-r8-emit-real.csv) 五例真实长 Full，连续前缀缩短到 4096 且门槛排名设为 96、64、48，各慢 36.38% 和 36.06%。最长形状每卡需要 128 至 180 行修复，超 32 行后重算全部。此处要读取 r8_paths 的 batch_fallback，fallback_bands 仅对应父代标志。
- [1430861](cp8-r8-spread.csv) 对全行有效的 K 前部作矩形转置，4096 间隔抽样，不超出各行 ke。选择完先恢复列号，再用原顺序重算少量行。23 点覆盖极值和恢复，最长 4096/32 时 30.289 ms。1430929 在 build/r8proof 对 next.patch 追加 proof.patch，用 SPREAD=1；1431000 在 build/r8over 追加 over.patch 和 SWA=early，压缩结束、先前的集合通信完成后提前预取。

### 候选 B 的保留缓存完整配对

- [1430360](cp8-r8-warmB.csv) 分片原始作业 1430370 1430371 1430372 1430718 1430719 1430860 1430963 1430360 全部成功，64 例 R7 552.495 → B 496.388 ms，降低 10.16%，61 例胜，543/576 轮胜。SWA、Full、Reuse、Reindexer 分别降低 8.62%、7.08%、6.71%、26.00%。五例长 Full 降 9.01%，含 262147 短尾的六例降 9.05%。无拒绝重算。
- 512 个 rank 文件，计时 9216、预热 7040、状态 2048 条。有效行相对快照最大绝对差均 0.05078125。补齐最大差 R7 3.0390625、B 2.78125，KV 原始不一致 R7 4 项、B 5 项，均在已知三例，16385 L2 在本对照中仅 B 出现一次。保留 B 的二进制和 csv，继续在同分支迭代。
- [1430929](cp8-r8-spread-real.csv) 真实五例长 Full，分散采样 mild，154.525 → 139.521 ms，降 9.71%。[1431000](cp8-r8-prefetch.csv) 加 SWA=early，152.254 → 136.745 ms，降 10.19%。均胜 35/35 且无拒绝重算。1431046 缩小门槛排名，1431073 同节点关闭和打开 SWA 提前，下步验证各自收益。

### 分散抽样候选进入主源码

- 89a1fdb 后将 trial、next、proof、over 内八卡验证的变更引入源码，核对与隔离目录的差异为空。保留历史 patch。加严稀疏 MQA 的页长、设备、步长、输出检查，合并写回移入 emit.inc，通过 live 系列直接编译。
- [1431137](cp8-r8-live.csv) 合并写回 23 点验证包含并列、无效分数、短缺、非整块和恢复列号。4096×262144 排名 32 为 30.297 ms。见 [正式内核 ISA](cp8-r8-isa-live.csv)，完整和尾块分别 177/179 VGPR、16 KiB LDS、无溢出。
- 1431165 主目录，B 加 LT=3072 STABLE=1 EMIT=live SAMPLE=fine SPREAD=1 SWA=early EDGES=1，七例分解诊断。1431046、1431073 仍读 build/r8over。

### 并列边界重建

- [1431219](cp8-r8-ties.csv) 人工控制第 512 名处有 2、7、32、480 个并列，5 种列宽分别保留前 1024、2048、3072 项，此下的分值改成负无穷。60 组 3840 行重复集合、截断后集合、入选分值差异均为零。M19 二进制缺源码，不推导任意输入均同序。
- [1431251](cp8-r8-replay.csv) spread live replay，23 组，含候选少于 512、全零、无效区间和非整形状。build.sh mark replay_tie。1431279 在 400e64b 加 tie.patch，隔离配置 CP8_R8_STAGE=r8tie，B 加 LT=3072 STABLE=1 EMIT=live SAMPLE=mild SPREAD=1 SWA=early TIE=1 五例长 Full。仅完整覆盖边界的并列行按原始列号重建，候选不足按原版重算，溢出仍拒绝。

### 候选 C

- [1431046](cp8-r8-cfine.csv) B 加 LT=3072 STABLE=1 EMIT=8 SAMPLE=fine SPREAD=1 SWA=early，8 例 188.063 → 169.417 ms，53/56 轮胜。五例长 Full 154.139 → 137.231 ms，降低 10.97%，35/35 胜，所有 rank 命中，单卡最多 5 行原始顺序修复。C 的 recipe 采用直接编译 EMIT=live，保留分散采样与提前 SWA。未打开 TIE。
- 1431328 在 400e64b 加 late.patch，先让独立流等待写入完成，移至全量选择提交后发起 A6 备用页广播，SWA 顺序不变。CP8_R8_STAGE=r8late CP8_R8_DELAY=extra 及 C 的独立配置。
- [1431355](cp8-r8-grid.csv) 单卡 spread grid，五形状各 12 种 CTA 遍历顺序，order 低位为查询连续分组，其余高位是连续 K 块数。整组最优比原顺序快 0.09% 至 0.50%，不采用。

### 隔离的页布局试验

- [1431073](cp8-r8-ab-swa.csv) 同节点 f13r4n11，同一轮作业内各自 R7 交替对照。提前 SWA 开关的两组候选耗时 140.786 → 136.888 ms，R7 也从 155.579 降到 152.274 ms，扣除 R7 漂移后五例收益合计 0.594 ms，保留在 C。
- [1431437](cp8-r8-gather.csv) 单卡 gather.hip 连续页、乱序页和重复槽位、页长 64/128、槽位 INT32/INT64、越界标志注入，共 80 点。最长 INT64 双布局平均 0.263 → 0.071 ms。八卡 1431497 使用 c88c817 加 read.patch，C 的独立开关加 CP8_R8_STAGE=r8read CP8_R8_READ=1。
- [1431478](cp8-r8-meta.csv) metadata.py 48 组，单请求查询为空、负页、非连续页表和有效段。1431508 使用 c88c817 加 meta.patch，C 加 CP8_R8_STAGE=r8meta CP8_R8_META=1。隔离重建在 build/r8NAME/s4b-attention-8rank 下复制同提交的 python、src、chain_source，build/r8NAME/build 软链指向 ..，补丁相对 build/r8NAME 用 patch -p1。测试期间正式主目录保持 C，1431404 八个分片等候。

### 发射等待、C2 读页与 L24 入口

- [1431165](cp8-r8-edgesC.csv) C，7 例 443 个嵌套时间序列，诊断每例 8 卡各 4 轮，字段见 edges.py。最长 Full 的选择部分占 29.50 ms，主机提交耗时 0.28 ms，get_low_ratio_index_k_fp4 在 6.29 ms 处占 0.30 ms，linear1280 在 8.09 ms 处。B 的 CPU 细分可参考 1428834 的 R7 记录，A6 含子调用约 1.50 ms，ensure_compressed 约 0.63 ms。数值为独立中位数，不能相加或当正式时延。
- [1431279](cp8-r8-tiereal.csv) mild 配合并列重建，154.919 → 138.352 ms 降 10.69%，未表现出值得引入额外并列语义风险的增益。沿用原列序完整重算。
- [1431328](cp8-r8-late.csv) 延后压缩 KV 启动，154.949 → 135.343 ms 降 12.65%。[1431497](cp8-r8-read-real.csv) FP4 双布局 152.858 → 136.045 ms 降 11.00%。两组长 Full 均全部命中，35/35 轮胜。
- c88c817 加 route.patch 在 build/r8route，1431566，C 加 ROUTE=1。c88c817 加 joint.patch 在 build/r8joint，1431605，C 加 READ=1 META=1 DELAY=both。1431615 同节点消融，C 加 READ=1 META=1，DELAY=extra 对关闭，on off 顺序。变量均加 CP8_R8_ 前缀。

### 布局试验实测与组合

- [1431508](cp8-r8-meta-real.csv) 9 例 181.389 → 160.004 ms，五例长 Full 154.891 → 136.483 ms 降 11.88%，仅长 Full 实际进入 compact_meta。其余 4 例确认回退接口，L24 含补齐逐位相同。
- [1431566](cp8-r8-route-real.csv) 6 例小行 Reindexer 34.677 → 25.944 ms 降 25.18%，索引复核及 391 有效、49 补齐逐位相同；该组合未显著胜过既有小行实现。
- [1431605](cp8-r8-both.csv) 同时晚提交 SWA 和 A6，加 META、READ。155.324 → 136.203 ms 降 12.31%，最长为 50.293 → 44.333 ms，未超过单独晚提交 A6。1431661 在 joint.patch 基础上追加 page.patch，build/r8page，C 加 META=1 READ=1 MAP=1，直接输出广播所需的两种物理页号类型。
- 仍待 1431404 正式 C 和 1431615 隔离延后 A6 消融。所有组合均在主库和原 R7 权重加载流程下测试，隔离结果仅作筛选。

### 广播物理页与进一步的并行实验

- [1431661](cp8-r8-page-real.csv) 五例 154.960 → 136.105 ms，降低 12.17%。各 56 次 direct_page、direct_sample、read_both、compact_meta，全部 35 轮较 R7 更快。
- [1431709](cp8-r8-gate-double.csv) FP32 投影提前，配对首轮对两个版本均调用 bind，预取包装覆盖标志造成重复注册。early_gate 和 gate_unused 同时出现，不采信时延。1431763 在上版的 proj.patch 后加 single.patch（标志移到类上），build/r8single。正式候选无此钩子。
- 1431788 在 page.patch 后加 deq.patch，build/r8deq，开 DEQ=1，在原 SWA 广播流中提前解量化，同时做工作区身份校验。

### 分段打分与复测

- [1431165 细分](cp8-r8-breakdown.csv) 由 breakdown.py 生成。524288 的 Indexer 区间 40.424 → 33.696 ms，Attention 调用区间 2.852 → 3.531 ms，其中 FlashMLA 区间 2.190 → 2.164 ms。各段包含各自的异步等待，不能直接相加或把跨流等待归因给计算核。
- 1431860 与 1431900 的两轮校准均只测到 256 MiB 写入，读量接近零，丢弃全组计数。1431932 用已通过 A 和 B 校准的 a02r1n12 重新测试 counters C。
- [1431927](cp8-r8-chunk.csv) 单卡 spread live chunk，32 组。与整段对照的拒绝标志、修复行数和候选极值一致，有效分值逐位相同，选中集合与原始稠密打分一致。加入 part64 part64_tails part48 part48_tails part32 构建项。1431942 在 page.patch 上增加 chunk.patch，build/r8chunk，开启 READ、META、MAP、DELAY=extra、CHUNK=16384，在打分的中间提交备用页广播。

### 提前解量化和非法索引保护

- 1428834 的 cProfile 显示 SWA 实际使用 dequantize_k_cache_paged_hcu。1431788 仍处于 PENDING 时已修改 deq.patch，改在原 backend 的 dequantize_k_cache_paged 入口消费。按相同布局和页长运行，核验张量和状态。
- [1431981](cp8-r8-union.csv) 单卡 union，5 个宽度、连续与乱序页、两种 FP8 编码、3 种有效比例，60 组对应的 BF16 值逐位一致。宽度 262144、乱序页时，整区约 0.77 ms，按需 0.06 至 0.48 ms。1432023 在 page.patch 加 union.patch，build/r8union，C 加 READ、META、MAP、UNION 各为 1，使用额外计算换重叠，必须核验 extra_early 与 extra_consume。
- 原预取 gather.hip 的有效槽位契约为 [0, page_size × pages)。越界分支现在将两个副本的值与尺度都置零并上报错误。保留之前作业使用的 libr8_gather.so，修订版编译为 checked_gather，单卡 gather checked 作业 1432022。

### 逐卡输出复查与分组权重

- [1432022](cp8-r8-gather-safe.csv) 单卡 checked_gather 80 点，覆盖非零存储偏移、重复槽位和两个非法槽位。错误位和两布局输出均通过。
- [1432043](cp8-r8-wg.csv) 单卡 21 点。组内一次取 4、8 个头的权重，4 头连续双行版 4096×65536 为 9.487 ms，原 refine_w 为 9.133。8 头两个版本均超过 10.8 ms。[指令](cp8-r8-isa-wg.csv) 有 200 或 216 字节私有段，不采纳。
- 1432060 使用 c88c817 加 cpg.patch，C 加 CPG=1，build/r8cpg。单进程组的短行 AllGather 直达和原重排，预热仍与原入口比对。1432099 使用主目录 C，TRACE=tail，3+12 轮跑 32769 和 262147 的 L0、262147 的 L2。
- [B 的 512 份记录](cp8-r8-ranks-warmB.csv) 用 audit_pairs.py 逐个复算。每份记录同时保留全轮最大差和正式轮差异。正式轮有效行对 R7 配对在 L0、L24 都无差异，L2 和 L3 分别有 1062、1042 对差异。没有任何有效行所在的卡次在 R7 九轮都精确等于快照而 R8 出现差异。补齐有 6 处这种情况。此处的观察单位为一个算例的一张卡。

### 真实开关复查和修复入口

- [1431932](cp8-r8-pmcC.csv) 在首轮有效计数节点上完成校准，读取 1020.316 → 289.141 MiB、写入 330.339 → 111.154 MiB，仅算五核。复核用 pmc.py 1431932 docs/results/cp8-r8-pmcC.csv。
- [1431615](cp8-r8-ab-delay.csv) 配置相同仅切 DELAY=extra，开关组分别用自己的 R7 配对，五个 Full 的额外收益合计 0.826 ms。四个较小宽度分别约 0.550、0.473、0.256、0.224 ms，最大宽度慢 0.676 ms。1432177 以 page.patch 加 limit.patch，使用 checked_gather 和压缩列数 61440 至 131072 延后提交的形状分发。
- [1431763](cp8-r8-gate-real.csv) 提前 FP32 投影单次安装，151.922 → 134.136 ms，降 11.71%，无未消费标记。[1431788](cp8-r8-deq-real.csv) SWA 预先解量化，155.260 → 137.107 ms，降 11.69%。没有证据表明这两项可超过 1431661。
- 1432137 原生 M19 直接返回次序不同，判断失败。[1432144](cp8-r8-repair.csv) 单卡 36 点加入 M19 自身二次比较，原始次序可变，排序后集合和实际发布页逐位相同。repair.hip 只合并重算所需的行收集和写回，沿用原打分和选择库。1432157 为 page.patch 加 fix.patch，CP8_R8_REPAIR=1。
- 1432060 首例未命中小行通信入口。1432180 在 cpg.patch 加 collect.patch，保留 use_symmetric_memory 分配上下文，根据实际组状态分发。

### 首轮分段广播与异常定位

- [1431942](cp8-r8-chunk-real.csv) 在前 16384 列处理完成前后交叠 A6 侧流，单请求大 Full 155.019 → 134.435 ms，35/35，下降 13.28%。[1432023](cp8-r8-union-real.csv) 整区解量化 154.814 → 138.722 ms 降 10.39%，多做的访存和计算未完全隐藏。保留按需处理。
- [1432099](cp8-r8-tailC.csv) 用 padding.py --cases。262147 L0 补齐位置两侧的有效槽位数均在 0 与 1 之间波动。262147 L2 的 C 有 420 次补齐观测的索引和 KV 相对第一次出现差异，补齐最大 4.75。R7 与 C 的有效行 Q、索引和 KV 均无变化，对采集峰值均为 0.017578125，同输入重复原生注意力也有不同。1432201 在 C 试验副本应用 inspect.patch，INSPECT=1，检查传给 Attention 的位置、长度、起始索引，4 例各 3+9 轮。

### 限制延时和补齐行保护

- [1432157](cp8-r8-fix-real.csv) 三个最大 Full，合并重算辅助操作后降 14.37%。[1432177](cp8-r8-limit-real.csv) 给 A6 设延时宽度范围，7 例降 12.84%。1432211 使用 chunk.patch 同时延迟 SWA 和 Extra，1432229 使用 chunk.patch 加 together.patch，READ、META、MAP、REPAIR=1，DELAY=extra、CHUNK=16384、WAIT=late，只延迟 Extra 并推迟侧流等待。
- [1432060](cp8-r8-cpg-first.csv) 未命中。[1432180](cp8-r8-collect-real.csv) 在 T=16 的三例各记录 56 次 short_gather，8 例总体下降 23.90%，其中 L24 六例下降 24.11%。1432266 在同节点做三例 CPG=1 的开关消融。
- [1432201](cp8-r8-pad-fields.csv) 用 pad_fields.py 记录的四个补齐算例，R7 与 C 均把位置 0、长度 1 交给稀疏 Attention，首个索引能取到 -1、工作区内合法值或远超工作区的大整数。例如 262147 L0 的 R7 首位出现 1042202631。调用端使用 LightOp 合并，补齐行在窗口内无对应位置。1432261 在 C 加 inspect.patch 和 padded.patch，用 PAD=1 仅在真实长度之后生成 -1 索引，原始 metadata、有效行和扫描长度保持不变，6 个短尾各 2+5 轮。

### 候选 C 全量复算

- [1431404](cp8-r8-warmC.csv) 八片完成，64 例 552.862 → 498.055 ms，61/64，526/576。L0、L2、L3、L24 分别降 6.09%、8.30%、4.67%、25.96%。五长 Full 降 11.27%，含 262147 降 11.25%。[逐卡](cp8-r8-ranks-warmC.csv) 复算 L3 的 32769 上 r0、1、4、6 的 R7 正式轮均等于采集，C 有 2 至 3 轮偏差不超过 0.0234375。其中 r0 预热 R7 也有同幅度偏差。双方 KV 检查各 5 处偏差，均在已有第 0 页。
- [1432211](cp8-r8-comb-real.csv) 228.669 → 209.138 ms，节点的 R7 明显慢，降 8.54%。[1432229](cp8-r8-together-real.csv) 五长 152.926 → 131.487 ms，降 14.02%，35/35，双方有效行峰值 0.046875。130000 与 131072 仍走原生 ragged 选择。
- 1432261 副本 overlay 漏冒号，未进入计算。已修正 padded.patch，1432280 重新提交。1432284 在相同配置关闭 INSPECT，打开 TRACE=tail，覆盖 32769 L0/L3、262147 L2、65539 L3 各 24 次正式重复。

### D 前段与尾行数据

- [1432280](cp8-r8-masked.csv) 6 个短尾，含预热 2016 个补齐行观测在 R8 的首个索引全部为 -1。[逐例](cp8-r8-mask-real.csv) 采集插桩不用于比较速度，有效峰值均为 0.03515625，补齐峰值 3.90625 与 2.78125。既有快照可能包含旧的补齐数据。保留完整输出检查。
- [1432284](cp8-r8-tail-repeat.csv) 副本的 trial.sbatch 未设置 CP8_TAIL，记录为 24 轮普通复测，4 例有效行峰值都不超过 0.0234375，补齐峰值均为 2.78125。1432310 修正后重复采集，build/r8dtrace 的 D 加 PAD=1，1432317 同一副本采集长 Full、SWA、Reuse 的 EDGES。
- [1432266](cp8-r8-ab-cpg.csv) T16 三例对照，同节点开关小行 gather，11.673 → 11.389 ms，扣除相应 R7 差别净降 0.106 ms。保留原设备组、对称显存分配和重排。
- [1432294](cp8-r8-subset.csv) 单卡 36 点在保留 LightOp ragged Top-K 的同时合并数据搬运，随机与同分均比较并列集合。1432299 是 build/r8actions 内 D 单独切 SUBSET 的三例消融。
- D 在 C 上加入 READ=1、META=1、MAP=1、DELAY=extra、CHUNK=16384、REPAIR=1、WAIT=late 和 SUBSET=1。跨流产生的页表标注主流使用，避免提前回收。构建 checked_gather、part32、part48、part48_tails、part64、part64_tails、repair、subset。另以 body 编译族去掉完整前缀上的逐行边界分支，依旧在发布前验证有效区间。[指令](cp8-r8-isa-body.csv) 完整前缀 176 VGPR，尾块版 178，均零溢出，1432329 单卡 spread live chunk body。

### 精简完整前缀与第二次诊断

- [1432299](cp8-r8-ab-subset.csv) 开启原生重算辅助核，三例净改善 0.337 ms。65536 共有 55 次，全部与并列行一致。
- [1432310](cp8-r8-tailD.csv) 两版共用第一次执行作为参考。32769 L3 的有效行有地址差异，但选中的 KV 内容没有差异。262147 L2 同一输入原生复跑，360 个真实行观测中 R7 与 D 分别 136 和 145 个不同。1432356 用 build/r8check，D 加 PAD、BODY、CPG，TRACE=tail SEPARATE=1，分别保留每版本第一次执行的参考，覆盖 9 个短尾。1432406 采用相同配置，TRACE=kv，6 个 L2。
- [1432317](cp8-r8-edgesD.csv) EDGES=1 的 5 个 Full 和 130000 的 SWA、Reuse，共 511 组阶段统计。f11r2n15 的 R7 总耗时偏高，此轮只用于定位。
- [1432329](cp8-r8-body.csv) body32、body48、body48_tails、body64、body64_tails。单卡 32 组，262144 列用 CHUNK=16384 从 30.264 到 29.833 ms。仅当宽度超过 65536、分散采样并启用分段时使用简化内核。1432342 在 build/r8body 用 D 加 CPG、PAD，开关 BODY，按 on off 顺序跑三个最大的 Full。
- [1432389](cp8-r8-tight.csv) 单卡 spread live chunk body tight。build.sh live56 live56_tails part56 part56_tails live36 live36_tails body36 body36_tails live24 body24。将候选容量减半，前缀门槛排名改为 56、36、24。1432411 使用 build/r8body 加 tight.patch，SAMPLE=tight，BODY、CPG、PAD 均为 1。

- [1432342](cp8-r8-ab-body.csv) 开关对照。260000、262144、524288 三例分别净省 -0.080、-0.190、0.814 ms，采用 BODY=long，在压缩宽度超过 131072 时启用。候选 D 的发布配方再加 CPG=1、PAD=1，其余与本节 D 相同。

### 独立重复性与紧阈值

- [1432356](cp8-r8-separate.csv) 九例短尾，独立首轮参考，R7 和 R8 的 4656 个补齐行观测中输出变化分别为 2060 和 0，有效行 KV 变化均为 0。[1432406](cp8-r8-kvD.csv) 六个 L2 问题与对照长度，双方重映射和选择均未读首 128 槽，保留原断言。
- [1432411](cp8-r8-tight-real.csv) 5 长 154.950 → 132.460 ms，降 14.51%，35/35。524288 的增量峰值为 399.87 MiB。[1432430](cp8-r8-widecp.csv) 在 D 加 widecp.patch，WIDE_CP=1，f11r2n15 的 524288 R7 为 73.793 ms，四个 Full 触发，SWA 和 Reuse 不触发。1432491 同一副本切 WIDE_CP。
- 1432462 使用 D 加 tight.patch，编译 part36 和 part36_tails，SAMPLE=tight、BODY=long，切换 CHUNK=8192 与 16384。用 ablate.py 1432462 CP8_R8_CHUNK docs/results/cp8-r8-ab-earlier.csv 16384 复算。1432473 在独立进程启动 R7 和 D 记录显存。1432513 在 D 加 mapcheck.patch，PROBE_MAP=1，记录全页重映射与逐行物理索引。
- b31d3c6 固定候选 D。正式保留缓存 1432420 数组的前六片为 1432422 1432423 1432424 1432478 1432497 1432498，余两片须从 sacct 获取。

### 单请求页表与分段并行度

- [1432473](cp8-r8-memoryD.csv) 是 R7、D 各自单独进程的显存对照。131072 L2 的峰值由 4281.89 降至 3279.38 MiB。[1432462](cp8-r8-ab-earlier.csv) 同机把 Extra 启动位置从 16384 提前至 8192，五例扣除对照变化后反而多 0.198 ms。
- [1432491](cp8-r8-ab-widecp.csv) 在 D 打开 WIDE_CP，三例收益方向不一。1432558 改用 D 加 tight.patch 和 widecp.patch，五个长 Full，按 on off 顺序复查。1432593 使用 spread live chunk body tight splits，单独扫描两次提交的 Query 切分与顺序。补编 part24 便于单独关掉 BODY。
- [1432513](cp8-r8-mapcheck.csv) 在五个长 Full 的 40 组卡与长度组合上观测到逻辑列号等于 Extra 映射结果。[1432537](cp8-r8-fold.csv) 编译 fold，72 点检查整段槽号、页号边界和唯一性。GPU 端先写状态，再并入已有的 Top-K 回读，满足时复用本次逻辑列号和顺序映射，否则走原页映射。
- [1432552](cp8-r8-fold-real.csv) 在 D 加 tight.patch 和 fold.patch、SAMPLE=tight、FOLD=1。五例 154.689 → 132.318 ms，降 14.46%，35/35。逐查询和整页映射均命中 280 次。1432581 在相同副本按 off on 单独切换 FOLD。

### 候选 D 全量结果

- [1432420 保留缓存](cp8-r8-warmD.csv)。八片 1432422 1432423 1432424 1432478 1432497 1432498 1432548 1432420。64 例 562.419 → 496.900 ms，降 11.65%，63/64、547/576。唯一慢例 16384 L0 增 0.00544 ms。L2 长 154.881 → 133.134 ms，降 14.04%，L24 87.230 → 63.258 ms，降 27.48%。
- accept.py --verify 复算一致。512 份[逐卡表](cp8-r8-ranks-warmD.csv)，9216 次计时、7040 次预热与 2048 条状态，退回数 0。R7 和 D 各有 4 条 KV 差异，在 4099 与 8193 L2 的 rank 0 第 0 页。最大有效行误差为 0.05078125 和 0.046875。65539 L2 rank 7 与 L3 rank 0 正式轮各有一处 R7 相对快照的最大差为零而 D 非零，前者计入预热两边相同，需结合单独复查。
- [1432593](cp8-r8-splits.csv) 单卡 100 点与原完整分数、选择集合对照。打分第一段单独从 16 拆分升为 32，5 个宽度均有小收益。第二段在宽度大于 65536 时尝试 12，较短保持 16。最大宽度基准 30.149 ms，第二段用 12 为 30.062 ms。

### 紧凑候选、通信及选择器

- 1432612 用 build/r8earlycp，TRACE=tail、SEPARATE=1，WARM=4、REPS=24，复查 65539 L2/L3。1432615 在该副本上加 tuned.patch，SPLITS=1，32 加 12 或 16，同节点先开后关。
- [1432558](cp8-r8-ab-move.csv) 从 CP8_R8_SAMPLE=tight 开始，开关 WIDE_CP，先开后关。R7 154.411 → 154.542 ms，候选 132.572 → 132.183，净改善 0.519 ms，五例都为正，预热与原通信逐位对照。候选 E 以 D 加 tight.patch 和 widecp.patch 为起点，移除调试打印。改为 SAMPLE=tight，WIDE_CP=1，增加正式验收分支命中检查。
- [1432625](cp8-r8-pull.csv) build.sh pull24 pull36 pull56 both24 both36 both56，另对 36、56 编译 _tails。spread live chunk body tight test=ref,pull,both,ref。32 点均通过。[反汇编](cp8-r8-isa-pull.csv) 非整段内部路径用 177 → 181 或 186 VGPR，零溢出。提前读门槛在 5 个普通宽度均未改善。提前取门槛和边界最长宽度 29.746 ms，原两次 29.740、29.730，放弃。
- [1432638](cp8-r8-undo.csv) 新编译 undo hold4 hold8 hold12，spread live chunk body tight test=ref,undo,hold4,hold8,hold12,ref。选择同时恢复列号，在筛选遍历中每线程保留前 4、8 或 12 个候选分值的整数序键。48 点均过。最长宽度 hold12 为 29.642 ms，原 29.677 和 29.702。1432655 用 E 加 undo.patch，UNDO=1，先关后开。

### 短尾再现与跨流取页

- [1432581](cp8-r8-ab-fold.csv) 五例 132.879 → 132.416 ms，计入 R7 同组变化净省 0.220 ms，5 例中 3 例净负收益。需要跟踪暂存页表的对象身份和额外校验。仅保留补丁。
- [1432612](cp8-r8-check65539.csv) 两个 65539 短尾分别 28 次，含 4 次预热。每层每版 672 个有效行观测，最大差两边相同，L2 为 0.02734375、L3 为 0.0234375。Q 与选中 KV 全部不变。有效行相同输入连续调原生 Attention 变化分别 332/320 与 225/231，值得注意的是 R8 相对本版本首轮的最终输出改变次数 163 与 171 高于 R7 的 144 与 113。不能据此声称确定性。每层每版 1120 个补齐行观测，改变次数 280/0 和 60/0。
- 候选 E 537fc7d。1432686 在独立 build/r8fetch 用 E 和 fetch.patch、FETCH=1，先开后关。压缩写入之后将取页放到副流，Indexer Q 与头权重继续在主流计算，打分前做显式等待。

### CSA 逐位复查和下一步

- 1432690 使用 build/r8move，SAMPLE=tight 和 WIDE_CP=1，CHUNK 从 16384 改为 32768，先开后关。复算 ablate.py 1432690 CP8_R8_CHUNK docs/results/cp8-r8-ab-later.csv 16384。
- 1432745 用 build/r8repeat，基于 E 和 cp8_r8_repeat.py，TRACE=repeat，WARM=2，REPS=2。四个 N 各取 Full 和 Reuse，首次预热专门在一份固定输入上运行 8 次，逐次回放实际顺序，验证 INT8、尺度、最大值、LSE，再恢复第一次结果。产物用 repeat.py 1432745 docs/results/cp8-r8-repeat.csv 收集，不能作性能样本。

### E 的配对消融与发布检查

- [1432615](cp8-r8-ab-splits.csv) 两段分块的五例净收益 0.145 ms，未校正候选反而慢 0.333 ms。保留 16。[1432655](cp8-r8-ab-undo.csv) 恢复列号合并及保留键值，净改善 0.194 ms，但原始耗时多 0.820 ms，最长形状还略慢，保留试验补丁。
- [1432686](cp8-r8-ab-fetch.csv) f11r2n15 同节点，R7 224.710 → 224.325，副流取页 194.233 → 206.630，净慢 12.783 ms。该节点绝对耗时高，未用于全量推算。[1432690](cp8-r8-ab-later.csv) 晚交 Extra 五例净慢 0.030 ms，沿用 16384。
- [1432745](cp8-r8-repeat.csv) 4096、65536、130000、524288 L2 与 L3，固定同一输入 8×8×8 次，首轮为对照。R7 次序、LSE、量化及尺度变化 512 次，各轮最大值不变，R8 所有项变化数为零，按序重放均通过。
- [1432766](cp8-r8-bits.csv) 编译 bits24 bits36 bits36_tails bits56 bits56_tails，spread live chunk body tight test=ref,bits,bits,ref。32 点通过，前四个普通形状有小收益，262144 列略慢。[指令](cp8-r8-isa-bits.csv) 全有效的 24 版 171 个 VGPR。1432802 E 加 bits.patch，BITS=1，只对四个较小形状切换写回。
- 增加统一 libraries.sh 和 build.sh release。build/r8rebuild 首次编译缺少 third_party/kerutils，补链接后完成，HYTLASS_ROOT 显式指向工程固定版本。stable_csa 二进制与早期编译字节不同，原路径重编亦不同。用 R7 isa.inspect 和 llvm-objcopy 提取，三份 gfx936 设备的 .text 哈希均为 b34213767c799f6fca464659b7b122694b180d8bfb588bfc5c72fab9078c7143。保留原始已测库。
- 小行投影在 feefbf4 之后为双投影扩展了内核形参，新建尾部和联合库 tail_v2、joint_v2，用 PROJECTIONS=v2 统一分发。两者与独立目录重建产物的 SHA256 一致，原库保留。[1432817](cp8-r8-stress-v2.csv) stress_tail tail tail_v2，六组投影各 60 个输入，两个实现均通过。1432829 在 build/r8vproj，选 6 个 L24 和三个不同模式的 T8 短尾。

### E 全量验收

- [1432802](cp8-r8-ab-bits.csv) 等待两份 summary.json 刷新后复算。R7 104.779 → 105.164，候选 91.022 → 91.592，四例净慢 0.185 ms。保留原写回。
- a3b1ad8 冻结 E。CP8_R8_RELEASE=1 CP8_SHARDS=8 CP8_FIRST_WARM=20 WARM=5 REPS=9，数组 0-7%3，time=00:45:00。1432872 使用默认 warm，1432876 的 TEST=clean、afterany:1432872，1432880 的 TEST=baseline、afterany:1432876。三组正式版共享相同 R8 配方。

### 发布后的独立检查

- [1432829](cp8-r8-vproj.csv) 九个代表例 50.222 → 40.200 ms，降 19.96%，六个 L24 33.134 → 25.764 ms，降 22.24%。最大真实行误差两边相同，均为 0.0234375，L24 逐位一致，状态全过。
- [1432911](cp8-r8-kv.csv) E 的六个 L2，TRACE=kv，WARM=2，REPS=2。第 0 页现象一致，均无前 128 槽读取。后续 afterany 串行，1432912 为 TRACE=stress，1432916 独立进程显存，1432917 单独 CP8_VARIANT=r8final，1432921 在 E 相同优化参数上加 EDGES=1，10 或 4 次预热、4 次计时。正式组不使用这些插桩。
- [1432929](cp8-r8-order512.csv) 单 wave 对每行 512 个索引排序并发布，每个线程 8 个元素，192 点同时与原内核及 PyTorch 比较。[反汇编](cp8-r8-isa-order512.csv) R7 14 VGPR、2048 B LDS、12 条 barrier，实验 44 或 55 VGPR、零 LDS、零 barrier。4096 行、步长 512、8 字节槽位、保留逻辑索引从 0.08992 到 0.07872 ms。3828 行相同布局的单 wave 反慢 0.0008 ms，不改变已固定的 E。使用 DTK 26.04 hipcc -O3 -std=c++17 --offload-arch=gfx936 -fPIC -shared 直接编译 order512.hip 到 build/libr8_order512.so，bench.sbatch order512。

- [1432912](cp8-r8-stress-swa.csv) 4096、32768、130000 的 L0，两个版本各 5 次、每次额外检查 12 轮。240 个标记、共 2880 次通过。普通 compare.py 正确拒绝 STRESS 诊断，用 swa_check.py 单独复算，保留计时隔离。

### 设备启动上限修复

- 1432916 独立显存日志中出现 restore 使用 512 线程超过默认 256 的警告。复核 E 的两个 L2 分片及诊断，同一符号在每个进程报一次。未发现其他相同警告。原有数值审计通过，仍需符合设备编译器契约，E 及更早结果仅作为过程数据。
- 对尚未启动的 clean 1432876 做 scontrol hold，baseline 1432880 等待其完成。F 验收前必须重新运行保留缓存、显存等检查。E 的 [1432916 显存](cp8-r8-memoryE.csv) 保留。
- build.sh spread_bound spread_twin。gfx936 元数据中旧版 restore 的 max_flat_workgroup_size=256，bound 显式 512，twin 采用 256 线程、各处理两个位置。[1433111](cp8-r8-restore.csv) 两版 144 点，512 个位置分前后半行均无差异，错误位正常，大行计复制中位数 0.04392 与 0.04400 ms。[ISA](cp8-r8-isa-restore.csv) 无溢出。1433116 运行 spread live chunk body tight restore=spread_twin，1433118 使用 E 加 RESTORE=twin 的独立副本。

- [1432872 E 过程组](cp8-r8-warmE.csv) 64 例 560.892 → 494.496 ms，降 11.84%，长五例降 14.56%，L24 降 27.28%。[逐卡检查](cp8-r8-ranks-warmE.csv) R7 零偏差且 R8 有偏差的有效行来自 L3 的 32769 第 2、3、4 卡以及 65539 第 1 卡，均为原生短尾的间歇差异。KV 状态异常 4/5。仅作过程数据，另存 [1432917 独立入口](cp8-r8-standaloneE.csv)。
- [1433116](cp8-r8-twin.csv) spread_twin 组合的 32 点全通过。[1433118](cp8-r8-twin-real.csv) 五个真实 L2 长块 153.519 → 131.365 ms，降 14.43%，5/5 更快，35 轮有 34 轮胜出，KV 状态异常 0/0。每例 8 卡 × 7 轮的 spread_twin 命中数都是 56。两个作业日志均无超过线程上限的告警。F 配方使用 twin。验收脚本检查日志、每卡命中汇总及库哈希，跨组脚本复核设备元数据。

- [1432921](cp8-r8-edgesE.csv) 的 [八个形状分段表](cp8-r8-breakdownE.csv) 单独归档。E 的 524288 L2 打分与选择由 36.022 降到 29.038 ms，带插桩的整链路由 50.913 降到 42.275 ms。后续 F 重测同组。
- F 固定 RESTORE=twin，默认读取 libr8_spread_twin.so。保留 bound 作对照。更新 recipe、构建清单、测试及分支命中审计。

### F 八卡独立验收

- 0200990 作为正式计时源码，构建及测量参数同 E，切换 RESTORE=twin。1433203 重新测 warm，scontrol update JobId=1432876 Dependency=afterany:1433203 后 release。已检查两个等待原因均为 Dependency，1432880 等待 1432876。按提交时的同一目录动态加载 F 配方，核对三组 R8 配方和设备库摘要。
- 1433210 六例 TRACE=kv，1433214 两版各自进程显存，1433215 六例单独 CP8_VARIANT=r8final，1433217 八例 EDGES=1，分别与 E 对应检查同参数。独立诊断队列串行，最多占用一个额外节点。

- [1433210](cp8-r8-kvF.csv) F 和 R7 六个 L2 读写地址统计相同。4099、8193、16385 第 0 卡在槽 0 各写 2050、4097、8193 次。六例重映射及页面索引读取前 128 槽均为零。262147 未经过相同的写入口。
- F 以外的独立实验 [1433270](cp8-r8-aos.csv)，build.sh aos_select pair24 pair36 pair36_tails pair56 pair56_tails，bench.sbatch spread live chunk body tight test=ref,pair,pair,ref。对每项候选用一次 int2 写回 FP32 原始比特和 INT32 列号。32 个点核对值、选择集合、修复和拒绝路径。五个普通形状各两次取均值后合计 76.918 → 76.850 ms，前两个慢。[反汇编](cp8-r8-isa-aos.csv) 规整块 177 → 180 VGPR，16 KiB LDS、128 条静态 MMAC、无溢出。写操作减少，分桶取值行距加倍。收益很小且不稳定，放弃该布局。首次反汇编检查将选择器误当作矩阵核，已按符号分类再核对。

- 1433345 以 0200990 运行代码的独立副本 build/r8drain 加 [drain.patch](../../experiments/cp8_fusion/r8/drain.patch) 和 DRAIN=1。将 SWA、Extra 广播槽结束时原本在主流登记的等待提前至状态回读之前。仅作用于当前层、已进入采样路径的单带。ablate.sbatch drain on off，首例 8 次预热，其余 3 次，7 次配对，五个真实长 Full。

- c918d05 另行 git archive 导出 api、kernels、build.sh、experiments/cp8_fusion 和 s4b-attention-8rank 至 build/r8rebuildf，链接同一 third_party，显式设置 HYTLASS_ROOT，执行 build.sh release。rebuild.py build/r8rebuildf/build --save docs/results/cp8-r8-rebuild.csv，[比对](cp8-r8-rebuild.csv) 23 库的 gfx936 .text 及 156 个设备核的元数据检查全部通过，22 个 DSO 字节相同。唯一整库不同的 stable_csa 含绝对路径字符串与主机端差异。
- iterations.py 导出 E 的 576 个逐轮八卡最大值，用 stability.py 分别走原始逐卡 JSON 与 --iterations 复算 200 次配对重采样，输出经 cmp 完全相同。正式组使用 5000 次。

- [1433214](cp8-r8-memory.csv) 两个独立进程共 11 例。131072 L2 的调用峰值 4345.69 → 3312.80 MiB，最长 Full 3655.80 → 3393.54 MiB。L0 和 L3 的独立样本增长约 6 MiB。均无状态异常。

- 1433345 未进入计时，隔离目录缺少 build 链接，启动器拒绝缺少 libflashmla_hcu.so 的运行。在 build/r8drain 下链接 build 至上一级，确认源库 SHA256 为 efa66de664164628b2b53b37d4aa084cf37b470f8a1b32599d414524783aa605。1433454 原参数重提。

- 1433203 [保留缓存正式组](cp8-r8-warm.csv)，accept.py 保存并从原记录重算一致。[512 份逐卡记录](cp8-r8-ranks-warm.csv) 通过版本核对。总和 552.696 → 488.581 ms，降 11.60%，64/64 例，560/576 对。长五例降 14.46%，45/45 对，L24 降 26.30%，144/144 对。各版各有四次已知第 0 页状态差异。65539 L2 卡 6 在 R7 正式轮均与快照一致，R8 有 4/9 次差异，最大 0.02734375。
- 1433511 为 F 加 TRACE=tail、SEPARATE=1，32769、65539、262147 两种 CSA 各 4+24 次，afterany:1433217。额外诊断独立计数，不替换正式结果。

- [1433215 单独入口](cp8-r8-standalone.csv)，首例 5 次预热，其余 3 次，1 次计时，6 例 × 8 卡。运行 CP8_VARIANT=r8final，四种模式和短尾的分支及状态检查通过。

- [1433454](cp8-r8-ab-drain.csv) 登记等待提前后，五例关 → 开 R7 为 155.480 → 155.263 ms，F 为 132.643 → 132.159 ms，校正后净省 0.267 ms，260000 净慢 0.122 ms。每例两种 finish 各 56 次命中。收益不足以支持在发布版提前结束通信槽。
- [1433655](cp8-r8-ltgraph.csv) bench.sbatch lt_graph。四个大行 WqB，hipBLASLt GEMM 图捕获后分别执行全量刷新和 foreach 刷新。所有输出都与普通 hipBLASLt 加独立 RoPE 逐位相同，包含零行、零权重、不同位置和旋转表。T=4096 额外暂存 47333376 字节，当次权重及尺度全部复制，主机 170.69 → 106.05 微秒，设备区间 1.18712 → 1.18752 ms。各形状都没有足够收益。

- [1433217](cp8-r8-edgesF.csv) 同 F 加 EDGES=1，八例、每版 8 卡各四次，共 495 项轨迹序列。[按算子汇总](cp8-r8-breakdownF.csv) 的 524288 L2 为 51.516 → 42.717 ms，其中打分和选择 36.062 → 29.063 ms。130000 Reuse 诊断总时长 8.544 → 8.627 ms。插桩独立于正式数据。

- [1433739](cp8-r8-handoff.csv) build.sh handoff，bench.sbatch handoff。将 8 字节状态回读、按需执行原打分及 M19、调用原始页发布放在一个 HIP 主机入口，保留错误与退回信号。非并列、并列、候选不足或溢出标志、非法区间、超出暂存容量等 84 点均通过。15 个无并列的可发布配置耗时均值 0.36334 → 0.33038 ms。拒绝分支未改写选择或索引输出。
- 1433778 在 F 独立副本 build/r8handoff 加 [handoff.patch](../../experiments/cp8_fusion/r8/handoff.patch)，HANDOFF=1，ablate.sbatch handoff off on。260000、262144、524288 L2，CP8_FIRST_WARM=8 WARM=3 REPS=7。预留最多 8 个修复行，超过后回原处理。各环节其余配置不变。

- 1432876 [逐轮清缓存正式组](cp8-r8-clean.csv) 从 591.725 降至 536.868 ms，降 9.27%，[逐卡表](cp8-r8-ranks-clean.csv) 复算通过。两侧各有 4 次已知第 0 页差异。262147 L2 卡 4 的有效行在 R7 九轮均等于快照，F 有 3 次差异，峰值 0.01611328125。14 个慢例均为大行 SWA 和 Reuse。
- [1433778](cp8-r8-ab-handoff.csv) 同一节点关 → 开三例 94.002 → 93.837 ms，对应 R7 111.800 → 111.843，净收益 0.209 ms。保留实验。
- 对清缓存下的显存分配做追加消融。trial.sbatch 新增 TEST=clean，沿用 run.sh 的清缓存逻辑。1433871 使用 build/r8twin 的 F，ablate.sbatch lt off on，1433908 在独立副本 build/r8ltgraph 加 [ltgraph.patch](../../experiments/cp8_fusion/r8/ltgraph.patch)，ablate.sbatch ltgraph on off，均为 10/3 次预热、7 次测量。32768、130000、260000 L0 与 L3，131072、262144、524288 L2。图只绑定暂存地址，每轮重填输入、权重及两份尺度。

- [1433511](cp8-r8-rowsF.csv) F 的六例短尾每例 4+24 轮。65539 L2 卡 6 误差非零 R7 11 次、F 5 次，最高均 0.02734375。262147 L2 卡 4 分别 13、9 次，最高均 0.017578125。每版 3136 次有效行观测，Q 和 KV 相对首轮变化均为零。7616 个补齐行观测的所选 KV 及输出变化从 1834 次降到零。

### 延迟发布与跨层容量

- 1433994 使用发布版 F 的独立副本 build/r8postpone，应用 [postpone.patch](../../experiments/cp8_fusion/r8/postpone.patch)。保留分配器缓存，首例预热 8 次，其余 3 次，每例计 7 次，ablate.sbatch postpone on off。将单请求 CSA Full 的状态检查、重算和发布推迟到后端第一次取索引之前，要求同一层、同一批次和同一流，forward 结束时核实无挂起的索引。两份缓冲仍在本次 forward 内使用。
- 根据 1429399 的输出核对五字段总字节数。T=4096 每卡 18907136 字节，其中 Full 改写的物理和逻辑索引为 16777216 字节。复制消除仅为接口方案，未计入收益。

- 1433965 是 1432880 的第 0 片，8 例 SWA 数据已收齐。stability.py 增加按实际先后顺序分组的统计。正式 warm 和 clean 共 1152 对，分别以逐卡 JSON 和逐轮表复算 200 次重采样，cmp 逐字节一致。保留缓存先跑 R7 的 264 对降 11.54%，先跑候选的 312 对降 11.72%。

- 1434040 使用与 F 等价的显式开关，TEST=diagnostic8、TRACE=device、ALIGN=1，首例 5 次预热，其他 3 次，单独采集 32768 L0、524288 L2、32768 L3、524288 L24 的八卡时间线。1434054 使用 bench.sbatch counters F，指定先前通过双复制校准的 a02r1n12。4096×65536 校验集合、4096 列采样、16384 列切分，pmc.py JOB CSV --split 收取。旧的 1431932 用修改后的脚本复算文件不变。

- 1433994 尚在等待时复查 a6_live_gate.finish，发现该函数在模型调用后端 Attention 之前会以 core.sparse_page_indices 生成映射。因此修订 postpone.patch，让广播保持原位，映射在索引发布后立即执行。cp8_r8_prefetch.py 的 SHA256 必须是 8e132939f20f96ff26dfd837f3d4e578885de1a1c49edf352cac54e241feb1fe。前版没有运行。

- 1434054 因指定节点长时间排队，放宽了可选节点。在 a02r4n08 上两次 512 MiB 复制计数为读 8.31、6.56 KiB，写均为 256 MiB。1434094 在 a02r1n09 上为读 6.13、8.13 KiB，写约 256 MiB。两项的三次集合检查均通过，计数均整组弃用。1434126 在先前通过校准的 a02r1n12 上重新申请一张卡。
- 1433965、1434032、1434033 分别为 8 例原始基线 SWA、Full、Reuse，各有 64 份逐卡记录，有限性和状态通过。L24 实际形状按 T=1、3、16 划分，正式 warm 在三个子集的降幅分别为 20.44%、16.93%、28.49%。

### 大行分配器专项检查

- [1433871](cp8-r8-ab-lt-clean.csv) 的 9 例在逐轮清缓存下关闭 LT 后，使用 R7 的 Triton 展开和按形状复用的 Q 缓冲。由关到开时，R7 为 155.582 → 156.170 ms，候选为 134.598 → 143.390 ms，扣除 R7 的差异后净增 8.205 ms。九例每例净慢 0.759 至 1.037 ms。每例开启时 56 次 lt_qb，关闭时 56 次 cached_qb。配置均为 clean，未设置 KEEP_CACHE。1434150 在同一个 build/r8twin 做保留缓存消融，顺序 on off，在 9 例基础上补 130000 与 260000 的 L2。
- 1433994 的启动日志已核对 cp8_r8_prefetch.py 的哈希为 8e132939 开头的修正版。

### F 的三组全量验收

- [原始清缓存](cp8-r8-baseline.csv) 1432880 的 JobIDRaw 为 1433965 1434032 1434033 1434092 1434118 1434152 1434153 1432880，864.993 → 535.222 ms，降 38.12%，64/64，575/576。两侧第 0 页异常各 4 次。262147 的有效行和补齐行复查见[逐卡结果](cp8-r8-ranks-baseline.csv)及报告。
- release.py 三组 1536 份 JSON、35 项标识一致，[核验清单](cp8-r8-release.json)。iterations.py 导出 [1728 对](cp8-r8-iterations.csv)，stability.py 用逐卡数据和离线表复算 [5000 次重采样](cp8-r8-stability.csv)，cmp 一致。
- 1434040 使用 aligned.table("1434040","F") 导出 [F 设备轨迹](cp8-r8-aligned-F-cost.csv) 与[通信明细](cp8-r8-aligned-F-collectives.csv)。[1434126](cp8-r8-pmcF.csv) 用 bench.sbatch counters F 在 a02r1n12 完成三轮，校准通过。pmc.py 1434126 docs/results/cp8-r8-pmcF.csv --split 可复算。

- [1433908](cp8-r8-ab-ltgraph-clean.csv) 清缓存同节点开关图路径，基准 157.401 → 157.652 ms，候选 145.654 → 139.192 ms，校正后净省 6.713 ms，9 例方向一致。各例 56 次 lt_graph 和 lt_qb。1434265 在相同副本用 11 例、保留缓存做 off on 比较。
- [1433994](cp8-r8-ab-postpone.csv) 五例延期发布的 F 关 → 开为 134.039 → 133.053 ms，R7 同步从 155.427 降至 155.136 ms。校正后节省 0.696 ms，130000 增加 0.180 ms。每例 56 次 postpone、postpone_remap、postpone_consume 一一对应，无回退。
- 1434311 以 F 的隔离副本 build/r8bridge 加 [bridge.patch](../../experiments/cp8_fusion/r8/bridge.patch)，使用 libr8_handoff.so，仍以 POSTPONE=1 控制。ablate.sbatch postpone off on，保留缓存，五个长 Full，预热 20/5、计时 9。单带不变，合并带在主机等待前准备参数和最多 8 行的备用缓冲。

### 同轮比较三条 WqB 路径

- [1434150](cp8-r8-ab-lt-warm.csv) 的两组 R7 控制值从 201.294 变为 199.275 ms，11 例 F 关闭到开启 LT 从 173.860 变为 173.907 ms。开关组差 0.047 ms，远小于两控制组的差，不能仅按跨组相减决定分发。
- 1434373 在独立副本 build/r8direct 应用 [direct.patch](../../experiments/cp8_fusion/r8/direct.patch)，CP8_R8_DIRECT=qb、LTGRAPH=1 和 F 其余选项。trial.sbatch 的 11 例与 1434150 相同，10/3 次预热，9 次计时，每轮轮换 r8_lt、r8_triton、r8_graph 的起始位置。分配器保留缓存。三侧均执行 R8，仅比较 WqB。记录实际标签与位置。用 [direct.py](../../experiments/cp8_fusion/r8/direct.py) 汇总。

### G 的独立副本验证

- [1434265](cp8-r8-ab-ltgraph-warm.csv) 11 例开图后候选 177.527 → 177.142 ms，R7 同一组 202.055 → 202.192 ms，校正后省 0.521 ms。1434373 统计脚本最初把第 0 轮额外串行 Q 校验当成重复调用。现要求第 0 轮 2 次 Q、正式轮 1 次 Q，图只在副流生效。
- [1434311](cp8-r8-ab-bridge.csv) 将延迟发布和原生合并带修复结合。五例关时 R7 → F 为 151.608 → 129.537 ms，开时为 154.776 → 131.203 ms，开组降 15.23%，校正后五例共省 1.502 ms，未经校正的候选耗时增加 1.666 ms。较宽三例各 72 次 native_handoff。1434411 在相同副本上关 LT，运行 11 例 20/5 次预热、9 次计时。
- 1434417 使用 build/r8releaseg 的 G，关闭 LT，开启 POSTPONE 和 HANDOFF，首例预热 7 次，其余 3 次，3 次正式。原生修复变为独立开关。新增 cp8_r8_publication.py 管理本层发布、映射和消费，限制层、批次、页池、挂起的传输和执行流。check_publication.py 对九种异常以及每次异常后的下一次正常调用通过。

### G 进入正式配对

- [1434373 三路逐轮轮换](cp8-r8-direct-qb.csv) 11 例 176.111、172.834、175.183 ms，依次为普通 hipBLASLt、Triton 和固定图。五个长 Full 为 132.342、130.875、131.896 ms。Triton 在 11 例均最快，G 不再默认启用 LT。保留 hipBLASLt 独立选项。每种路径在三个位置各 3 轮，保留每个版本的 9 个八卡最大值。
- [1434411](cp8-r8-bridge-triton.csv) 11 例 200.033 → 171.436 ms，五个长 Full 154.563 → 129.387 ms，降 16.29%。[1434417](cp8-r8-pilotG.csv) 工程化 G 十例 191.230 → 161.061 ms，长五例 155.856 → 130.390 ms，降 16.34%。所有正式长行样本命中发布守卫，状态正常。未据此代替正式计时。
- G 代码 8a5365f。独立构建 build/r8rebuildg 使用 8a5365f 的 git archive，复用原 third_party 和 HYTLASS_ROOT，[24 库](cp8-r8-rebuildG.csv) 的 158 个核设备代码与元数据一致。23 个 DSO 全文件一致，stable_csa 主机部分与 F 同样有差异。
- 三组 G 的数组为 warm 1434480、clean 1434482、baseline 1434484。用 run.sh、CP8_R8_RELEASE=1、CP8_SHARDS=8、CP8_FIRST_WARM=20、WARM=5、REPS=9、--array=0-7%3，后一组在前一组结束后执行。测试期间冻结源码和使用中的 DSO。

- G 的独立诊断按 afterany 串行运行。1434492 使用 independent.sbatch 11 例两进程 4/2 预热、3 次计时。1434493 TRACE=kv 六例。1434495 EDGES=1 八例各 4 次。1434501 TRACE=tail、SEPARATE=1，32769、65539、262147 的 L2/L3，各 4+24 次。1434504 四种模式各一次独立八卡 device、ALIGN=1 轨迹。1434505 使用 CP8_VARIANT=r8final 单独入口六例。
- 1434519 使用独立目录 build/r8rejectg 在 8a5365f 后应用 [rejectg.patch](../../experiments/cp8_fusion/r8/rejectg.patch)。五个长 Full 各测 1+1 次。先保存本轮有效发布，填充无效索引，注入溢出标记并重新进入同一状态处理函数。要求原始稠密回退的物理与逻辑索引均和本轮正常值逐位相同。完全不使用其计时。

- [1434492](cp8-r8-memoryG.csv) 11 例独立显存诊断通过，G 在 131072 Full 与 524288 Full 的总峰值为 3312.65 和 3394.30 MiB。最长形状工作区 487.16 MiB。相比 F 将 256 MiB 的主 Q 归回工作区。[1434493](cp8-r8-kvG.csv) 六例 12 行与 F 除作业号外完全一致，重映射和选中页均未触及前 128 槽。

- 1434495 使用 edges.py 1434495 和 breakdown.py 1434495 分别保存 [G 轨迹](cp8-r8-edgesG.csv) 及[算子表](cp8-r8-breakdownG.csv)。最长 Full 的主机 Indexer 3.379 ms，消费端 Attention 主机区间 28.970 ms，GPU select 29.018 ms。等待已转移，分析以整链路计时为准。

- [1434480 正式主指标](cp8-r8-warmG.csv) 的 JobIDRaw 为 1434486 1434487 1434488 1434580 1434581 1434582 1434628 1434480。accept.py 已生成并复算一致，[逐卡表](cp8-r8-ranks-warmG.csv) 已归档。64 例 543.390 → 473.473 ms，降 12.87%，62/64，556/576，五个长 Full 降 16.21%，L24 降 26.48%。KV 异常 4/4。两例慢于 R7，1434683 另测 16384 L0、L3 及 16385 L0、L3、8192 L0、8193 L3，20/7 预热，27 次计时，不替换原样本。

- 1434501 使用 rows.py、tail_ranks.py 分别复算[逐行](cp8-r8-rowsG.csv)和[逐卡](cp8-r8-tail-ranksG.csv)。六例 1152 次逐卡正式回放中，有效行与快照不同 575 → 578 次，补齐行 912 → 1008 次。warm 的两个有效行异常位置均在 R7 同卡复现。相对本版首轮有效行输出改变 803 → 930 次，所选 KV 内容不变，原生 Attention 自身存在波动。

- 1434504 通过 aligned.table 导出 [G 的 32 条逐卡记录](cp8-r8-aligned-G-cost.csv) 与[通信明细](cp8-r8-aligned-G-collectives.csv)。最长 Full 主机发射中位数 84，单次回读 8 B。插桩使该例通信区间增至 251.61 ms，不作净耗时。

- [1434505 独立 G](cp8-r8-standaloneG.csv) 六例使用 independent.py 1434505 加 --single 检查。48 份逐卡记录、208 次调用和 96 次状态核验，按库名对主测所有已载入库汇总，独立运行记录的 22 个库哈希均一致。选项只差 CP8_R8_TEST 的配对标签。

- 1434519 使用 recovery.py ../replay-results/fusion-1434519 docs/results/cp8-r8-recoveryG.csv 复核，[强制溢出](cp8-r8-recoveryG.csv) 80/80 物理和逻辑索引逐位一致，随后重映射并消费，48 次原生交接，32 次中等宽度，持久状态均通过。

- 1434764 在 1434683 之后运行。沿用 warmG 的 r8_options，另加 CP8_R8_EDGES=1，依次回放 4096、32769、65539、262147、524288 的 L24。首例预热 6 次，其他 4 次，各计 8 次。目标是补齐 T=1、3、16 的同作业分段诊断，不能替代正式测试。

- [1434482 正式清缓存](cp8-r8-cleanG.csv) 的 JobIDRaw 为 1434672 1434673 1434674 1434710 1434722 1434723 1434766 1434482。accept.py --verify 一致，[逐卡表](cp8-r8-ranks-cleanG.csv) 归档。64 例 603.864 → 529.212 ms，降 12.36%，63/64，555/576，长 Full 降 15.31%，L24 降 24.57%。KV 前两例 4099、8193 L2 rank 0 各版 4 次，R7 另有 16385 L2 rank 0 的首末两次，仍为第 0 页。

- [1434683 慢例复测](cp8-r8-recheckG.csv) 六例 34.631 → 34.069 ms，146/162 对快。16384 L0 仅 15/27 对快，16385 L3 有 26/27 对快。保留原主测两处退化。

- [1434764 小行算子](cp8-r8-breakdown24G.csv) 及[轨迹](cp8-r8-edges24G.csv) 共 247 条序列。breakdown.py 1434764 加输出文件及 --repeats 8，核验每版每卡 8 次。旧作业 1434495 采用默认 4 轮，结果与原表逐字节一致。T=3 的两例 G 主机准备 1.806 与 1.820 ms，Attention 设备区间 0.869 与 2.185 ms。

- [1434484 原始清缓存](cp8-r8-baselineG.csv) 的 JobIDRaw 为 1434862 1434883 1434897 1434922 1434933 1434943 1434968 1434484。accept.py --verify 一致，[逐卡表](cp8-r8-ranks-baselineG.csv) 已归档，64 例 869.213 → 519.943 ms，降 40.18%，64/64，574/576。KV 状态 4/4。三组 [release.py 检查](cp8-r8-releaseG.json) 35 项版本标识一致，[逐轮计时](cp8-r8-iterationsG.csv) 核验 1728 对，按 5000 次配对重采样生成[稳定性表](cp8-r8-stabilityG.csv)。离线复算 build/r8-offlineG.csv 与表逐字节相同。

### R8 收尾

- 计算代码 8a5365f，独立运行 CP8_VARIANT=r8final。R7 起点 f5d1fdf 和原始版本 2bfb081 保留。未修改默认库。发布入口和开关见[运行说明](../../experiments/cp8_fusion/r8/README.md)。
- warm 1434480 的原始编号为 1434486 1434487 1434488 1434580 1434581 1434582 1434628 1434480。
- clean 1434482 的原始编号为 1434672 1434673 1434674 1434710 1434722 1434723 1434766 1434482。
- baseline 1434484 的原始编号为 1434862 1434883 1434897 1434922 1434933 1434943 1434968 1434484。
- 本轮保留 G。停止扩展局部图、继续切分和增加预取深度的依据见[消融与失败原因](cp8-r8.md#方案取舍与消融)。真实连续层的页池生命周期、并发调度和端到端 TTFT 需要完整模型环境。测试目录中未完成的发布作业为零。
