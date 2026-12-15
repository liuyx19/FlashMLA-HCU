# CP8 第八轮进度与恢复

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
