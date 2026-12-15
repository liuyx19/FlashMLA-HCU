# CP8 第八轮入口

所有命令从 `FlashMLA-HCU/build/8rank-baseline/source` 执行。实验使用当前工程的八卡回放包、固定库和真实快照。依赖、指标、异常、集成限制见[完整报告](../../../docs/results/cp8-r8.md)，作业号与隔离补丁见[实验记录](../../../docs/results/cp8-r8-log.md)。

## 构建与运行

[build.sh](build.sh) 根据 [libraries.sh](libraries.sh) 构建发布所需的 R8 库，保留原始 FlashMLA 库和前几轮产物。旧版 R7 依赖已经构建时执行以下命令。前两行可在准备阶段执行，第三行将所有算例分为八片，单独运行 R8。

```bash
bash experiments/cp8_fusion/r8/build.sh release
bash -e experiments/cp8_fusion/r8/recipe.sh
env CP8_VARIANT=r8final CP8_SHARDS=8 CP8_FIRST_WARM=20 WARM=5 REPS=9 sbatch --array=0-7%3 experiments/cp8_fusion/run.sbatch
```

正式配对使用下面的入口。每组都在同一节点分别执行两版，先后顺序逐轮交换。将 `warm` 换为 `clean` 或 `baseline` 可分别测 R7 清缓存及原始版本清缓存。正式计时不使用诊断选项。提交前清理终端遗留的 `CP8_R8_TRACE`。

```bash
env -u CP8_R8_TRACE CP8_R8_RELEASE=1 CP8_R8_TEST=warm CP8_SHARDS=8 CP8_FIRST_WARM=20 WARM=5 REPS=9 sbatch --array=0-7%3 --time=00:45:00 experiments/cp8_fusion/r8/run.sh
```

## 单项开关

[recipe.sh](recipe.sh) 读取时会清除试验变量。先加载配方，再用子 Shell 取消单项，提交时不设置 `CP8_R8_RELEASE`。下例仅演示关闭大行直接通信分支，采用同一 R7 对照。

```bash
(
    set -e
    unset CP8_R8_TRACE CP8_R8_TEST CP8_R8_RELEASE
    source experiments/cp8_fusion/r8/recipe.sh
    unset CP8_R8_WIDE_CP
    export CP8_SHARDS=8 CP8_FIRST_WARM=20 WARM=5 REPS=9
    sbatch --array=0-7%3 --time=00:45:00 experiments/cp8_fusion/r8/run.sh
)
```

下表省略前缀 `CP8_R8_`。可单独取消右列描述的优化。带依赖的组合必须满足原始张量契约，非发布实验的额外内核需单独编译。

|开关|范围与分发|
|---|---|
|FRONT、FRONT_LOCAL|T≤16 的联合前段和非 CP 写入布局。关图后使用小行联合投影或通用投影|
|QA、Q、OB、RMS、INDEX、SPARSE|小行输入、主 Q、输出、归一化、Indexer 投影和稀疏选择。图已覆盖的部分需先关图才能测单项|
|EARLY、LT、FAST|大行 Q 副流、可选 hipBLASLt 行数下限、已编译的 Triton 启动参数。G 保留 Triton 融合旋转，不设 LT|
|BANDS_MODE、MEDIUM、JOIN|紧凑带批处理、中等宽度入口和大宽度拆分|
|SCORE、BINS、EMIT、SAMPLE、SPREAD|门槛、精确选择与发布前校验。取消 SAMPLE 会回到长前缀原序，需同时关闭 READ|
|RESTORE、PROJECTIONS|发布版固定为 twin、v2。列号恢复每组 256 线程，每线程处理两个位置。bound 仅用于已另编译显式 512 线程上限的对照试验。旧版 spread 不用于验收|
|READ、REPAIR、SUBSET、BODY|FP4 双布局、分带和单带边界行重算、完整前缀内核|
|META、MAP、SWA、DELAY、CHUNK、WAIT|压缩页元数据、映射及 SWA 与 Extra 通信时机。MAP 依赖 META，分段依赖延后预取和采样筛选|
|CPG、WIDE_CP|原 CP8 组直接 AllGather，后者把适用范围由 T≤16 扩大至 T≤4096|
|POSTPONE、HANDOFF|前者把长 Full 的状态回读及索引发布推迟到同一 forward 进入 Attention 后端，后者将合并带修复与发布交给原生入口。可分别关闭，先执行 `python3 experiments/cp8_fusion/r8/check_publication.py` 核验主机控制流|
|STABLE、PAD|640 槽固定桶内次序和单请求短尾补齐行保护|

## 结果检查

[accept.py](accept.py) 检查原始记录及配方，[audit_pairs.py](audit_pairs.py) 逐卡比较有效行与补齐行，[release.py](release.py) 核对三组提交，[stability.py](stability.py) 对九轮做 5000 次配对重采样。命令和数据目录见[复现与核验](../../../docs/results/cp8-r8.md#复现与核验)。[repeat.py](repeat.py)、[rows.py](rows.py)、[independent.py](independent.py) 分别处理固定输入、短尾以及独立显存诊断。单卡实验和插桩时间不纳入正式合计。
