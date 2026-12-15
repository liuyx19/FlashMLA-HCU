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
