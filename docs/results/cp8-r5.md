# 第五轮 CP8 注意力优化

起点为 GitHub 2bfb081 的第四轮提交 6c1bb5e。保留原始 API、第四轮 SWA 库和 Top-K 选择。CP8_VARIANT=r5 启用第五轮。r5csa 只启用新增的 640 槽位融合。两者均继承第四轮。

## 全量配对结果

[64 例明细](cp8-r5-final.csv) 来自 1422006 的 8 个分片，512 份逐卡结果。每例为最后一个 Prefill 分块的单层注意力，从 hidden states 至 WoB，含 CP 通信、索引和发射等待。在同一节点内交替执行第四轮与第五轮，每轮取八卡 GPU event 最大值，取 9 轮中位数后逐例求和。全部快照等次数参与，不能外推为整模型 TTFT。墙钟合计 693.104 → 680.350 ms，下降 1.84%。未测量硬件峰值利用率。

| 范围 | 更快例数 | 第四轮 ms | 第五轮 ms | 降幅 | 更快的配对轮次 |
|---|---:|---:|---:|---:|---:|
| 全部 |46/64|690.544|677.795|1.85%|386/576|
| 新增优化 |23/26|411.498|399.273|2.97%|206/234|
| 仅新增 CSA 融合 |18/21|249.844|241.736|3.25%|163/189|
| 同时调整得分调度 |5/5|161.654|157.537|2.55%|43/45|
| 沿用第四轮 |23/38|279.046|278.522|0.19%|180/342|

仅看新增优化，L3 的 13 例全胜，合计降低 5.28%。L2 的 13 例有 10 例更快，合计降低 1.95%。524288 L2 为 61.517 → 59.179 ms，下降 3.80%。同时改变两个环节的算例未单独拆分全链路贡献。4096、8192、8193 的 L2 中位数分别慢 0.84%、0.06%、0.77%，各有 4、5、4 对更快，保留原先按尺寸启用的规则，未按事后结果挑选。明细中 csa_pack 和 score_hits 反映本轮命中，hits 仍是此前 WoA 的命中次数。

所有输出有限，26 例同序检查通过。与抓取参考比，两版在这 26 例上的最大绝对误差同为 0.05078125，全量同为 2.78125。独立回放未逐位一致。L2 的 4099、8193 两版各有 2 次持久状态检查失败。16385 L2 仅第五轮多 1 次，共 4 对 5 次失败。额外差异为 rank 0 的 state['kv'][2][0] 中 127 字节。第四轮历史测试同一位置也曾出现 255 与 1 字节差异。此尺寸未改变得分调度，新增融合只读 KV。现有结果无法完全排除回放不稳定性，暂保留实验开关。

## CSA 输出融合与同序检查

在 L2 和 L3、每卡 512 至 4096 行、实际索引宽度为 640 且已启用 Q 融合时，沿用第四轮的寄存器内 BF16 舍入、逆旋转、跨 wave 峰值交换和 WoA INT8 输入写回。每卡 T 行节省 2 × T × 64 × 512 × 2 字节 BF16 逻辑读写，T=4096 时为 512 MiB。实际 HBM 流量受缓存影响。仍限单一 WoA 消费者的回放环境。

640 槽位路径用 atomicAdd 分配桶内位置。两个独立调用的索引顺序可能不同，导致 BF16 输出、量化值及 LSE 的浮点差异。首次预热让同一个融合核额外记录该次排序结果，核对有效索引多重集合以及紧凑前缀。独立 BF16 参考构建仅替换排序，读取记录的顺序和有效长度，保留原 QK、在线 softmax、PV 及 BF16 写回，再运行 M77。逐项核对 INT8、FP32 尺度、最大值和 LSE，并沿用 WoB 输入检查。正式计时不记录、不重放。验证聚焦同序计算正确性，未要求两次独立执行的原子排序相同。

[四例试跑](cp8-r5-pilot.csv) 使用作业 1421984。32768 L3 虽有 6/7 对更快，两组中位数却为 11.321 和 13.146 ms。保留这次反例。全量预先固定每个分片首例预热 20 次，其余 5 次，每版计时 9 次。

## 长序列得分调度

[扫描明细](cp8-r5-score.csv) 对应 1421995。对 8 种真实分块形状各扫描 12 组参数。每卡每种配置取预跑后 13 次 GPU event 中位数，表中再取 8 卡中位数。96 组共 768 份记录均与同一输入的原 FP32 得分逐位相同。每种形状扫描首次出现的分块。全链路首次预热另行比较所有命中分块。

| Q 行 × K 行 | Q 分片数 | 分配方式 | 第四轮 ms | 局部最优 ms |
|---|---:|---|---:|---:|
|1024 × 262144|8|连续|8.871|7.981|
|2048 × 131072|8|交错|7.990|7.449|
|4096 × 65536|16|交错|7.342|7.045|
|4096 × 32768|32|连续|3.321|3.147|
|4096 × 16384|32|连续|1.345|1.206|

增加 Q 分片会增加重复 K 解码，但让更多 CTA 同时参与。连续与交错分配的收益随尺寸变化。另三种形状的最好观测降幅不到 0.2%，维持第四轮实现。未修改模型的索引数量、Top-K 选择或跨卡传输。

## 复现

在八卡源码目录执行。原始回放在上一级 replay-results 下，以 fusion-作业号分目录。默认库与第四轮 libcp8_pack.so 需存在。

```bash
env HIP_PATH=/public/software/compiler/dtk-26.04/hip ROCM_PATH=/public/software/compiler/dtk-26.04 HIPCC_COMPILE_FLAGS_APPEND=--gcc-toolchain=/public/software/compiler/gcc-11.4.0 AICC=/public/software/compiler/dtk-26.04/bin/aicc HYTLASS_ROOT=../../../third_party/hytlass CP8_ORDER=save bash build.sh
env HIP_PATH=/public/software/compiler/dtk-26.04/hip ROCM_PATH=/public/software/compiler/dtk-26.04 HIPCC_COMPILE_FLAGS_APPEND=--gcc-toolchain=/public/software/compiler/gcc-11.4.0 AICC=/public/software/compiler/dtk-26.04/bin/aicc HYTLASS_ROOT=../../../third_party/hytlass CP8_ORDER=replay bash build.sh
env CP8_PAIR=r4,r5csa CP8_CASES=length-32768-v6/layer3,length-4099-v6/layer2,length-130000-v6/layer3,length-524288-v6/layer2 CP8_FIRST_WARM=12 WARM=4 REPS=7 sbatch experiments/cp8_fusion/run.sbatch
env CP8_SCORE_SCREEN=1 CP8_VARIANT=r4 CP8_CASES=length-524288-v6/layer2,length-262144-v6/layer2,length-131072-v6/layer2,length-65536-v6/layer2,length-32768-v6/layer2,length-260000-v6/layer2,length-130000-v6/layer2 WARM=1 REPS=1 sbatch experiments/cp8_fusion/run.sbatch
env CP8_PAIR=r4,r5 CP8_SHARDS=8 CP8_FIRST_WARM=20 WARM=5 REPS=9 sbatch --time=00:40:00 --array=0-7 experiments/cp8_fusion/run.sbatch
python3 experiments/cp8_fusion/r5_score.py build/cp8-1421995.log
python3 experiments/cp8_fusion/compare.py ../replay-results/fusion-1422057 ../replay-results/fusion-1422081 ../replay-results/fusion-1422096 ../replay-results/fusion-1422097 ../replay-results/fusion-1422098 ../replay-results/fusion-1422099 ../replay-results/fusion-1422144 ../replay-results/fusion-1422006 --csv docs/results/cp8-r5-final.csv
python3 experiments/cp8_fusion/r5_summary.py docs/results/cp8-r5-final.csv
```

两份新库的 SHA256 分别为 90fe2271b035dc6a01ecc495b4475ff417abf056b0bfea2d3a4d2223bd2bf418 和 c3d54273e07b7b017b3aef646e7832e86127908431893ffa3099dc5a9042886b。
