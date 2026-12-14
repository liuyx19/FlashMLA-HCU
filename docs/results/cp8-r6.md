# 第六轮 CP8 注意力优化

起点为 GitHub 2bfb081 的第五轮实验分支 2361ac1。发布版 46b153d 仍保留在 release/cp8-fusion-r5。第六轮在本地 opt/cp8-fusion-r6，默认执行方式不变。建议使用 CP8_VARIANT=r6final 做后续实验。

## 八卡实测

每次测量覆盖同一组 16 个长度、4 层、64 个最后分块快照。每个快照在同一节点交替运行 R5 与候选，每版每轮重新加载，计时从 hidden states 到 WoB。每轮取 8 卡 GPU event 最大值，每例取 9 轮中位数，各例等权求和。每个分片首例预热 20 轮，其余预热 5 轮。每组独立配对，不能跨组直接相减。未测整模型 TTFT 或硬件峰值利用率。

| 试验 | 作业 | R5 ms | 候选 ms | 降幅 | 更快例数 | 持久状态失败 R5 / 候选 |
|---|---|---:|---:|---:|---:|---:|
| [A 发射缓存及大尺寸 hipBLASLt](cp8-r6-a.csv) |1422922|680.659|676.589|0.60%|37|4 / 4|
| [B 叠加小尺寸 HIP 和中尺寸分块](cp8-r6-b.csv) |1423092|677.465|674.393|0.45%|37|5 / 6|
| [最终，仅在小中尺寸启用](cp8-r6-final.csv) |1423188|678.471|672.527|0.88%|45|4 / 5|

| 最终路径，每卡行数 | 例数 | R5 ms | R6 ms | 降幅 | 更快例数 | 更快轮次 |
|---|---:|---:|---:|---:|---:|---:|
| 1、3、8、16 |25|159.440|154.325|3.21%|25|212 / 225|
| 512、513、1024、1025 |12|97.378|96.786|0.61%|7|77 / 108|
| 新路径合计 |37|256.818|251.111|2.22%|32|289 / 333|
| 2048 至 4096，沿用 R5 |27|421.652|421.416|0.06%|13|123 / 243|

全量墙钟合计 681.040 → 675.132 ms。新路径节省约 5.707 ms，未改动路径的 0.236 ms 差异按波动处理。A、B 在 27 个大输入上分别变慢 0.38%、0.65%，因此整段回退。最终组为独立复测，未拼接各组最快值。三组的小输入降幅分别为 3.24%、3.26%、3.21%，未证明 HIP 单独优于缓存 Triton 的整链效果。

## 实现和筛选

- 小输入 WqA+KV 用自写 gfx936 HIP。每 CTA 处理 16×16 输出，4 个 wave 分摊 K，LDS 规约 INT32 部分和，按行尺度再通道尺度转换到 BF16。首版操作数和第二版写回映射均出错，单卡 1422929 读出 1、5、9、13 等行号，修正为 lane/16 + 4*i 后，1422951 使用真实输入逐位比较。T=16 的 WqA 从 130.5 降至 57.8 微秒。
- 小输入 WqB 使用 Triton 32×128×64，保持先乘行尺度。WoA 复用分组投影。缓存仅保留编译后的启动入口和特化信息，每次传入当前指针和流。依赖本集群 Triton 启动 ABI。未缓存模型数据。
- 中输入 WqB 保留 GEMM、反量化及 RoPE 融合，调整为 128×128×128。WoA 采用 128×256×64 或 128×128×128。保留 R5 的 FlashMLA 末端逆 RoPE 和 WoA 输入量化复用。WoB 保持原路径。
- 比较 LightOP、hipBLASLt、Triton、HIP 及分组分块。参考 DeepInfer 的投影融合思路，在 HCU 现有框架内实现，未直接移植官方 CUDA 库。未改 FlashMLA 主体和 CP 通信，未实现新的持久化 GEMM 或 WoA 与 WoB 单核融合。单算子与全链路分别测量。
- [筛选](cp8-r6-screen.csv)含错误版本及负结果。1422771 首版小输入 R5 含预热校验，不用于小尺寸选型。1422821 为操作数修正，1422951 为行映射修正，1422967 为中大尺寸分块。仅用 8 卡完整且不等数为零的结果选型。每卡 13 次中位数再取卡间中位数。[五例试跑](cp8-r6-pilot.csv)为 1422864。

## 正确性边界

最终 512 份逐卡记录均有限，输出形状及 FlashMLA 调用次数一致。首次预热校验改动投影、旋转后 Q、WoB 输入 INT8 及尺度，保留 R5 CSA 同序校验。与采集参考的全量最大绝对误差两版均为 2.78125。独立回放包含原子分桶顺序差异，未达到全链路逐位一致。

4099、8193 的 L2 两版各有 2 次持久状态检查失败。16385 L2 在最终组多 1 次，作业 1423522、rank 0、预热第 0 轮，state['kv'][2][0] 中 129 字节不同，r6_hits 为空。该尺寸使用 R5，历史第五轮同位置也出现过差异，尚未确认根因。保留实验开关，不作无误差发布结论。

## 复现

在八卡源码目录执行，需要原有运行包、R5 三份融合与校验库及默认基线库。正式测量关闭筛选和诊断开关。

```bash
env HIP_PATH=/public/software/compiler/dtk-26.04/hip ROCM_PATH=/public/software/compiler/dtk-26.04 HIPCC_COMPILE_FLAGS_APPEND=--gcc-toolchain=/public/software/compiler/gcc-11.4.0 /public/software/compiler/dtk-26.04/bin/hipcc -O3 -std=c++17 --offload-arch=gfx936 -fPIC -shared experiments/cp8_fusion/r6_small.hip -o build/libr6_small.so
env CP8_PAIR=r5,r6 CP8_SHARDS=8 CP8_FIRST_WARM=20 WARM=5 REPS=9 sbatch --time=00:40:00 --array=0-7 experiments/cp8_fusion/run.sbatch
env CP8_R6_TUNED=1 CP8_PAIR=r5,r6 CP8_SHARDS=8 CP8_FIRST_WARM=20 WARM=5 REPS=9 sbatch --time=00:40:00 --array=0-7 experiments/cp8_fusion/run.sbatch
env CP8_PAIR=r5,r6final CP8_SHARDS=8 CP8_FIRST_WARM=20 WARM=5 REPS=9 sbatch --time=00:40:00 --array=0-7 experiments/cp8_fusion/run.sbatch
python3 experiments/cp8_fusion/compare.py ../replay-results/fusion-{1423517,1423518,1423519,1423520,1423521,1423522,1423523,1423188} --csv docs/results/cp8-r6-final.csv
python3 experiments/cp8_fusion/r6_summary.py docs/results/cp8-r6-{a,b,final}.csv
```

最后两条命令使用已完成作业。重跑后替换为对应分片实际作业号。CSV 中 hits 为原有 WoA 计数，r6_paths 才表示本轮执行路径。
