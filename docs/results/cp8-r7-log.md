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
