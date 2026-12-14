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
