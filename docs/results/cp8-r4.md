# CP8 八卡注意力第四轮优化

从 GitHub 2bfb081 的八卡链路继续优化，直接对照为第三轮 f1de2d8 的 r3final。分支 opt/cp8-fusion-r4，使用 CP8_VARIANT=r4 显式启用。冻结库 SHA256 为 efa66de664164628b2b53b37d4aa084cf37b470f8a1b32599d414524783aa605。新库独立构建，原始库与第三轮入口仍可使用。

## 全量结果

[64 例明细](cp8-r4-final.csv) 对应 Slurm 数组 1409958，8 个分片全部完成，512 份 rank 记录齐全。hits 是原有 WoA 命中计数，第四轮覆盖看 packed 和 topk_hits。全量 wall 合计由 705.069 ms 降至 685.820 ms。

| 路径 | 加速例数 / 总数 | r3final 合计 ms | r4 合计 ms | 耗时下降 |
| --- | ---: | ---: | ---: | ---: |
| 全部 | 37 / 64 | 702.536 | 683.345 | 2.73% |
| 第四轮改动 | 16 / 16 | 270.745 | 251.233 | 7.21% |
| 其中 SWA | 13 / 13 | 128.617 | 121.018 | 5.91% |
| 其中 Top-K | 3 / 3 | 142.129 | 130.214 | 8.38% |
| 沿用第三轮 | 21 / 48 | 431.790 | 432.112 | −0.075% |

L2 的 260000、262144、524288 长度分别由 34.686、38.440、69.003 ms 降至 32.816、36.301、61.097 ms。三个算例均 7 对全胜。13 个 SWA 快照的所有回放与采集输出逐位一致。三个 Top-K 快照的两版输出都与采集值有差异，最大绝对误差逐例分别同为 0.03662109375、0.03125、0.046875。全部输出有限，16 个改动算例的持久状态检查均通过。

对照与候选在全部快照的持久状态检查失败数分别为 4 和 6。4099 与 8193 的 L2 每版各失败两次。16385 L2 仅候选多出两次，均为 rank 0 的 state['kv'][2][0]，分别相差 255、1 字节。三者均未走新路径。上轮 16385 L2 也曾在 r2paired 出现一次，仍未排除原链路不稳定性。保留失败记录及实验开关，不宣称全量通过。

## 测量方法

原有 64 个真实快照，各用完整 8 卡回放同一注意力链。每个快照交替先后顺序、每版预热 4 次，分片第一例增加到 16 次，每版计时 7 次。每轮先取 8 卡 GPU event 耗时最大值，再取 7 轮中位数。分组耗时是这些中位数之和，所有快照等次数参与，不能当成单请求延迟。并列提供 host wall 时间。指标覆盖输入投影、KV 处理和通信、索引、FlashMLA、输出投影等实际调用。未采本轮硬件峰值计数器，耗时变化不等于硬件峰值利用率变化。

## 两项改动

### SWA 输出与 WoA 输入融合

在 L0、128 槽位、已启用 Q 融合的 512 至 4096 行路径，独立 HIP 入口 cp8_flash_pack 保留最终归一化和 BF16 转换，再在寄存器中对每头末 64 维执行逆 RoPE、按 BF16 最近偶数舍入、求每 8 头的绝对值最大值。每个 wave 用 XOR 1、2、4、16、32 规约，跳过跨组的 8。对应的两个半维度通过 LDS 交换峰值。直接写 INT8 和 FP32 尺度。4096 行省去 BF16 张量一次写回和一次重读，逻辑流量为 2 × 4096 × 64 × 512 × 2 B = 512 MiB。缓存命中会改变实际 HBM 流量。

原始 4096 行单卡诊断中，快速除法版有 1297 个整数和 1287 个尺度差异。扩大精度后尺度通过，但编译器曾消去双精度倒数，保留倒数后仍有 993 个整数不同。ISA 显示 roundf 内部减截断值与前面的乘法发生了 FMA 收缩。最终通过寄存器约束保留双精度倒数乘积和 FP32 量化乘积，再执行 roundf。首轮以同一 Q、KV 和索引重放冻结库与 M77，比较整数、尺度、最大值、LSE 及 WoB 输入。正式计时只执行新核。回放使用 Q 作为仅传递视图的句柄，强制核对消费端指针与 RoPE 参数并检查每次已消费。该路径只适用于当前单线程回放的唯一 WoA 消费者，不能把返回句柄当作一般 BF16 注意力输出。640 槽位不启用该融合。

[独立测试](cp8-r4-pack.csv) 的第一例只预热 3 次，冷启动偏差大，不采用该批汇总加速率。计时以全量为准。

### 长序列索引选择

[分阶段测量](cp8-r4-stages.csv) 先在每卡每轮内将同名事件求和，再跨卡取最大并取轮次中位数。524288 L2 的 4 次 score 合计 33.47 ms，4 次 Top-K 合计 19.49 ms，整链 70.94 ms。分阶段各自取最大值，不能精确相加还原总时长。131072 首例有明显冷启动，本表用于识别热点。

[四种配置实测](cp8-r4-screen.csv) 使用数据包中 M13 和 M19 的原有库，仅测满足条件的真实分块。每卡预跑后取 13 次事件中位数，表中再取 8 卡中位数。128 个 rank 配置记录的排序后索引差异均为零。最终按形状启用 M19，保持每行 512 个索引，不降低选取数量。1024 × 262144 使用 1024 线程、8192 samples。2048 × 131072、1920 × 130000、1908 × 130000 使用 1024 线程、4096 samples。每个命中分块在首轮重放原 Top-K，对所有行的索引排序后逐项比较，保留重复次数。其他尺寸或带候选掩码的输入沿用原路径。没有改变跨卡载荷。

[独立八卡复测](cp8-r4-topk.csv) 中 260000、262144、524288 长度 L2 分别缩短 4.21%、6.03%、11.29%，三例合计缩短 8.13%。[双缓冲对照](cp8-r4-pipe.csv) 让主流生成下一块得分、副流并行执行上一块 Top-K 及后处理，交替使用两块 scratch。三例均变慢。额外缓冲与流间同步没有换来净收益，未直接测量资源争用比例。仅保留 r4pipe 诊断开关。

## 八行尾块与正确性边界

[逐行复核](cp8-r4-tails.csv) 只启用 r3final，每例 8 卡 × 6 次，与同卡首次调用比较。whole_call_repeat_mismatch 为相同输入连续两次 FlashMLA 的输出、max 或 LSE 任一不同的整次调用数，在各行重复显示。262147 L2 前 3 行始终有 640 个有效 KV，注意力输出最大变化 0.00390625。其余行的有效 KV 在 0 与 1 间变化，最大变化 0.376953125。65539 L2 和 32769 L3 的尾部行分别达到 1.1484375 和 1.1171875。32769 L0 的该批次同输入重放稳定，但其他批次的八行输出仍有变化。

640 槽位的同输入重放也可能不同，内核中桶内 atomicAdd 排序会影响归约顺序。以上结果无法证明所有差异都出自排序，也不能据此推断哪些行最终由上游裁掉。第四轮保留八行原路径，所有行仍纳入全链路误差统计。Top-K 集合相同不保证返回顺序相同，也不保证后续浮点输出逐位一致。

## 复现

在八卡源码根目录执行。原始作业目录在 ../replay-results/fusion-作业号，独立库 SHA256 为 96cb40383e8fb545544b7858025d0ffc3475f4a07dd55cfa977d20541b6d86cd。

```bash
env HIP_PATH=/public/software/compiler/dtk-26.04/hip ROCM_PATH=/public/software/compiler/dtk-26.04 HIPCC_COMPILE_FLAGS_APPEND=--gcc-toolchain=/public/software/compiler/gcc-11.4.0 AICC=/public/software/compiler/dtk-26.04/bin/aicc HYTLASS_ROOT=../../../third_party/hytlass CP8_PACK_OUT=1 bash build.sh
env CP8_PAIR=r3final,r4 CP8_SHARDS=8 CP8_FIRST_WARM=16 WARM=4 REPS=7 sbatch --array=0-7 experiments/cp8_fusion/run.sbatch
env CP8_PAIR=r3final,r4topk CP8_CASES=length-524288-v6/layer2,length-262144-v6/layer2,length-260000-v6/layer2 CP8_FIRST_WARM=10 WARM=3 REPS=7 sbatch experiments/cp8_fusion/run.sbatch
env CP8_PAIR=r3final,r4pack CP8_CASES=length-32768-v6/layer0,length-130000-v6/layer0,length-16385-v6/layer0,length-4099-v6/layer0,length-32769-v6/layer0 WARM=3 REPS=7 sbatch experiments/cp8_fusion/run.sbatch
env CP8_SCREEN_TOPK=1 CP8_VARIANT=r3final CP8_CASES=length-524288-v6/layer2,length-262144-v6/layer2,length-131072-v6/layer2,length-65536-v6/layer2,length-32768-v6/layer2,length-260000-v6/layer2 WARM=1 REPS=1 sbatch experiments/cp8_fusion/run.sbatch
env CP8_TAIL=1 CP8_VARIANT=r3final CP8_CASES=length-262147-v6/layer2,length-32769-v6/layer0,length-32769-v6/layer3,length-65539-v6/layer2 WARM=2 REPS=6 sbatch experiments/cp8_fusion/run.sbatch
python3 experiments/cp8_fusion/r4_diagnostics.py ../replay-results/fusion-1409702 ../replay-results/fusion-1409848
python3 experiments/cp8_fusion/compare.py ../replay-results/fusion-14099{72,73,74,75,76,77,78,58} --csv docs/results/cp8-r4-final.csv
python3 experiments/cp8_fusion/r4_summary.py build/cp8-1409884.log docs/results/cp8-r4-final.csv
```

重跑时替换作业号。CP8_PROFILE、CP8_SCREEN_TOPK、CP8_TAIL 和 CP8_PACK_CHECK 仅供诊断，不要与正式计时同时开启。
