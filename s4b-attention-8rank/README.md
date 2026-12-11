# S4b 八卡 Attention 重放说明

重放入口是 `src/attention_chain.py` 的 `run(state)`。它调用采集到的 `MQALayer`，从进入 attention 层的 hidden states `x` 执行到 WoB 投影输出。每个 rank 还会读取或更新该层需要的 KV、压缩状态和 Indexer 元数据。仓库首页列出了全部 16 个长度和四种模式。[分支首页](../README.md#八卡真实-case)

## 代码与数据的位置

| GitHub 文件 | 内容 |
| --- | --- |
| [run_case.sh](run_case.sh) | 用 `torch.distributed.run` 启动本机八个 rank |
| [src/attention_chain.py](src/attention_chain.py) | 模型链路入口，接收采集并恢复的层状态 |
| [python/replay_suite_v7.py](python/replay_suite_v7.py) | 恢复并行环境和每个 case 的运行状态，执行预热、计时与校验 |
| [python/chain_codec_v8.py](python/chain_codec_v8.py) | 从内容寻址的 blob 恢复张量和对象状态 |
| [python/compare_state.py](python/compare_state.py) | 比较 KV、Indexer 等持久张量 |
| [case-index.json](case-index.json) | 64 个 case 的路径、模式、层号和逐 rank 输入行数 |
| [environment.json](environment.json) | S4b 运行镜像中的依赖版本 |
| [validation-summary.json](validation-summary.json) · [flashmla-repeatability.json](flashmla-repeatability.json) | 首轮重放汇总和 4k FlashMLA 固定输入重复调用证据 |

`S4B_BUNDLE` 指向 SCNet 交付包的容器内路径。交付包结构如下。

```text
$S4B_BUNDLE/
├── case-manifest.json               完整快照索引和校验值
├── cases/length-<N>-v6/layer<L>/rank<R>/
│   ├── input.pkl                    实采 x、positions、ForwardBatch、层权重和 KV/Indexer 状态
│   ├── runtime.pkl                  ServerArgs 与当时的并行配置
│   ├── metadata.json                请求长度、前缀/增量长度、局部形状和运行选项
│   ├── expected.pt                  在线 WoB 输出
│   └── expected_state.pkl           在线层执行后的持久状态
├── blobs/                           快照引用的张量数据
├── runtime/                         冻结的 SGLang、覆盖层、控制文件和算子库
└── tools/verify_repository.py       文件完整性校验
```

重放在 `MQALayer.forward` 边界恢复单层真实参数和输入，复用该层原有量化和算子选择。它从已就绪的 `x` 开始，运行本层需要的 CP 取页、通信和等待，以 WoB 输出为终点。`expected.pt` 用于比较输出，`expected_state.pkl` 用于比较后续层或预填充块会读取的状态。采集时的上游等待和服务调度重叠属于线上时间线。原 SCNet 容器还提供 DTK、Torch、LightOp 等依赖；迁移时按交付包的 `delivery/external-controls.json` 保持共享控制文件可访问。仅加载来自可信交付包的 pickle。

## 选用和运行 case

每个长度包含 SWA（layer0）、CSA Full（layer2）、CSA Reuse（layer3）、CSA Reindexer（layer24）各一个最后块样本。单个 case 总是一起运行八个配对 rank，保留 CP 通信与 KV 所有权。例如 130000 token 的 CSA Full 为 `length-130000-v6/layer2`，每个 rank 有 3962 行。CSA Reindexer 在当前的样本中每 rank 有 16 行。[用例索引](case-index.json)

从 GitHub 仓库根目录运行以下命令。完整模型服务和模型权重目录可由交付包中的单层快照替代。

```bash
export S4B_BUNDLE=/experiment/s4b-attention-chain-20261211/repo

# 一次功能重放
bash s4b-attention-8rank/run_case.sh "$S4B_BUNDLE" \
  --case length-4096-v6/layer2 --output check-4k-full

# 单个 case 的热态计时
bash s4b-attention-8rank/run_case.sh "$S4B_BUNDLE" \
  --case length-130000-v6/layer2 --warmup 8 --repeats 16 --output perf-130k-full

# 完整 64 个 case
bash s4b-attention-8rank/run_case.sh "$S4B_BUNDLE" \
  --suite --warmup 8 --repeats 16 --output full-suite-8p16
```

`--case` 取索引中的 `case` 字段，`--suite` 跑完整集合。`--warmup` 默认 0，`--repeats` 默认 1。默认输出目录 `s4b-attention-8rank/results/<output>/` 可用 `RESULT_ROOT` 改写。每次运行使用新的 `--output`，同时运行时需各自指定不同的 `MASTER_PORT` 并独占各自八张卡。

## 读取结果

每份 JSON 对应一个 case 和一个 rank。每次执行记录 `warm`、`gpu_event_ms`、`wall_ms`、`finite`、`bitwise_equal` 及 `max_abs`。首次和末次执行另外记录 `persistent_state`。分析热态耗时时使用 `warm: false` 的样本。看八卡整体进度时对照同轮最慢 rank 的耗时，结合端到端 trace 判断是否缩短了 TTFT。

| 模式 | WoB 逐字节一致 | 持久状态逐字节一致 |
| --- | ---: | ---: |
| SWA | 128/128 | 128/128 |
| CSA Full | 6/128 | 125/128 |
| CSA Reuse | 2/128 | 128/128 |
| CSA Reindexer | 128/128 | 128/128 |

这些计数来自首轮八卡执行。4k CSA Full 和 Reuse 的 Q、KV、索引、有效长度和 sink 在在线与重放侧逐字节一致。同一 S4b FlashMLA 库接受相同输入时，已复现输出非确定性。三份 CSA Full 的持久状态差异在摘要中有独立记录。验收口径是源码链路和真实输入一致，重放程序如实报告输出与状态的差异。[验证摘要](validation-summary.json) · [重复调用对照](flashmla-repeatability.json)
