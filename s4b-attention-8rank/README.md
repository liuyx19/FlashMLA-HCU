# 八卡 Attention 独立重放

每次重放从准备就绪的 `MQALayer.forward` 输入开始，执行当前层的 Q/KV、Indexer、CP 取数和等待、FlashMLA、WoA/WoB。单节点八张 DCU 保留真实 CP8 数据分片、通信与 KV 所有权。输出计时对应这条局部链路，服务端 TTFT 还需在部署中测量。

## 代码和数据

| GitHub 文件 | 内容 |
| --- | --- |
| [run_case.sh](run_case.sh) · [python/launch_replay.py](python/launch_replay.py) | 加载包清单，生成本次运行的私有控制文件，启动八个 rank |
| [chain_source/](chain_source/README.md) | 可编辑的 Attention → WoB 实现及保留的生产变换 |
| [src/attention_chain.py](src/attention_chain.py) · [python/replay_suite_v7.py](python/replay_suite_v7.py) | 模型链路入口、状态复原、计时及输出比较 |
| [python/chain_codec_v8.py](python/chain_codec_v8.py) · [python/compare_state.py](python/compare_state.py) | 快照重建和持久张量校验 |
| [case-index.json](case-index.json) | 64 个 case 的路径和实际逐 rank 行数 |
| [environment.json](environment.json) | DTK 运行镜像中的依赖版本 |
| [tools/prepare_bundle.py](tools/prepare_bundle.py) | 在原始采集环境中封装现有快照所需的便携依赖。已有独立包可直接使用。 |

**SCNet 数据包目录**

```text
/public/home/liuyx19/scnet-ds41-oneevolve3-redeploy-20261125/s4b-attention-chain-20261211/repo
```

如果现有 SCNet 容器已将实验根目录挂到 `/experiment`，包内路径为 `/experiment/s4b-attention-chain-20261211/repo`。下方独立 Apptainer 示例将同一个共享盘目录只读挂到 `/replay-data`。数据包包含真实张量和匹配的模型实现，也可以复制整个目录后替换 `DATASET`。

```text
attention-bundle/
├── case-manifest.json                64 个 case、512 个 rank 分片及校验值
├── cases/length-<N>-v6/layer<L>/rank<R>/
│   ├── input.pkl                     x、positions、ForwardBatch、层权重和 KV/Indexer 状态
│   ├── runtime.pkl                   ServerArgs 和并行配置
│   ├── metadata.json                 请求长度、前缀/增量长度、局部形状和运行选项
│   ├── expected.pt                   在线 WoB 输出
│   └── expected_state.pkl            在线层执行后的持久状态
├── blobs/                            快照引用的张量数据
├── fixtures/                         固定 token ID 的输入定义
└── runtime/
    ├── standalone/                   便携清单、控制文件、插件、WoA 配置、DG-THREE 原生库
    ├── vendor/sglang/                 兼容快照的通用 SGLang 运行依赖
    └── overlay-p/                     原生算子和兼容资产的底座
```

使用匹配的 DTK/HIP 用户态运行环境。启动器先复制包内公共运行文件，再用 checkout 中的 `chain_source/` 覆盖模型、attention、KV/CP、投影与生产变换。模型类和 backend 会检查其加载位置。Torch、LightOp 等基础二进制依赖由运行镜像提供。仅加载可信的快照包。

## 启动方法

先在可写的 gfx936/DTK 环境中按[首页](../README.md#拉取与编译)运行 `bash build.sh`。八卡启动器从 checkout 的 `build/libflashmla_hcu.so` 取库。进入提供运行依赖的容器后，从代码仓库根目录运行。若通过 Apptainer 创建独立进程，挂载已编译的代码目录、数据包和自己的结果目录即可。`HYHAL_ROOT` 指向所在节点的 HYHAL 驱动目录。

```bash
export IMAGE=/path/to/compatible-dtk.sif
export DATASET="/public/home/liuyx19/scnet-ds41-oneevolve3-redeploy-20261125/s4b-attention-chain-20261211/repo"
export HYHAL_ROOT=/usr/local/hyhal
mkdir -p "$PWD/replay-results"

apptainer exec --rocm \
  --bind "$DATASET:/replay-data:ro" \
  --bind "$PWD:/flashmla:ro" \
  --bind "$PWD/replay-results:/replay-results" \
  --bind "$HYHAL_ROOT:/opt/hyhal:ro" \
  "$IMAGE" bash -c '
    export LD_LIBRARY_PATH="/opt/hyhal/lib:/opt/hyhal/hsa/lib:/opt/dtk/rccl/lib:/opt/dtk/hip/lib:/opt/dtk/lib:/opt/dtk/lib64:${LD_LIBRARY_PATH:-}"
    export RESULT_ROOT=/replay-results
    exec bash /flashmla/s4b-attention-8rank/run_case.sh /replay-data \
      --case length-4096-v6/layer0 --output check-4k-swa
  '
```

`--case` 取 [用例索引](case-index.json) 的 `case` 字段。`--suite` 跑完整矩阵。`--warmup` 默认 0，`--repeats` 默认 1。若用 `--flashmla-library` 指定另一个本地构建，使用容器内路径并放在数据包之外。`--check-only` 核对快照布局、源码准备和构建产物哈希。现场单节点 RCCL 自动发现 GPU 拓扑，可通过 `--capture-topology` 复用包内拓扑 XML。每次运行的控制文件放在独立的临时目录，结果目录可用 `RESULT_ROOT` 指定。

## 已有证据

历史首轮的 512 份 rank 输出均为有限数。SWA 和 CSA Reindexer 的 WoB 位级一致率为 128/128、128/128，Full 和 Reuse 分别为 6/128、2/128。持久状态共有 509/512 份位级一致。4k Full/Reuse 经分段核对，Q、KV、索引、长度及 sink 一致，同一 FlashMLA 二进制固定输入重复运行仍可产生输出差异。 [验证摘要](validation-summary.json) · [重复调用证据](flashmla-repeatability.json)

计时和验证字段保存在 `results/<output>/` 的逐 rank JSON 中。使用 `warm: false` 样本分析耗时，跨 rank 整体耗时看同轮最慢 rank。`flashmla_library_sha256` 是构建库的身份，`source_flashmla_calls` 是该次执行命中构建库入口的次数。为 0 时，这次调用走了其他 attention 路径，不能用来判断源码 kernel 的收益。

`chain_source.sha256` 和 `chain_source.edited` 记录实际加载的链路源码身份和改动列表。源码改动在下一次重放时生效。独立编译的 DG-THREE `score.so` 可用 `--indexer-score-library` 传入。 [编辑入口和构建参数](chain_source/README.md)
