# S4b Attention 八卡重放

重放从 `MQALayer.forward` 收到 attention 预处理后的 hidden states 开始，到 WoB 投影输出及 KV/Indexer 状态更新结束。入口是 [`src/attention_chain.py`](src/attention_chain.py)。它复用 S4b 的模型实现、生产覆盖层、量化和 FlashMLA 调度，包含 Q/KV 投影、缓存与索引准备、CP 通信、attention、inverse RoPE 及 WoA/WoB。

本分支基于 S4b 实际使用的 FlashMLA-HCU `e0f050e3e8777a5ebb9d6424484017133664e379`。重放代码加载 SCNet 交付包中已核验的 FlashMLA 二进制和原有 SGLang 运行时。[运行环境](environment.json)记录所需的镜像和包版本。

## 运行

在原 gfx936/DTK 运行镜像中使用八张空闲 DCU。将 `S4B_BUNDLE` 指向交付包的容器内路径，其中包含 `cases/`、`blobs/`、`runtime/` 和 `case-manifest.json`。真实输入、权重、KV/Indexer 状态、在线输出和冻结 SGLang 运行时由 SCNet 交付包提供。

```bash
cd s4b-attention-8rank
bash run_case.sh "$S4B_BUNDLE" --case length-4096-v6/layer2 --output full-4k-check
bash run_case.sh "$S4B_BUNDLE" --suite --warmup 8 --repeats 16 --output full-suite
```

结果保存在 `results/<output>/`。可通过 `RESULT_ROOT` 指定结果目录，通过 `MASTER_PORT` 指定通信端口。每次使用新的 `--output` 名称。使用交付包中的 `tools/verify_repository.py` 可检查源码和 case 文件。

## 覆盖和已知差异

[用例索引](case-index.json)包含 16 个输入长度、四种 attention 模式，共 64 个 case、512 个 rank 分片。每个 case 是单请求最后一个预填充块的代表层。完整链路采用 CP8 和 attention TP1，保留实际的 CP 通信。独立重放以准备就绪的输入开始，计时范围与服务端 TTFT 有差别。

64 个 case 已全部执行首轮重放。SWA 和 CSA Reindexer 的 WoB 输出逐字节一致。对 4k 的 CSA Full 和 Reuse，进入 FlashMLA 的 Q、KV、索引、长度和 sink 在八个 rank 上逐字节一致。同一 S4b FlashMLA 库在固定输入下重复运行可出现输出差异。另有三份 KV 状态差异留在原始记录中。首轮耗时包含初始化和 JIT，热态性能需使用上面的计时命令另测。[验证摘要](validation-summary.json) · [FlashMLA 重复调用对照](flashmla-repeatability.json)
