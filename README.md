# FlashMLA-HCU · S4b 八卡 Attention 重放

`dev/flashmla-8rank` 以 S4b 使用的 FlashMLA-HCU 提交 `e0f050e3` 为基底，提供 gfx936 稀疏预填充内核和 S4b 八卡模型链路重放。八卡链路从 `MQALayer.forward` 收到的 BF16 hidden states 开始，经过 Q/KV 投影、KV 缓存和 Indexer、CP 取页和通信、attention、inverse RoPE 与 WoA，到 WoB 输出和持久状态更新为止。

| 入口 | 输入 | 测量范围 |
| --- | --- | --- |
| `s4b-attention-8rank/run_case.sh` | SCNet 实采的 hidden states、单层权重、KV/Indexer 状态和八卡运行配置 | 单个预填充块、单层的 attention → WoB 完整链路，CP8、attention TP1 |
| `tests/run_production_suite.py` | 17 个按生产张量形状生成的合成场景，或独立采集的 FlashMLA 张量 | 单卡 FlashMLA 内核，输入是已准备好的 Q、KV 和索引 |

## 目录结构

| 路径 | 用途 |
| --- | --- |
| [s4b-attention-8rank/](s4b-attention-8rank/README.md) | 八卡启动脚本、重放入口、快照解码、用例索引和验证记录 |
| [kernels/gfx93/prefill/sparse/phase1.cuh](kernels/gfx93/prefill/sparse/phase1.cuh) | gfx936 稀疏预填充主内核 |
| [api/](api/) | HIP 启动入口、C ABI 和 PyTorch `SparsePrefill` 接口 |
| [build.sh](build.sh) | 用 Hygon DTK 和 HYTLASS 构建单卡算子库 |
| [tests/](tests/) | 单卡正确性回归、合成场景基准和算子抓取回放 |
| [third_party/kerutils/](third_party/kerutils/) | 构建依赖的辅助头文件 |

## 八卡真实 case

**16 个固定 token ID 的单请求长度 × 4 种模式 = 64 个 case。** 每个 case 取最后一个预填充块中的一个代表层，包含 rank0–rank7 共八份快照，全套 512 份。长度单位为 token。

```text
4096    4099    8192     8193
16384   16385   32768    32769
65536   65539   130000   131072
260000  262144  262147   524288
```

| 模式 | `layer_id`（从 0 开始） | 本层行为 |
| --- | ---: | --- |
| SWA | 0 | 滑动窗口注意力 |
| CSA Full | 2 | 生成压缩 KV，运行 Indexer，再做稀疏注意力 |
| CSA Reuse | 3 | 复用压缩 KV 和已选索引，再做稀疏注意力 |
| CSA Reindexer | 24 | 复用 layer20 的 KV，重新运行 Indexer，保留尾部调度 |

`tokens` 表示完整请求长度。每个 rank 实际送入该层的行数随预填充块和层调度而变，见 [case-index.json](s4b-attention-8rank/case-index.json)。

## 运行八卡重放

在原 S4b 的 gfx936/DTK 容器环境内使用单节点的八张空闲 DCU，并挂载原 SCNet 交付包。GitHub 分支提供代码与索引。交付包提供真实张量、在线参考输出、冻结的 SGLang 源码及覆盖层、控制文件和已验证的 FlashMLA 库。[运行环境](s4b-attention-8rank/environment.json)

```bash
git clone --branch dev/flashmla-8rank --single-branch https://github.com/liuyx19/FlashMLA-HCU.git
cd FlashMLA-HCU
export S4B_BUNDLE=/experiment/s4b-attention-chain-20261211/repo

python3 "$S4B_BUNDLE/tools/verify_repository.py"
bash s4b-attention-8rank/run_case.sh "$S4B_BUNDLE" \
  --case length-4096-v6/layer2 --output check-4k-full
bash s4b-attention-8rank/run_case.sh "$S4B_BUNDLE" \
  --suite --warmup 8 --repeats 16 --output suite-8p16
```

单 case 命令用默认的 0 次预热和 1 次执行。全套命令对每个 case 预热 8 次、正式执行 16 次。每个 case、每个 rank 写一份 JSON，默认目录为 `s4b-attention-8rank/results/<output>/`。`RESULT_ROOT` 可改输出目录，`MASTER_PORT` 可改通信端口。每次运行使用新的 `--output`。快照文件、输出字段和验收口径见 [八卡重放说明](s4b-attention-8rank/README.md)。

## 单卡编译与测试

在仓库根目录执行，环境需要 Hygon DTK 的 `aicc`、`nm` 和 HIP 版 PyTorch。

```bash
git clone https://github.com/HYGON-AI/hytlass.git third_party/hytlass
git -C third_party/hytlass checkout --detach 4fad709bb75d1854daca5c3343886b4e2cc2da74
bash build.sh
PYTHONPATH=api/python python3 -m unittest discover -s tests -v
PYTHONPATH=api/python python3 tests/run_production_suite.py --list
PYTHONPATH=api/python python3 tests/run_production_suite.py --json build/production-suite.json
```

`bash build.sh` 默认输出 `build/libflashmla_hcu.so`。单卡基准用 `--library` 指定候选库，用 `--baseline-library` 做同输入对照。八卡 `run_case.sh` 的库由交付包内的 `runtime/controls/suite-plan.json` 指定，会校验二进制 SHA-256。

单卡 `SparsePrefill` 接受连续 BF16 `q[Q,64,512]`、BF16 `kv[K,1,512]` 和 INT32 `indices[Q,1,128或640]`，以及可选的 `sink`、`lengths` 与缩放系数，返回 attention 输出、每头最大分数和 LSE。独立算子抓取的 `--manifest` 与八卡 `case-index.json` 使用不同格式。[C ABI](api/include/flashmla_hcu.h) · [单卡基准实现](tests/run_production_suite.py)

## 已有验证

64 个真实 case 均完成首轮八卡重放。SWA、CSA Reindexer 的 WoB 输出逐字节一致。4k 的 CSA Full 和 Reuse 在八卡上的 FlashMLA 输入逐字节一致，同一 FlashMLA 二进制固定输入重复运行可出现输出差异。首轮耗时含初始化与 JIT，热态计时以独立复测结果为准。这里测量的是已准备好输入后的局部链路，端到端 TTFT 仍需在服务上测量。[验证摘要](s4b-attention-8rank/validation-summary.json) · [FlashMLA 重复调用对照](s4b-attention-8rank/flashmla-repeatability.json)
