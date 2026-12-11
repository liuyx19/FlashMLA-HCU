# FlashMLA-HCU · 八卡 Attention 独立重放

`dev/flashmla-8rank` 以 S4b 使用的 FlashMLA-HCU `e0f050e3` 为基底，提供 gfx936 稀疏预填充源码和 CP8 模型链路重放。八卡链路使用真实快照，从进入 `MQALayer.forward` 的 BF16 hidden states 开始，执行 Q/KV 投影、KV/Indexer 准备、CP 取页和通信、attention、inverse RoPE 与 WoA，最后产出 WoB 输出并更新持久状态。

| 入口 | 输入与范围 |
| --- | --- |
| [s4b-attention-8rank/run_case.sh](s4b-attention-8rank/run_case.sh) | 真实快照。单个预填充块、单层的完整 Attention → WoB，八卡 CP8，attention TP1。 |
| [tests/run_production_suite.py](tests/run_production_suite.py) | 已准备好的 Q、KV 和索引。单卡 FlashMLA，默认生成 17 个合成场景。 |

## 目录

| 路径 | 用途 |
| --- | --- |
| [s4b-attention-8rank/](s4b-attention-8rank/README.md) | 八卡启动脚本、快照重放、用例索引和验证记录 |
| [kernels/gfx93/prefill/sparse/phase1.cuh](kernels/gfx93/prefill/sparse/phase1.cuh) | gfx936 稀疏预填充主内核 |
| [api/](api/) | HIP 启动入口、C ABI 和 PyTorch `SparsePrefill` 接口 |
| [build.sh](build.sh) | 用 Hygon DTK 和 HYTLASS 构建共享库 |
| [tests/](tests/) | 单卡正确性、合成场景和算子快照重放 |
| [third_party/kerutils/](third_party/kerutils/) | 构建依赖的辅助头文件 |

## 修改 Attention 链路

完整链路的可编辑源码位于 `s4b-attention-8rank/chain_source/`。从 `sglang/srt/models/deepseek_v4.py` 中的 `MQALayer` 开始，沿 attention backend、压缩与 Indexer、CP/KV 以及 WoA/WoB 投影定位。生产导入变换位于 `overlay/`，FlashMLA 和 DG-THREE 的调度封装位于 `plugins/`。八卡启动时会将这些源码放入临时运行目录。可以直接修改 Git checkout，再用同一批真实 case 验证。 [各阶段源码索引](s4b-attention-8rank/chain_source/README.md)

## 构建候选库

在有 `aicc` 和 `nm` 的 Hygon DTK 环境中执行：

```bash
git clone --branch dev/flashmla-8rank --single-branch https://github.com/liuyx19/FlashMLA-HCU.git
cd FlashMLA-HCU
git clone https://github.com/HYGON-AI/hytlass.git third_party/hytlass
git -C third_party/hytlass checkout --detach 4fad709bb75d1854daca5c3343886b4e2cc2da74
bash build.sh
```

`build/libflashmla_hcu.so` 同时导出单卡 API 和八卡重放使用的兼容入口。同一个构建产物可传给以下两套测试。单卡 API 接受 BF16 `q[Q,64,512]`、BF16 `kv[K,1,512]`、INT32 `indices[Q,1,128或640]`，以及可选的 `sink`、`lengths` 和缩放系数，返回 attention 输出、最大分数和 LSE。 [C ABI](api/include/flashmla_hcu.h)

## 独立八卡重放

准备一套兼容的 gfx936/DTK 运行镜像、单节点八张空闲 DCU，以及包含 `runtime/standalone/manifest.json` 的独立数据包。包内提供真实张量、通用 SGLang 运行依赖、原生算子和重放配置。可编辑链路源码由本 checkout 提供。可将整个数据包放在任意可读目录，模型服务无需启动。环境版本和容器挂载方式见 [八卡重放说明](s4b-attention-8rank/README.md) 与 [运行环境](s4b-attention-8rank/environment.json)。

```bash
export REPLAY_BUNDLE=/path/to/attention-bundle

# 检查数据包和默认 FlashMLA 库，无需 GPU
bash s4b-attention-8rank/run_case.sh "$REPLAY_BUNDLE" --suite --check-only

# 用包内的 FlashMLA 库重放一个 CSA Full case
bash s4b-attention-8rank/run_case.sh "$REPLAY_BUNDLE" \
  --case length-4096-v6/layer2 --output baseline-4k-full

# 用本分支编译的候选库，跑完整集合，每个 case 8 次预热和 16 次正式执行
bash s4b-attention-8rank/run_case.sh "$REPLAY_BUNDLE" \
  --flashmla-library build/libflashmla_hcu.so \
  --suite --warmup 8 --repeats 16 --output candidate-8p16
```

结果默认在 `s4b-attention-8rank/results/<output>/`，每个 case、每个 rank 一份 JSON。每次使用新的 `--output`。`RESULT_ROOT` 指定可写输出目录，`MASTER_PORT` 指定本机通信端口。选用候选库只替换命中 BF16 稀疏 prefill 入口的调用，其余路径沿用模型分派。

## 真实用例矩阵

**16 个固定 token ID 的单请求长度 × 4 种模式，共 64 个 case、512 个 rank 分片。** 每个 case 保留最后一个预填充块的一个代表层。每 rank 实际行数见 [用例索引](s4b-attention-8rank/case-index.json)。

```text
4096    4099    8192     8193
16384   16385   32768    32769
65536   65539   130000   131072
260000  262144  262147   524288
```

| 模式 | `layer_id` | 本层行为 |
| --- | ---: | --- |
| SWA | 0 | 滑动窗口注意力 |
| CSA Full | 2 | 生成压缩 KV，运行 Indexer，再做稀疏注意力 |
| CSA Reuse | 3 | 复用压缩 KV 和已选索引 |
| CSA Reindexer | 24 | 复用 layer20 的 KV，重新运行 Indexer，保留尾部调度 |

64 个 case 的历史首轮执行和 4k 的 FlashMLA 同输入重复调用结果见 [验证摘要](s4b-attention-8rank/validation-summary.json) 与 [重复调用记录](s4b-attention-8rank/flashmla-repeatability.json)。迁移后的热态计时需用本页命令采集。

## 单卡算子测试

```bash
PYTHONPATH=api/python python3 -m unittest discover -s tests -v
PYTHONPATH=api/python python3 tests/run_production_suite.py --list
PYTHONPATH=api/python python3 tests/run_production_suite.py \
  --library build/libflashmla_hcu.so --json build/production-suite.json
```

单卡基准用 `--baseline-library` 加入同输入对照。`--manifest` 读取单算子 Q/KV 快照清单。八卡 `case-index.json` 属于模型链路重放格式。 [单卡基准实现](tests/run_production_suite.py)
