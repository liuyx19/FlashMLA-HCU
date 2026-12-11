# FlashMLA-HCU · 八卡 Attention 独立重放

`dev/flashmla-8rank` 包含 gfx936 稀疏预填充源码和 S4b Attention 链路。**八卡重放默认加载当前 checkout 的 `build/libflashmla_hcu.so`**。修改 kernel 后重新执行 `bash build.sh`，再运行相同 case 即可验证改动。

## 链路边界

输入是已经完成上游 mHC 和输入归一化、进入 `MQALayer.forward` 的 BF16 hidden states `x`，以及位置、批次信息、单层权重和调用前的 KV/Indexer/CP 状态。输出是 **WoB 投影结果**，同时比较本层留下的 KV 和 Indexer 状态。

```text
BF16 hidden states + 位置、批次与缓存状态
  → Q/KV 投影、归一化与 RoPE
  → KV 写入、压缩器与 Indexer（按层模式执行）
  → CP 取页、广播/gather、等待与 KV 工作区准备
  → SWA/CSA attention
  → inverse RoPE → WoA → WoB
  → WoB 输出 + 下游使用的 KV/Indexer 状态
```

执行单位是单个预填充块中的一个代表层。拓扑为 CP8、attention TP1。测量从输入就绪开始，完整请求 TTFT 另在服务中测量。

| 入口 | 输入与范围 |
| --- | --- |
| [s4b-attention-8rank/run_case.sh](s4b-attention-8rank/run_case.sh) | 真实快照。单个预填充块、单层的完整 Attention → WoB，八卡 CP8，attention TP1。 |
| [tests/run_production_suite.py](tests/run_production_suite.py) | 已准备好的 Q、KV 和索引。单卡 FlashMLA，默认生成 17 个合成场景。 |

## 目录

| 路径 | 用途 |
| --- | --- |
| [s4b-attention-8rank/](s4b-attention-8rank/README.md) | 八卡启动方法、快照格式、用例索引和验证记录 |
| [s4b-attention-8rank/chain_source/](s4b-attention-8rank/chain_source/README.md) | hidden states 到 WoB 的可编辑源码、生产变换和分阶段索引 |
| [s4b-attention-8rank/python/](s4b-attention-8rank/python/) | 运行环境准备、八卡重放、状态恢复和输出校验 |
| [kernels/gfx93/prefill/sparse/phase1.cuh](kernels/gfx93/prefill/sparse/phase1.cuh) | gfx936 稀疏预填充主内核 |
| [api/](api/) | HIP 启动入口、C ABI 和 PyTorch `SparsePrefill` 接口 |
| [build.sh](build.sh) | 用 Hygon DTK 和 HYTLASS 构建共享库 |
| [tests/](tests/) | 单卡正确性、合成场景和算子快照重放 |
| [third_party/kerutils/](third_party/kerutils/) | 构建依赖的辅助头文件 |

## 修改 Attention 链路

完整链路的可编辑源码位于 `s4b-attention-8rank/chain_source/`。从 `sglang/srt/models/deepseek_v4.py` 中的 `MQALayer` 开始，沿 attention backend、压缩与 Indexer、CP/KV 以及 WoA/WoB 投影定位。生产导入变换位于 `overlay/`，FlashMLA 和 DG-THREE 的调度封装位于 `plugins/`。八卡启动时会将这些源码放入临时运行目录。可以直接修改 Git checkout，再用同一批真实 case 验证。 [各阶段源码索引](s4b-attention-8rank/chain_source/README.md)

## 拉取与编译

在有 `aicc` 和 `nm` 的 Hygon DTK 环境中执行：

```bash
git clone --branch dev/flashmla-8rank --single-branch https://github.com/liuyx19/FlashMLA-HCU.git
cd FlashMLA-HCU
git clone https://github.com/HYGON-AI/hytlass.git third_party/hytlass
git -C third_party/hytlass checkout --detach 4fad709bb75d1854daca5c3343886b4e2cc2da74
bash build.sh
```

`build/libflashmla_hcu.so` 同时导出单卡 API `flashmla_hcu_sparse_prefill` 和八卡重放兼容入口 `scnet_sparse_prefill`。可以通过 `HYTLASS_ROOT` 指定已准备好的相同版本头文件。 [C ABI](api/include/flashmla_hcu.h)

## 独立八卡重放

准备兼容的 gfx936/DTK 环境、单节点八张空闲 DCU，以及包含 `runtime/standalone/manifest.json` 的独立数据包。包内提供真实张量、通用 SGLang 运行组件、WoA/WoB 等原生算子依赖和控制配置。FlashMLA 由上一步的源码构建提供，模型服务无需启动。 [容器挂载与快照格式](s4b-attention-8rank/README.md) · [运行环境](s4b-attention-8rank/environment.json)

**SCNet 数据包目录**是 `/public/home/liuyx19/scnet-ds41-oneevolve3-redeploy-20261125/s4b-attention-chain-20261211/repo`。目录内应有 `case-manifest.json`、`cases/` 和 `runtime/standalone/manifest.json`。

数据包下载：
```
rayfile-c -a zzefile.scnet.cn -P 65012 -u liuyx19 -w 5306a83256bGl1eXgxOQ==_c4b22a08713c1a78 -no-meta -symbolic-links follow -retry 10 -retrytimeout 30 -o download -s '/scnet-ds41-oneevolve3-redeploy-20261125/s4b-attention-chain-20261211/repo' -d <请输入下载目标全路径并替换尖括号及本内容> 
```

```bash
export REPLAY_BUNDLE="/public/home/liuyx19/scnet-ds41-oneevolve3-redeploy-20261125/s4b-attention-chain-20261211/repo"

# 检查全套 case、仓库源码和已编译产物，无需 GPU
bash s4b-attention-8rank/run_case.sh "$REPLAY_BUNDLE" --suite --check-only

# 用当前 checkout 的构建产物做一次八卡 SWA 功能检查
bash s4b-attention-8rank/run_case.sh "$REPLAY_BUNDLE" \
  --case length-4096-v6/layer0 --output check-4k-swa

# 跑完整矩阵，每个 case 8 次预热、16 次正式执行
bash s4b-attention-8rank/run_case.sh "$REPLAY_BUNDLE" \
  --suite --warmup 8 --repeats 16 --output suite-8p16
```

默认库固定取自当前 checkout。`--flashmla-library` 可指定在数据包之外另外编译的同 ABI 库。缺少构建产物时，启动器会提示先编译。每次使用新的 `--output`，结果默认写到 `s4b-attention-8rank/results/<output>/`。`RESULT_ROOT` 可以指定可写目录。逐 rank 结果记录库的 SHA-256 和 `source_flashmla_calls`，通过调用次数确认是否命中仓库编译的 BF16 稀疏 prefill kernel。其他 attention 形状由模型原有路径处理。

## 测试矩阵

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

`--case` 使用索引中的 `case` 字段，例如 130000 token 的 CSA Full 是 `length-130000-v6/layer2`。采集范围是固定 ID 的单请求最后块，行数随块和层而变。64 个 case 的历史首轮执行与 4k 固定输入重复调用记录用于解释正确性口径。 [历史验证摘要](s4b-attention-8rank/validation-summary.json) · [重复调用记录](s4b-attention-8rank/flashmla-repeatability.json)

## 单卡算子测试

单卡测试只需要 gfx936、编译产物和 HIP 版 PyTorch。单元测试包含 7 项，性能套件默认生成 17 个合成场景。

```bash
PYTHONPATH=api/python python3 -m unittest discover -s tests -v
PYTHONPATH=api/python python3 tests/run_production_suite.py --list
PYTHONPATH=api/python python3 tests/run_production_suite.py \
  --library build/libflashmla_hcu.so --json build/production-suite.json
```

单卡基准用 `--baseline-library` 加入同输入对照。`--manifest` 读取单算子 Q/KV 快照清单。八卡 `case-index.json` 属于模型链路重放格式。 [单卡基准实现](tests/run_production_suite.py)
