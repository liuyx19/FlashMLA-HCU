# FlashMLA-HCU

FlashMLA-HCU 是面向 Hygon DCU `gfx936` 的 BF16 稀疏预填充注意力实现。当前版本支持 64 个 query head、1 个 KV head、512 维 QK 和 V，以及 SWA 的 128 个索引槽和 CSA 的 640 个索引槽。调用方提供准备好的 Q、KV 和索引。本库完成稀疏 QK、softmax、PV 及输出写回。模型的索引生成、KV 缓存管理和 decode 使用各自的组件。

## 文件结构

| 路径 | 内容 |
| --- | --- |
| [kernels/gfx93/prefill/sparse/](kernels/gfx93/prefill/sparse/) | gfx936 稀疏 prefill kernel 和编译期布局，主实现是 `phase1.cuh` |
| [kernels/](kernels/) | softmax、参数定义、类型和编译期辅助工具 |
| [api/include/](api/include/) 与 [api/launch.cu](api/launch.cu) | C 头文件与 HIP stream 调度入口 |
| [api/python/flashmla_hcu/](api/python/flashmla_hcu/) | 通过 C ABI 调用的 PyTorch HIP 封装 |
| [tests/](tests/) | 使用合成输入与稠密参考结果比对，覆盖 SWA、长短历史 CSA、sink、长度限制与无有效索引行 |
| [third_party/kerutils/](third_party/kerutils/) | 构建所需的上游辅助头文件 |
| [build.sh](build.sh) | 使用 Hygon DTK 编译共享库 |
| [LICENSE](LICENSE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) | 上游来源、版权和许可 |

## 构建与测试

使用具备 gfx936 支持的 Linux、Hygon DTK 的 `aicc` 和 `nm`。Python 接口及测试需要 Python 3.10+ 与 HIP 版 PyTorch。

```sh
git clone https://github.com/HYGON-AI/hytlass.git third_party/hytlass
git -C third_party/hytlass checkout --detach 4fad709bb75d1854daca5c3343886b4e2cc2da74
bash build.sh
PYTHONPATH=api/python python -m unittest discover -s tests -v
```

默认生成 `build/libflashmla_hcu.so`。可设置 `AICC`、`HYTLASS_ROOT` 指向已有工具链和依赖。Python 封装接受显式库路径，也可从 `FLASHMLA_HCU_LIBRARY` 读取。

## 调用

```python
import torch
from flashmla_hcu import SparsePrefill

prefill = SparsePrefill()
q = torch.randn(16, 64, 512, device="cuda", dtype=torch.bfloat16)
kv = torch.randn(512, 1, 512, device="cuda", dtype=torch.bfloat16)
indices = torch.randint(512, (16, 1, 128), device="cuda", dtype=torch.int32)
output, maximum, lse = prefill(q, kv, indices, scale=512**-0.5)
```

传入的张量需连续且位于同一设备。无效索引用负数或超出 KV 行数的值表示。可选的 `lengths` 为每个 query 的有效索引槽数，范围为 0 到 top-k。可选的 `sink` 参与输出归一化。返回的 `maximum` 和 `lse` 是加入 sink 前的统计量。Python 入口跟随 PyTorch 当前 HIP stream。C 调用方可参考 [flashmla_hcu.h](api/include/flashmla_hcu.h)。

## 保留的优化

该版本以公开上游源码为开发起点，保留 R20 的 kernel 及后续验证的成对 LDS 读取、连续向量写回和长历史 CSA 分片缩放。
