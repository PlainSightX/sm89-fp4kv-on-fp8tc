# sm89-fp4kv-on-fp8tc：在 Ada SM89 FP8 Tensor Core 上运行 4-bit 分页 KV 缓存

[English README](README.md)

L20、L40S、RTX 4090/4080（`Ada SM89`）以及 H20/H100（`Hopper SM90`）提供原生 FP8 Tensor Core，但没有 Blackwell 架构的硬件 FP4 Tensor Core。本仓库在这些显卡上实现了一套 4-bit（`E2M1`）分页 KV 缓存与 PD 分离传输编解码器：利用单周期寄存器置换指令把 4-bit KV 直接解包进 `SM89` FP8 Tensor Core 计算，使 KV 显存占用与跨节点传输体积比 BF16 缩小 `3.54` 倍（比 FP8 缩小 `1.83` 倍）。

实现思路参考了 2026 年 12 月的两篇推理系统论文：[Dovetail (`arXiv:2612.04377`)](https://arxiv.org/abs/2612.04377)（离群通道平滑与 `FP4 -> FP8` 融合核设计）与 [Allotrope (`arXiv:2612.14202`)](https://arxiv.org/abs/2612.14202)（无对齐浪费的双精度独立页池与在线降级）。

> 个人实验原型，非生产推理引擎组件。实测环境为单台 `RTX 4080 Laptop GPU`（`12 GiB` GDDR6，`SM89`，WSL2，CUDA 12.8）与 `Qwen3-1.7B`（28 层 GQA，`batch_size = 1`）。在 `4K–8K` 短上下文下，分块归约核启动开销使解码比 PyTorch BF16 SDPA 慢 `24%–29%`；当上下文跨过 `~12K` 进入显存带宽受限区后，压缩收益才转化为实际提速。

![RTX 4080 SM89 分页解码延迟与等效带宽扩展曲线](assets/sm89_decode_scaling.svg)

---

## 主要实测结果

| 实验内容 | 测试条件 | 结果 |
|---|---|---|
| 28 层分页解码延迟与显存边界 | `Qwen3-1.7B` 28 层随机物理页，`batch_size = 1`，上下文 `4K → 128K` | `4K / 8K` 因核启动开销占主导，耗时 `2.4 / 4.2 ms`（BF16 为 `1.8 / 3.0 ms`，慢约四分之一）；`32K` 时反超至 `5.3 ms`（BF16 `10.3 ms`，快 `1.95` 倍）；`64K` 时 `9.5 ms`（BF16 `19.6 ms`，快 `2.06` 倍，等效 BF16 带宽 `791 GB/s`，超过该卡实测 `383 GB/s` 物理 GDDR6 上限）。到 `128K` 时 BF16 需 `14.0 GiB` 溢出 12G 显存掉入 PCIe（`288.5 ms`），本方案全部 KV 占 `3.95 GiB`、耗时 `19.8 ms`；若与同样能塞进显存的 `FP8`（`7.22 GiB`，`21.9 ms`）公平对比，解码快 `1.11` 倍、省出 `3.27 GiB` 显存 |
| `Qwen3-1.7B` 精度消融与大海捞针 | 5 个 Python 标准库源码模块续写 48 步教师强制 KL/PPL + `4K/16K` 五深度 6 位密钥检索 | `Qwen3-1.7B` 第 0 层 `k_norm` 存在 `34.4` 倍通道离群值，朴素全 FP4 在 `2K` 处平均 KL 劣化至 `0.204 nats`；加入与 RoPE 旋转可交换的配对通道平滑、寄存器内 $H_{32}$ 变换及 `64` token（16 首 + 48 近）FP8 窗口后，`2K / 4K / 8K` 平均 KL 分别降至 `0.011 / 0.006 / 0.032 nats`（`4K` Top-1 一致率 `100%`），`4K` 与 `16K` 五深度密钥检索 `10/10` 全中 |
| PD 分离 KV 打包传输 | 28 层完整 `GPU 打包 -> 锁页内存 -> PCIe 或回环 TCP -> 解包至离散物理页` | `32K` 上下文传输负载从 `3,584 MiB` 压至 `1,013 MiB`（缩小 `3.54` 倍），主机内 PCIe 端到端耗时 `567.3 -> 185.6 ms`（快 `3.06` 倍），回环 TCP `17.88 -> 4.70 s`（快 `3.80` 倍），接收端解码输出与发送端逐位一致 |

---

## 核心机制

1. **与 RoPE 旋转可交换的 `k_norm` 配对平滑（`src/sm89_fp4kv/cache.py`）**：对共享同一二维旋转角的通道对 $(d, d+64)$ 取各向同性均方根尺度 $\gamma_d$，将离线权重决定的固定离群增益从 4-bit $K$ 转移到 8-bit $Q$ 上，无需离线校准集，也不增加每 token 存储开销。
2. **单周期 `PRMT` 寄存器解包驱动双阶段 FP8 Tensor Core（`csrc/sm89_fp4kv_kernels.cu`）**：利用单条硬件 `__byte_perm`（`PRMT`）指令加符号位拼接将 4 个 `E2M1` 半字节无分支解包为 `E4M3x4`；$K$ 按 token 主序存放、$V$ 按 16 通道微组主序存放并将 $V$ 的微尺度吸收进 softmax 权重，使 $QK^T$ 与 $PV$ 两步矩阵乘均落在 `SM89` 原生 `mma.sync.m16n8k32.e4m3` 上。
3. **无填充双精度独立页池（`cache.py`）**：虚拟页表高位标记该页属于 `FP8` 池（`4,224 B/页·头`，驻留首尾共 64 token）还是 `FP4` 池（`2,312 B/页·头`），滑出近期窗口的整页在 GPU 上原地降级为 `FP4`。

---

## 局限与尚未覆盖的部分

- **短序列（`\le 8K`）比原生 BF16 慢**：当前 Split-K 分块加归约两步核启动有约 `0.6–1.2 ms`（28 层合计）固定开销，在 `batch_size = 1` 且 KV 体积很小时得不偿失；实际服务应在 `< 12K` 时回退 FP8/BF16 或捕获进单图。
- **仅实现单请求（`batch_size = 1`）分页解码原型**：尚未封装为 vLLM V1 连续批处理（Continuous Batching）的 `AttentionBackend` 插件，也未把 Prefill 阶段的 KV 旋转量化融合进 FlashAttention 前向尾声。
- **模型与硬件覆盖面有限**：精度实验仅在 `Qwen3-1.7B` 上针对代码续写与密钥检索测过，尚未在更大参数量模型、数学长链推理或多机 RDMA 网卡上验证。

---

## 复现命令

```bash
make all test ARCH=sm_89
pip install -e ".[dev]"
pytest -q
python3 tools/check_public_tree.py
```

原始测试输出保存在 [`results/sm89_rtx4080_qwen3_17b.json`](results/sm89_rtx4080_qwen3_17b.json)，采用 [MIT](LICENSE) 协议开源。
