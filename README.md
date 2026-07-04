# nanochat

![nanochat logo](dev/nanochat.png)
![scaling laws](dev/scaling_laws_jan26.png)

nanochat 是最简单的 LLM 训练实验框架。它设计为在单个 GPU 节点上运行，代码极简且易于修改，覆盖了 LLM 的所有主要阶段，包括分词（tokenization）、预训练（pretraining）、微调（finetuning）、评估（evaluation）、推理（inference）和聊天界面（chat UI）。例如，你可以在 8×H100 GPU 节点上用约 2 小时、花费约 $48 美元训练出一个 GPT-2 级别的 LLM（2019 年训练 GPT-2 的成本约 $43,000 美元），然后在类似 ChatGPT 的 Web 界面中与它对话。使用抢占式实例，总成本可以低至约 $15 美元。更一般地说，nanochat 通过一个唯一的复杂度旋钮 `--depth`（GPT Transformer 模型的层数，GPT-2 级别大约对应 depth=26），即可开箱即用地训练一整套计算最优的模型系列。所有其他超参数（Transformer 的宽度、注意力头数、学习率调整、训练步数、权重衰减等）都会自动以最优方式计算。

关于本仓库的问题，推荐使用 [DeepWiki](https://deepwiki.com/karpathy/nanochat)、[Discussions 页面](https://github.com/karpathy/nanochat/discussions)或 [Discord #nanochat 频道](https://discord.com/channels/1020383067459821711/1427295580895314031)。

## GPT-2 速度挑战排行榜

目前开发的主要焦点是优化预训练阶段（计算量最大）。受 modded-nanogpt 仓库的启发，nanochat 维护了一个"GPT-2 极速挑战"排行榜，记录训练 nanochat 模型达到 GPT-2 级别能力（以 DCLM CORE 分数衡量）所需的墙钟时间。[runs/speedrun.sh](runs/speedrun.sh) 脚本始终反映了训练 GPT-2 级别模型并与其对话的标准方式。当前排行榜如下：

| # | 时间 | val_bpb | CORE | 描述 | 日期 | 提交 | 贡献者 |
|---|-------------|---------|------|-------------|------|--------|--------------|
| 0 | 168 小时 | - | 0.2565 | 原始 OpenAI GPT-2 checkpoint | 2019 | - | OpenAI |
| 1 | 3.04 | 0.74833 | 0.2585 | d24 基线，略微过训练 | 2026-01-29 | 348fbb3 | @karpathy |
| 2 | 2.91 | 0.74504 | 0.2578 | d26 略微欠训练 **+fp8** | 2026-02-02 | a67eba3 | @karpathy |
| 3 | 2.76 | 0.74645 | 0.2602 | 总 batch size 提升至 1M tokens | 2026-02-05 | 2c062aa | @karpathy |
| 4 | 2.02 | 0.71854 | 0.2571 | 更换数据集为 NVIDIA ClimbMix | 2026-03-04 | 324e69c | @ddudek @karpathy |
| 5 | 1.80 | 0.71808 | 0.2690 | 自动研究 [第一轮](https://x.com/karpathy/status/2031135152349524125) | 2026-03-09 | 6ed7d1d | @karpathy |
| 6 | 1.65 | 0.71800 | 0.2626 | 自动研究第二轮 | 2026-03-14 | a825e63 | @karpathy |

我们关注的主要指标是"达到 GPT-2 的时间"——在 8×H100 GPU 节点上超越 GPT-2（1.6B）CORE 分数所需的墙钟时间。GPT-2 的 CORE 分数为 0.256525。2019 年，训练 GPT-2 的成本约 $43,000 美元，得益于过去 7 年全栈的诸多进步，我们现在能做得如此之快且成本远低于 $100 美元（例如按当前约 $3/GPU/小时计算，8×H100 节点约 $24/小时，2 小时约 $48）。

详见 [dev/LEADERBOARD.md](dev/LEADERBOARD.md) 了解如何解读排行榜以及如何贡献。

## 快速开始

### 环境配置

nanochat 使用 [uv](https://docs.astral.sh/uv/) 管理依赖。安装方法：

```bash
uv sync --extra gpu    # 用于 CUDA GPU（A100/H100 等）
uv sync --extra cpu    # 或用于仅 CPU / MPS
source .venv/bin/activate
```

开发环境（额外安装 pytest、matplotlib、ipykernel、transformers 等）：

```bash
uv sync --extra gpu --group dev
```

### 复现 GPT-2 并与其对话

最有意思的事情是训练你自己的 GPT-2 并与它对话。完整的流程包含在单个文件 [runs/speedrun.sh](runs/speedrun.sh) 中，设计用于 8×H100 GPU 节点。从你喜欢的云服务商启动一台 8×H100 GPU 机器（例如 [Lambda](https://lambda.ai/service/gpu-cloud)），然后启动训练脚本：

```bash
bash runs/speedrun.sh
```

建议在 screen 会话中运行，因为这大约需要 ~3 小时。完成后，你可以通过类 ChatGPT 的 Web 界面与它对话。确保你的 uv 虚拟环境已激活（运行 `source .venv/bin/activate`），然后启动服务：

```bash
python -m scripts.chat_web
```

然后访问显示的 URL。例如在 Lambda 上，使用节点的公网 IP 加端口号，如 [http://209.20.xxx.xxx:8000/](http://209.20.xxx.xxx:8000/)。像与 ChatGPT 对话一样和你的 LLM 交谈吧！让它写故事或诗歌，问它你是谁来看看幻觉，问它为什么天空是蓝色的，或者为什么是绿色的。speedrun 是一个 4e19 FLOPs 能力的模型，所以有点像在跟幼儿园小朋友说话 :)。

---

<img width="2672" height="1520" alt="image" src="https://github.com/user-attachments/assets/ed39ddf8-2370-437a-bedc-0f39781e76b5" />

---

几点补充说明：

- 代码在 Ampere 8×A100 GPU 节点上也能正常运行，只是稍慢一些。
- 所有代码在单 GPU 上（省略 `torchrun`）也能正常运行，结果几乎一致（代码会自动切换到梯度累积模式），但需要等待 8 倍的时间。
- 如果你的 GPU 显存不足 80GB，需要调整一些超参数，否则会 OOM。在脚本中找到 `--device-batch-size`，逐步降低直到能运行。例如从 32（默认）降到 16、8、4、2 甚至 1。更极端的情况需要你对底层有更多了解。
- 大部分代码是相当标准的 PyTorch，应该可以在任何支持 PyTorch 的平台上运行——xpu、mps 等，但我个人没有充分测试所有这些路径，可能会有一些坑。

## 研究

如果你是研究者并希望帮助改进 nanochat，两个值得关注的脚本是 [runs/scaling_laws.sh](runs/scaling_laws.sh) 和 [runs/miniseries.sh](runs/miniseries.sh)。相关文档见 [Jan 7 miniseries v1](https://github.com/karpathy/nanochat/discussions/420)。对于快速实验（约 5 分钟的预训练运行），我最喜欢的规模是训练一个 12 层模型（GPT-1 大小），例如：

```
OMP_NUM_THREADS=1 torchrun --standalone --nproc_per_node=8 -m scripts.base_train -- \
    --depth=12 \
    --run="d12" \
    --model-tag="d12" \
    --core-metric-every=999999 \
    --sample-every=-1 \
    --save-every=-1 \
```

这会使用 wandb（运行名 "d12"），仅在最后一步运行 CORE 指标，不进行采样和中间 checkpoint 保存。我喜欢修改代码后重新运行 d12（或 d16 等），在迭代循环中观察是否有帮助。判断一个运行是否有帮助，我主要关注 wandb 中的以下图表：

1. `val_bpb`（与词表大小无关的 bits per byte 度量）随 `step`、`total_training_time` 和 `total_training_flops` 的变化。
2. `core_metric`（DCLM CORE 分数）
3. 显存利用率、`train/mfu`（模型 FLOPS 利用率）、`train/tok_per_sec`（训练吞吐量）

示例见[这里](https://github.com/karpathy/nanochat/pull/498#issuecomment-3850720044)。

值得重点强调的是，nanochat 围绕**一个唯一的复杂度旋钮**——Transformer 的深度来设计和配置。这个整数会自动决定所有其他超参数（Transformer 的宽度、注意力头数、学习率调整、训练步数、权重衰减……），使得训练出的模型是计算最优的。设计理念是用户无需关心或设置任何这些参数，只需通过 `--depth` 指定一个更大或更小的模型，一切就"自然运作"了。通过扫描不同的 depth，你可以获得 nanochat 一系列不同规模下的计算最优模型。GPT-2 级别的模型（目前最受关注）在当前的代码中大约处于 d24-d26 范围。对仓库的任何候选改进都需要有足够的原则性，确保在所有 depth 设置下都能正常工作。

## 在 CPU / MPS 上运行

[runs/runcpu.sh](runs/runcpu.sh) 脚本展示了一个在 CPU 或 Apple Silicon 上运行的简单示例。它会大幅缩小训练的 LLM，使其能在几十分钟内完成训练。你不会用这种方式获得强大的结果。

## 精度 / dtype

nanochat **不使用** `torch.amp.autocast`。相反，精度通过一个全局的 `COMPUTE_DTYPE`（定义在 `nanochat/common.py`）显式管理。默认情况下会根据硬件自动检测：

| 硬件 | 默认 dtype | 原因 |
|----------|--------------|-----|
| CUDA SM 80+ (A100, H100, …) | `bfloat16` | 原生 bf16 tensor cores |
| CUDA SM < 80 (V100, T4, …) | `float32` | 无 bf16；可通过 `NANOCHAT_DTYPE=float16` 使用 fp16（启用 GradScaler） |
| CPU / MPS | `float32` | 无低精度 tensor cores |

你可以通过 `NANOCHAT_DTYPE` 环境变量覆盖默认值：

```bash
NANOCHAT_DTYPE=float32 python -m scripts.chat_cli -p "hello"   # 强制 fp32
NANOCHAT_DTYPE=bfloat16 torchrun --nproc_per_node=8 -m scripts.base_train  # 强制 bf16
```

工作原理：模型权重以 fp32 存储（用于优化器精度），但我们自定义的 `Linear` 层在前向传播中将其转换为 `COMPUTE_DTYPE`。Embedding 层直接以 `COMPUTE_DTYPE` 存储以节省内存。这为我们提供了与 autocast 相同的混合精度优势，同时可以完全显式地控制每种运算使用什么精度。

注意：`float16` 训练会自动在 `base_train.py` 中启用 `GradScaler` 以防止梯度下溢。SFT 也支持此功能，但 RL 目前尚不支持。fp16 推理在任何地方都可以正常工作。

## Windows 兼容性说明

nanochat 原生设计用于 Linux 环境。在 Windows 上运行时，需要以下适配，这些修复已经整合到本仓库中：

### 已修复的 Windows 兼容性问题

| # | 问题 | 文件 | 修复方式 |
|---|------|------|----------|
| 1 | `torch.compile` 需要 Triton，Windows 不支持 | `scripts/base_train.py`, `scripts/chat_sft.py`, `nanochat/optim.py` | 检测 Triton 是否可用，不可用时跳过编译 |
| 2 | `torch.save` zip 格式在 Windows 上写入异常 | `nanochat/checkpoint_manager.py` | 使用 `_use_new_zipfile_serialization=False` |
| 3 | `signal.SIGALRM` 和 `signal.alarm` 是 Unix 专有 API | `nanochat/engine.py` | 通过 `hasattr(signal, 'SIGALRM')` 条件判断，Windows 上跳过超时机制 |
| 4 | `F.cross_entropy(reduction='mean')` 当所有目标为 -1 时返回 NaN | `nanochat/gpt.py` | 改用 `reduction='sum'` 再手动除以有效目标数，避免 0/0=NaN |
| 5 | SFT 训练中 progress/last_step 计算错误（梯度累积导致步数放大） | `scripts/chat_sft.py` | progress 和 last_step 改为基于 optimizer step 而非 data loader 迭代次数 |

### Windows 上的训练建议

- 使用 `--window-pattern L`（全上下文注意力），因为 FA3 仅在 Hopper（sm90）架构上可用，RTX 30/40 系列会回退到 SDPA
- 建议设置 `NANOCHAT_BASE_DIR` 到有足够空间的盘符（默认 `~/.cache/nanochat` 在 C 盘）
- 设置 `HF_ENDPOINT=https://hf-mirror.com` 使用 HuggingFace 镜像加速数据下载
- 如果 PyTorch CUDA 下载缓慢，可以先通过 pip 单独安装：`pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128`

## 本仓库的 Windows RTX 3070 训练记录

以下是在 **Windows 11 + RTX 3070 (8GB)** 上从零训练 d8 模型的完整记录：

### 环境

| 项目 | 配置 |
|------|------|
| 操作系统 | Windows 11 Pro |
| GPU | NVIDIA GeForce RTX 3070 (8GB, Ampere, sm86) |
| CUDA | cu128 |
| Python | 3.12 |
| PyTorch | 2.9.1+cu128 |
| 计算精度 | bfloat16（预训练）/ float32（SFT） |

### 训练流程

| 阶段 | 命令 | 耗时 | 关键参数 |
|------|------|------|----------|
| 下载数据 | `python -m nanochat.dataset -n 30 -w 4` | ~3 min | 30 shards (~2GB) |
| 训练分词器 | `python -m scripts.tok_train` | 53s | vocab_size=32768 |
| 基础预训练 | `python -m scripts.base_train --depth=8 --device-batch-size=2 --max-seq-len=1024 --window-pattern=L` | ~5h | d8 (125M 参数), 1920 步 |
| SFT 微调 | `python -m scripts.chat_sft --device-batch-size=1 --max-seq-len=1024` | ~1.7h | 500 步, total_batch_size=262144 |
| 聊天服务 | `python -m scripts.chat_web --source=sft` | - | http://localhost:8000 |

### 训练结果

| 指标 | 预训练完成 | SFT 完成后 |
|------|-----------|-----------|
| val_bpb | 0.95 | 0.52 |
| CORE 分数 | 0.097 | - |
| 显存占用 | ~2.0 GB | ~2.0 GB |
| 模型大小 | 125M 参数 | 125M 参数 |

### 注意事项

- RTX 3070 的 8GB 显存限制了可训练的模型大小，d8 (~125M) 是最安全的选择
- 要训练更大模型（如 d12 ~470M），建议使用 `--device-batch-size=1 --max-seq-len=512` 进一步节省显存
- SFT 阶段数据过滤器会自动跳过超过行容量或无可训练 token 的对话
- FA3 不可用（需要 Hopper sm90），自动使用 PyTorch SDPA 回退

## 使用指南

我发布了一系列可能包含有用信息的指南，从最近到最早：

- [2026-02-01: 以远低于 $100 的成本击败 GPT-2：nanochat 之旅](https://github.com/karpathy/nanochat/discussions/481)
- [Jan 7 miniseries v1](https://github.com/karpathy/nanochat/discussions/420) 记录了 nanochat 的第一个模型系列。
- 为 nanochat 添加新能力，参见 [指南：统计 strawberry 中 r 的数量 (以及如何一般性地添加能力)](https://github.com/karpathy/nanochat/discussions/164)。
- 自定义你的 nanochat，参见 [指南：为你的 nanochat 注入个性](https://github.com/karpathy/nanochat/discussions/139)，其中描述了如何通过合成数据生成并将这些数据混入 SFT 阶段来调整 nanochat 的个性。
- [2025-10-13: 原始 nanochat 帖子](https://github.com/karpathy/nanochat/discussions/1)，其中包含一些已过时的信息，模型也比当前 master 分支老旧得多（结果更差）。

## 文件结构

```
.
├── LICENSE
├── README.md
├── dev
│   ├── gen_synthetic_data.py       # 用于个性定制的合成数据示例
│   ├── generate_logo.html
│   ├── nanochat.png
│   └── repackage_data_reference.py  # 预训练数据 shard 生成
├── nanochat
│   ├── __init__.py                  # 空文件
│   ├── checkpoint_manager.py        # 保存/加载模型 checkpoint
│   ├── common.py                    # 各种小工具、便捷功能
│   ├── core_eval.py                 # 评估基础模型的 CORE 分数（DCLM 论文）
│   ├── dataloader.py                # 分词分布式数据加载器
│   ├── dataset.py                   # 预训练数据的下载/读取工具
│   ├── engine.py                    # 带 KV Cache 的高效模型推理
│   ├── execution.py                 # 允许 LLM 执行 Python 代码作为工具
│   ├── flash_attention.py           # FA3/SDPA 统一注意力接口
│   ├── fp8.py                       # FP8 训练支持
│   ├── gpt.py                       # GPT nn.Module Transformer
│   ├── logo.svg
│   ├── loss_eval.py                 # 评估 bits per byte（而非 loss）
│   ├── optim.py                     # AdamW + Muon 优化器（单 GPU 及分布式）
│   ├── tokenizer.py                 # GPT-4 风格的 BPE 分词器封装
│   └── ui.html                      # nanochat 前端的 HTML/CSS/JS
├── pyproject.toml
├── runs
│   ├── miniseries.sh                # 模型系列训练脚本
│   ├── runcpu.sh                    # 如何在 CPU/MPS 上运行的简单示例
│   ├── scaling_laws.sh              # 缩放定律实验
│   └── speedrun.sh                  # 训练约 $100 的 nanochat d20
├── scripts
│   ├── base_eval.py                 # 基础模型：CORE 分数、bits per byte、采样
│   ├── base_train.py                # 基础模型：训练
│   ├── chat_cli.py                  # 对话模型：命令行对话
│   ├── chat_eval.py                 # 对话模型：评估任务
│   ├── chat_rl.py                   # 对话模型：强化学习
│   ├── chat_sft.py                  # 对话模型：SFT 训练
│   ├── chat_web.py                  # 对话模型：WebUI 对话
│   ├── tok_eval.py                  # 分词器：评估压缩率
│   └── tok_train.py                 # 分词器：训练
├── tasks
│   ├── arc.py                       # 多项选择科学问题
│   ├── common.py                    # TaskMixture | TaskSequence
│   ├── customjson.py                # 从任意 jsonl 对话创建 Task
│   ├── gsm8k.py                     # 8K 小学数学问题
│   ├── humaneval.py                 # 简单 Python 编程任务
│   ├── mmlu.py                      # 广泛主题的多项选择题
│   ├── smoltalk.py                  # HuggingFace 的 SmolTalk 混合数据集
│   └── spellingbee.py               # 教模型拼写/计数字母的任务
├── tests
│   ├── test_attention_fallback.py
│   └── test_engine.py
└── uv.lock
```

## 贡献

nanochat 的目标是推动微型模型（可在低于 $1000 美元的预算内端到端运行）的前沿水平。可及性既关乎总体成本，也关乎认知复杂度——nanochat 不是一个面面俱到、高度可配置的 LLM "框架"；代码库中没有庞大的配置对象、模型工厂或 if-then-else 怪物。它是一个单一、统一、极简、可读、可修改、最大限度可 fork 的"强基线"代码库，旨在从头到尾运行并产出一个可以对话的 ChatGPT 模型。目前就个人而言，最有趣的部分是加速到达 GPT-2 的时间（即获得超过 0.256525 的 CORE 分数）。目前需要约 3 小时，通过改进预训练阶段可以进一步缩短这个时间。

**AI 政策**：提交 PR 时，请声明任何有大量 LLM 贡献的部分，以及并非你亲自编写或不完全理解的部分。

## 致谢

- 名称（nanochat）源自我之前的项目 [nanoGPT](https://github.com/karpathy/nanoGPT)（仅覆盖预训练）。
- nanochat 也受 [modded-nanoGPT](https://github.com/KellerJordan/modded-nanogpt) 启发，后者通过明确的指标和排行榜将 nanoGPT 游戏化，并借鉴了其中的许多想法和部分预训练实现。
- 感谢 [HuggingFace](https://huggingface.co/) 提供 fineweb 和 smoltalk。
- 感谢 [Lambda](https://lambda.ai/service/gpu-cloud) 为开发本项目提供的算力支持。
- 感谢首席 LLM 魔法师 🧙‍♂️ Alec Radford 的建议和指导。
- 感谢仓库总管 Sofie [@svlandeg](https://github.com/svlandeg) 帮助管理 nanochat 的 issue、PR 和讨论。

## 引用

如果你发现 nanochat 对你的研究有帮助，请使用以下格式引用：

```bibtex
@misc{nanochat,
  author = {Andrej Karpathy},
  title = {nanochat: The best ChatGPT that \$100 can buy},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/karpathy/nanochat}
}
```

## 许可证

MIT
