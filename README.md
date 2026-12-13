# HDV-CAD

[英文论文（PDF）](docs/HDV-CAD.pdf)

**基于异构双判别器的自优化三维参数化 CAD 建模。** HDV-CAD 将自然语言需求转换为可编辑的 SSR 代码和 STEP 模型：先从本地 CAD 语料检索示例，再由生成模型构建候选，结合代码语义与分步图像进行核查，最多执行两轮反馈修正。整个过程无需训练或微调模型。

![HDV-CAD architecture](docs/framework.png)

本仓库包含完整推理流程、本地混合检索数据库（包括 BGE-M3 向量索引）和 PythonOCC 建模组件。

生成模型展示：
![HDV-CAD showcase](docs/showcase.png)

## Paper

**[HDV-CAD: A Multi-Agent Approach to Self-Refining Generative Modeling for 3D Parametric CAD](docs/HDV-CAD.pdf)**

Ziyi Guo<sup>1</sup>, Weize Quan<sup>2</sup>, Weiming Dong<sup>2</sup> · September 2026

<sup>1</sup> School of Artificial Intelligence, University of Chinese Academy of Sciences<br>
<sup>2</sup> Institute of Automation, Chinese Academy of Sciences

这份英文预印本译自第一作者的科研实践报告，介绍了代码语义与分步视觉双判别机制、置信度融合规则，以及生成实验和消融实验的结果。

## 快速开始

### 1. 安装环境

在本仓库根目录执行：

```bash
conda env create -f environment.yml
conda activate hdv-cad
```

需要 Python 3.12 和可用的 OpenGL 渲染环境。已有包含 [PythonOCC](https://github.com/tpaviot/pythonocc-core) 的环境时，可直接安装 `requirements.txt`。

首次检索会下载 [BGE-M3](https://huggingface.co/BAAI/bge-m3) 权重。向量数据库已随仓库提供，无需再次编码全部语料；模型权重用于编码新的需求，下载后可从本地缓存加载。

### 2. 配置模型服务

```bash
export DEEPSEEK_API_KEY="你的 DeepSeek 密钥"
export DASHSCOPE_API_KEY="你的 DashScope 密钥"
```

默认模型为 `deepseek-v4-pro`、`qwen3-coder-plus` 和 `qwen3-vl-plus`。密钥只从环境变量读取，也可以用 `QWEN_API_KEY` 代替 `DASHSCOPE_API_KEY`。如需使用 `.env`，复制并编辑 `.env.example`，再执行 `set -a; source .env; set +a`；程序不会自动加载该文件。

### 3. 生成一个样本

```bash
python run_pipeline.py \
  --description-file examples/cylinder.txt \
  --work-dir outputs/cylinder
```

这条命令会在样例上执行完整架构流程。

也可以直接输入需求：

```bash
python run_pipeline.py \
  --description "A hollow cylinder with outer radius 5, inner radius 3 and height 10." \
  --work-dir outputs/tube
```

中断后重复同一条命令即可续跑。已保存的初始生成、候选编译和独立判别结果会被复用；修改需求、配置或数据库后请使用新的输出目录。

## 输出

终端会打印最终 SSR、PNG、STEP 和 `hdv_summary.json` 的位置。每个 `round_N/` 保留当前 SSR、完整 CoT、编译 JSON、按步骤排列的 `MI` 图像、最终 `MU` 图像、两路判别响应及融合反馈。

| 状态 | 含义 |
| --- | --- |
| `accepted` | 候选满足双判别融合的接受条件 |
| `retained_unaccepted` | 两轮反馈已用尽，保留最新可编译候选；尚未获判别接受 |
| `dropped` | 当前候选及其一次 Pattern Q 修复均无法编译或渲染 |

前两种状态表示流程完成，退出码为 `0`；`dropped` 为 `2`；依赖、网络、配置或模型协议错误为 `1`。模型服务故障不作为 CAD 判错依据。

`round_N` 记录物理候选；Pattern Q 也会产生一个新目录。真正的反馈次数是汇总中的 `feedback_iteration_count`，上限为 2。

## 架构与配置

混合检索使用 `0.3 × 向量分数 + 0.7 × 全文分数`，分别归一化后取 Top-3。每个候选必须先编译并产生有序 MI/MU，然后并行调用两个独立判别器：

- **代码语义判别器**读取需求、完整 SSR 和完整 CoT，输出正误、置信度与代码反馈。
- **视觉判别器**读取需求、首尾 CoT 窗口和有序 MI/MU，不读取 SSR 或代码判别结果。CoT 预算为 20,000 字符，超出时保留约 40% 头部、60% 尾部。

| 语义判断 S | 视觉判断 V | 融合结果 |
| --- | --- | --- |
| 正确 | 正确 | 接受 |
| 正确 | 错误 | 视觉反馈 |
| 错误 | 错误 | 语义与视觉反馈 |
| 错误，置信度 < 0.8 | 正确 | 按语义软错误接受 |
| 错误，置信度 ≥ 0.8 | 正确 | 语义反馈 |

编译或渲染失败时，每个候选只调用一次 Pattern Q，再次失败则丢弃。融合拒绝时，生成模型结合知识约束、当前完整输出和 `F_call` 修正 SSR。新候选始终重新编译，最多生成 `I1`、`I2`，不比较候选或回滚。

如需修改模型名称、服务地址或超时：

```bash
cp config.example.json config.local.json
# 编辑 config.local.json
python run_pipeline.py --config config.local.json \
  --description-file examples/cylinder.txt --work-dir outputs/cylinder_custom
```

DeepSeek 模型与地址分别由 `DEEPSEEK_MODEL`、`DEEPSEEK_BASE_URL` 覆盖；生成服务必须返回 `reasoning_content`。配置中的 DeepSeek 请求温度保留为 `0.7`；[当前官方思考模式](https://api-docs.deepseek.com/guides/thinking_mode/)会忽略温度参数，实际采样行为以服务端实现为准。

## 数据与目录

```text
HDV-CAD/
├── run_pipeline.py       # 单样本完整流程
├── hdv_cad/              # 检索、生成、双判别、融合与反馈
│   └── cad/              # SSR 解析和 PythonOCC 几何组件
├── data/                 # 10,000 条检索语料、向量缓存、知识约束
├── examples/             # 一个自然语言需求示例及其 ground truth
├── scripts/              # 环境自检和检索索引重建
├── tests/                # 核心流程回归测试
└── docs/                 # 论文、架构图与生成示例
```

数据库保留原始记录及来源字段，向量行顺序与 JSONL 一一对应。`data/index_manifest.json` 绑定语料、模型版本和向量文件的 SHA-256；检测到内容变化时会拒绝使用旧索引。修改本地语料后运行：

```bash
python scripts/build_index.py
```

数据结构和来源见 [data/README.md](data/README.md)。BGE-M3 权重、API 密钥、运行日志和生成结果不随代码发布。

## 致谢与许可

SSR 表示、知识约束和 CAD 执行组件沿用 Seek-CAD，本仓库在其基础上实现 HDV-CAD 双判别自优化流程。保留原有 [MIT 许可](LICENSE)及版权声明；数据和第三方组件的来源见 [NOTICE](NOTICE)。
