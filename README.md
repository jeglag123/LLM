# LongMem Agent — 面向长期交互的 LLM 智能体记忆系统

> 广东工业大学 · 计算机科学与技术 · 2027 考研复试项目  
> 仓库地址：<https://github.com/jeglag123/LLM>

[![Python 3.12+](https://img.shields.io/badge/Python-3.12+-blue)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI%2023%20Endpoints-009688)](https://fastapi.tiangolo.com/)
[![React 18](https://img.shields.io/badge/Frontend-React%2018%20%2B%20Vite-61DAFB)](https://react.dev/)
[![Embedding](https://img.shields.io/badge/Embedding-BGE--M3%20(1024d)-orange)](https://huggingface.co/BAAI/bge-m3)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 一、项目简介

本项目是一个**前后端分离、可解释、经真实隔离沙箱消融验证的 LLM 智能体长期记忆系统**，围绕“文献精读 → 经典复现 → 问题定位 → 校准改进 → 消融分析”的完整科研闭环构建。

| 参考论文 | 核心思想 | 本项目的复现与扩展 |
|---------|---------|-------------------|
| **MemGPT** (Packer et al., 2023) | 分层记忆与上下文预算 | 实现工作记忆 / 情景记忆 / 语义记忆三层结构 + 归档视图与 Token 预算控制 |
| **MemoryBank** (Zhong et al., 2023) | 艾宾浩斯遗忘曲线建模 | 实现 R/S 双参数衰减、召回强化（间隔效应）、低 R 软归档与恢复 |
| **A-MEM** (Wang et al., 2024) | 多信号联想记忆 | 扩展为**五信号相关性门控混合检索** + NetworkX 双向多源 BFS 激活扩散 |
| **Mem0** (2025) | 混合检索与冗余管理 | 引入轻量中英双语 BM25 词法信号 + 语义冗余检测（阈值 0.92） |
| **Graphiti / Reflexion** | 事实矛盾与检索反思 | 零成本否定词矛盾建边（`contradicts`）+ 可选检索质量反思与语义蒸馏 |

### 核心亮点

1. **五信号相关性门控混合检索**（`src/retrieval/hybrid.py` + `src/retrieval/bm25.py`）：融合语义、BM25 词法、图激活扩散、艾宾浩斯时间衰减与重要性先验，引入**零截断余弦校准与相关性门控**，解决无相关查询下先验信号劫持排序的问题。
2. **完整记忆生命周期**：支持自动建链、矛盾检测建边、冗余检测、召回强化、低 R 软归档（不物理删除）、归档恢复与语义蒸馏。
3. **前后端分离工程架构**：FastAPI 提供 23 个 REST/SSE 端点（含会话级并发锁、断连清理、多供应商 LLM 抽象与 OpenCode Go `x-opencode-session` 稳定会话头），React 18 + TypeScript + Vite + TailwindCSS + ECharts 独立工作台提供 5 个功能页；原 `frontend/app.py` Streamlit 界面保留作备份。
4. **严谨科研闭环**：基于本地 `BAAI/bge-m3` 在完全隔离的临时沙箱中完成双基准校准前后 8 组消融对比，冻结权重与测试集（零数据泄露），并如实定位 BM25 查询内 max 归一化与静态规则重要性两大局限。

---

## 二、系统架构

```text
┌──────────────────────────────────────────────────────────────────────┐
│                   前端层：React 18 + TypeScript + Vite                │
│  frontend-web/（TailwindCSS · ECharts · d3-force · 浅色/深色主题）     │
│  [对话与检索解释] [记忆库管理] [五信号检索诊断] [记忆图谱] [遗忘与评测看板] │
│                （备用界面：frontend/app.py Streamlit）                │
└─────────────────────────────────┬────────────────────────────────────┘
                                  │ HTTP / SSE (/api/*，Vite 本地代理)
                                  ▼
┌──────────────────────────────────────────────────────────────────────┐
│               服务层：FastAPI（src/api/，23 个端点）                  │
│  • 按会话 asyncio.Lock 并发闸门 + 全局 memory_lock (RLock) 保护       │
│  • SSE 流式输出（retrieval → reasoning/trace/token → memory_written） │
│  • 隔离沙箱评测（TemporaryDirectory + SynchronizedEmbedder）          │
└─────────────────────────────────┬────────────────────────────────────┘
                                  │
                                  ▼
┌──────────────────────────────────────────────────────────────────────┐
│               主控层：ConversationAgent（src/agent/）                 │
│  单轮闭环 + 可选 ReAct 工具调用 + 异步非阻塞写入 + SessionStore 持久化 │
└──────┬──────────────────────────┬─────────────────────────────┬──────┘
       │                          │                             │
       ▼                          ▼                             ▼
┌─────────────────┐    ┌───────────────────────┐    ┌──────────────────┐
│  检索层 (F/F2)   │    │  记忆核心层 (C/D/E)    │    │  模型层 (A/B)     │
│ 两阶段五信号门控 │    │ • ChromaDB 三层存储   │    │ • OpenCode Go    │
│ • Vector + BM25 │    │ • NetworkX 记忆图谱   │    │   (deepseek-v4.1 │
│ • 多源 BFS 扩散 │    │ • 艾宾浩斯遗忘与蒸馏   │    │    -flash, 默认) │
│ • 相关性门控重排 │    │ • 矛盾建边 / 冗余检测  │    │ • 多供应商可插拔  │
└─────────────────┘    └───────────────────────┘    │ • 本地 BGE-M3    │
                                                    └──────────────────┘
```

---

## 三、核心创新：五信号相关性门控混合检索

### 3.1 评分公式（冻结默认权重）

$$\text{sim}(m, q) = \max\bigl(0,\ \min(1,\ \cos(\mathbf{e}_m, \mathbf{e}_q))\bigr)$$

$$g(m, q) = \max\bigl(\{\text{sim}(m,q),\ \text{bm25}(m,q),\ \text{act}(m,q)\} \cap \text{已开启信号}\bigr)$$

$$\text{score}(m, q) = \alpha \cdot \text{sim}(m, q) + \varepsilon \cdot \text{bm25}(m, q) + \delta \cdot \text{act}(m, q) + g(m, q) \cdot \bigl(\beta \cdot \text{recency}(m) + \gamma \cdot \text{imp}(m)\bigr)$$

- 当语义、BM25、图激活三项查询相关信号全部关闭时，门控系数 $g(m, q)$ 退化为 `1.0`（纯先验消融语义）。
- `RetrievalResult` 保留原始未门控的 `recency` 与 `imp` 分项得分用于界面透明展示，最终排序分使用门控后综合分。

| 信号 | 符号 | 默认权重 | 计算来源 | 角色 |
|------|------|---------|---------|------|
| 语义相似度 | $\alpha$ | `0.30` | 本地 BGE-M3（1024 维）零截断余弦 | 查询相关证据 |
| 时间衰减 | $\beta$ | `0.20` | 艾宾浩斯可提取度 $R = e^{-\Delta t / (\tau \cdot S)}$ | 查询无关先验（受门控） |
| 重要性 | $\gamma$ | `0.15` | 1–10 分线性归一化 $(imp - 1)/9$ | 查询无关先验（受门控） |
| 图关联激活 | $\delta$ | `0.15` | 双向多源 BFS 激活扩散（1–3 跳，衰减 0.6） | 查询相关证据 |
| BM25 关键词 | $\varepsilon$ | `0.20` | 英文完整词元 + 中文单字/2-gram，查询内 max 归一化 | 查询相关证据 |

### 3.2 两阶段召回流程

1. **阶段一（双路初筛）**：ChromaDB 向量召回 Top-K 活跃记忆，并合并轻量 BM25 词法 Top-K 活跃候选。
2. **阶段二（图扩散与统一重排）**：按启用语义/词法加权相关度（阈值 `> 0.35`）选取至多 Top-5 种子，执行 `bfs_activate_multi` 双向多源 BFS（1–3 跳、不计种子自身激活、同种子成环不重复叠加），补入激活值 `> 0.05` 的活跃邻居，最后对全部候选执行统一的五信号相关性门控重排。

---

## 四、真实双基准沙箱评测与消融闭环

评测在**完全隔离的临时沙箱**（`tools/run_evaluation.py`）中使用真实本地 **`BAAI/bge-m3`** 运行，绝不污染正式 `data/chroma/`、`data/memory_graph.json` 或 `data/call_logs.db`。校准前后**冻结权重 `0.30 / 0.20 / 0.15 / 0.15 / 0.20` 与测试集，零数据泄露调参**。

原始报告：`output/evaluations/pre_calibration/ablation_comparison.md` 与 `output/evaluations/ablation_comparison.md`。

### 4.1 基准数据集说明（如实披露）

| 数据集 | 文件 | 规模 | 说明 |
|--------|------|------|------|
| `chinese_longmem` | `data/benchmarks/chinese_longmem_eval.json` | 89 条记忆、42 条边、72 条查询（跨度 0.5–88 天） | 自建高区分度中文长期记忆基准，覆盖 `importance`(12)、`lexical_proper_noun`(15)、`multi_hop_graph`(15)、`semantic`(15)、`temporal`(15) 五维度 |
| `locomo_subset` | `data/benchmarks/locomo_subset.json` | 60 条记忆、36 条边、28 条查询（跨 12 会话，1–88 天） | **LoCoMo 兼容本地结构化子集**（并非官方全量），覆盖 `single_hop`(7)、`multi_hop`(7)、`temporal_reasoning`(7)、`preference_evolution`(7) |

### 4.2 `chinese_longmem`（72 问）校准前后对比

| 配置 | R@1 (Pre→Post) | R@5 (Pre→Post) | R@10 (Pre→Post) | MRR (Pre→Post) | NDCG@5 (Pre→Post) |
|------|----------------|----------------|-----------------|----------------|-------------------|
| `ablation_full` | `0.6389 → 0.6250` | `0.9167 → 0.9722` (**+0.0555**) | `0.9306 → 0.9861` (**+0.0555**) | `0.7622 → 0.7771` (**+0.0149**) | `0.8005 → 0.8252` (**+0.0247**) |
| `ablation_no_bm25` | `0.3611 → 0.7917` (**+0.4306**) | `0.7639 → 1.0000` | `0.8194 → 1.0000` | `0.5225 → 0.8889` (**+0.3664**) | `0.5778 → 0.9177` |
| `ablation_no_semantic` | `0.5139 → 0.5833` | `0.8889 → 0.9306` | `0.9306 → 0.9444` | `0.6805 → 0.7325` | `0.7293 → 0.7816` |
| `ablation_no_recency` | `0.5833 → 0.5694` | `0.9444 → 0.9861` | `0.9722 → 0.9861` | `0.7491 → 0.7558` | `0.7965 → 0.8149` |
| `ablation_no_importance` | `0.6111 → 0.6389` | `0.9167 → 0.9861` | `0.9444 → 0.9861` | `0.7490 → 0.7979` | `0.7895 → 0.8463` |
| `ablation_no_graph` | `0.6389 → 0.6250` | `0.8611 → 0.9722` | `0.9167 → 1.0000` | `0.7431 → 0.7920` | `0.7682 → 0.8361` |
| `baseline_vector_only` | `0.7222` | `0.9861` | `1.0000` | `0.8519` | `0.8851` |
| `baseline_bm25_only` | `0.5139` | `0.9167` | `0.9306` | `0.6984` | `0.7526` |

> 分维度亮点：`ablation_full` 的 `semantic` 维度 MRR 从 `0.4917` 提升至 `0.6300`（**+0.1383**），`multi_hop_graph` 维度 R@5 从 `0.9333` 提升至 **`1.0000`**；`ablation_no_bm25` 校准后全面超越纯 BGE-M3 向量基线（MRR `0.8889` vs `0.8519`）。

### 4.3 `locomo_subset`（28 问，跨 12 会话）校准前后对比

| 配置 | R@1 (Pre→Post) | R@5 (Pre→Post) | R@10 (Pre→Post) | MRR (Pre→Post) | NDCG@5 (Pre→Post) |
|------|----------------|----------------|-----------------|----------------|-------------------|
| `ablation_full` | `0.6607 → 0.6607` | `0.9643 → 0.9643` | `0.9821 → 0.9821` | `0.8095 → 0.7982` | `0.8419 → 0.8348` |
| `ablation_no_bm25` | `0.3393 → 0.5536` (**+0.2143**) | `0.8036 → 0.9643` | `0.8571 → 0.9821` | `0.5292 → 0.7444` (**+0.2152**) | `0.5892 → 0.7965` |
| `ablation_no_semantic` | `0.5893 → 0.6429` | `0.9464 → 0.9286` | `0.9821 → 0.9821` | `0.7530 → 0.7688` | `0.7931 → 0.8027` |
| `ablation_no_recency` | `0.6429 → 0.5357` | `0.9643 → 0.9643` | `0.9821 → 0.9643` | `0.7929 → 0.7351` | `0.8330 → 0.7965` |
| `ablation_no_importance` | `0.6250 → 0.6607` | `0.9643 → 0.9643` | `0.9821 → 0.9643` | `0.7786 → 0.8065` | `0.8229 → 0.8441` |
| `ablation_no_graph` | `0.6964 → 0.6429` | `0.9107 → 0.9286` | `1.0000 → 0.9643` | `0.8127 → 0.7857` | `0.8223 → 0.8192` |
| `baseline_vector_only` | `0.5536` | `0.9643` | `0.9643` | `0.7500` | `0.8009` |
| `baseline_bm25_only` | `0.5714` | `0.9107` | `0.9286` | `0.7292` | `0.7715` |

> 校准后 `locomo_subset` 上 `ablation_full` 的 `single_hop` 维度达 `1.0000`；整体领先纯向量基线 MRR `+0.0482`、R@1 `+0.1071`，领先纯 BM25 基线 MRR `+0.0690`、R@1 `+0.0893`，并击败 `no_semantic / no_recency / no_graph / no_bm25` 四组消融（注：`no_importance` MRR 为 `0.8065`，略高于 `full` 的 `0.7982`，反映出静态关键词重要性打分仍有优化空间）。

### 4.4 误差分析与科研闭环

1. **第一层根因（已修复）**：旧线性映射 `(cos+1)/2` 将不相关记忆余弦值压到 `0.5+`，而时间/重要性先验直接相加，导致无相关记忆劫持 Top-K。引入**零截断余弦 + 相关性门控 $g(m,q)$** 后，`chinese_longmem` 的 `ablation_no_bm25` MRR 从 `0.5225` 跃升至 `0.8889`，`locomo_subset` 从 `0.5292` 跃升至 `0.7444`。
2. **第二层根因（已定位，作为后续研究方向）**：当前 `BM25Scorer` 使用**查询内 max 归一化**，即使弱相关文档在缺乏强词法命中时也会被拉伸至 `1.0`，重新打开相关性门控并放大先验噪声，解释了为何 `chinese_longmem` 上 `ablation_full`（`0.7771`）低于 `ablation_no_bm25`（`0.8889`）。同时，静态关键词规则的重要性打分在跨会话偏好演化场景下区分度不足。
3. **下一步改进**：① 将 BM25 改用全局/语料统计饱和映射（如 `score / (score + k)`）而非查询内 max 拉伸；② 以可学习/上下文感知的重要性估计替代静态关键词表；③ 扩展到更大规模公开多会话基准并引入在线权重自适应。

---

## 五、目录结构

```text
面向长期交互的 LLM 智能体记忆系统/
├── docs/                            # 文档目录
│   ├── README.md                    # 项目总览（与 代码/README.md 同步）
│   ├── architecture.md              # v2.0 系统架构与算法推导
│   ├── interview_qa.md              # 源码级考研复试 Q&A 手册
│   ├── demo_script.md               # 3–5 分钟复试现场演示脚本与应急预案
│   └── module_guide.md              # 模块使用说明
└── 代码/
    ├── README.md                    # GitHub 仓库首页说明（与 docs/README.md 同步）
    ├── .env.example                 # 环境变量模板（不含真实密钥）
    ├── .gitignore
    ├── requirements.txt
    ├── config/
    │   ├── llm.yaml                 # 默认 opencode_go + 多供应商可插拔
    │   ├── memory.yaml              # 五信号权重、遗忘、图谱与蒸馏参数
    │   └── evaluation.yaml          # 评测数据集与输出配置
    ├── src/
    │   ├── api/                     # FastAPI 服务层（23 端点 + SSE + 隔离评测）
    │   │   ├── app.py / routes.py / schemas.py / services.py
    │   ├── agent/                   # 对话主控、ReAct、工具、SessionStore
    │   │   ├── conversation.py / react.py / tools.py / session_store.py
    │   ├── retrieval/               # 五信号相关性门控混合检索 + 轻量 BM25
    │   │   ├── hybrid.py / bm25.py
    │   ├── memory/                  # ChromaDB 分层存储 / 重要性 / 遗忘与蒸馏 / 图谱
    │   │   ├── storage.py / importance.py / forgetting.py / graph.py
    │   ├── embedding/model.py       # 本地 BGE-M3（1024 维）封装
    │   ├── llm/client.py            # 多供应商 LLM 适配（含 x-opencode-session）
    │   └── evaluation/              # 隔离沙箱基准评测器与 LLM 裁判
    │       ├── benchmark.py / judge.py
    ├── frontend-web/                # 主前端：React 18 + TS + Vite + Tailwind + ECharts
    ├── frontend/app.py              # 备用前端：Streamlit
    ├── tools/
    │   ├── start_demo.py            # 一键体检与启动器（自动避让端口）
    │   ├── run_evaluation.py        # 隔离沙箱基准与 8 组消融运行器
    │   └── test_llm.py              # LLM 连通性检查
    ├── data/benchmarks/             # 评测基准（chinese_longmem_eval.json / locomo_subset.json）
    ├── output/evaluations/          # 实测报告与校准前后消融汇总
    └── tests/                       # 单元、校准与端到端测试
```

---

## 六、快速开始

### 6.1 环境要求

- Python **3.12+**
- Node.js（运行主前端 `frontend-web/` 需要）
- 约 5GB 磁盘空间（本地 `BAAI/bge-m3` 模型约 2.2GB，CPU 亦可运行）

### 6.2 安装与环境变量配置

```bash
# 1. 进入代码目录并创建虚拟环境
cd 代码
python -m venv venv
venv\Scripts\activate          # Windows（macOS/Linux: source venv/bin/activate）

# 2. 安装后端依赖
pip install -r requirements.txt

# 3. 安装主前端依赖
cd frontend-web && npm install && cd ..

# 4. 配置环境变量（默认主用 OpenCode Go）
copy .env.example .env         # Windows（macOS/Linux: cp .env.example .env）
```

在 `.env` 中填入对应密钥（`.env` 已被 `.gitignore` 忽略，**切勿提交真实密钥**）：

| 环境变量 | 对应供应商 | 说明 |
|---------|-----------|------|
| `OPENCODE_API_KEY` | `opencode_go`（默认） | `https://opencode.ai/zen/go/v1`，模型 `deepseek-v4.1-flash`，自动附带稳定 `x-opencode-session` 请求头 |
| `HUAWEI_API_KEY` | `huawei`（备选） | 华为云 MaaS Anthropic 兼容协议 |
| `ZHIPU_API_KEY` | `zhipu`（备选） | 智谱 GLM-4-Flash |
| `SILICONFLOW_API_KEY` | `siliconflow`（备选） | 硅基流动 OpenAI 兼容协议 |
| `DEEPSEEK_API_KEY` | `deepseek`（备选） | DeepSeek 官方 API |

切换供应商只需修改 `config/llm.yaml` 的 `active` 字段；本地 `ollama` 模式无需 API Key。

### 6.3 一键体检与启动

```bash
# 启动前体检（仅检查环境、依赖、配置与端口，不拉起服务）
python tools/start_demo.py --check-only

# 默认启动：FastAPI 后端（8000）+ React/Vite 工作台（5173），端口冲突时自动避让
python tools/start_demo.py

# 其他模式
python tools/start_demo.py --mode api        # 仅启动 FastAPI（Swagger: /docs）
python tools/start_demo.py --mode streamlit  # 启动备用 Streamlit 界面（8501）
python tools/start_demo.py --no-browser      # 不自动打开浏览器
```

### 6.4 复现评测与消融实验

```bash
python tools/test_llm.py                                      # 检查 LLM 连通性
python tools/run_evaluation.py --dataset chinese_longmem --ablation
python tools/run_evaluation.py --dataset locomo_subset --ablation
python tools/run_evaluation.py --dataset all --ablation
```

---

## 七、前端工作台页面

主前端 `frontend-web/` 包含 5 个功能视图：

| 路由 | 导航名称 | 核心功能 |
|------|---------|---------|
| `/` | 对话与检索解释 | 多会话对话、SSE 流式输出与思维/工具轨迹、每轮命中记忆与五信号实时拆解 |
| `/memories` | 记忆库管理 | 按层级（活跃/情景/语义/归档）筛选与搜索、新建/编辑、软归档与恢复、归档扫描、语义蒸馏 |
| `/diagnostics` | 五信号检索诊断 | 在线调整权重与 5 个消融开关，查看原始未门控分项得分与门控综合得分对比 |
| `/graph` | 记忆图谱 | `d3-force` 交互式关联网络、`related`/`contradicts` 等边展示、多源 BFS 激活扩散演示与图谱重建 |
| `/dashboard` | 遗忘与评测看板 | 艾宾浩斯 `τ`/`recall_boost`/`archive_threshold` 实时曲线仿真、双基准消融实验 ECharts 对比看板与沙箱重跑 |

---

## 八、核心参考文献

1. Packer et al., *MemGPT: Towards LLMs as Operating Systems*, 2023.
2. Zhong et al., *MemoryBank: Enhancing LLMs with Long-term Memory*, 2023.
3. Wang et al., *A-MEM: Augmenting Autonomic LLM Memory with Multi-signal Integration*, 2024.
4. Chen et al., *BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings*, 2024.
5. Shinn et al., *Reflexion: Language Agents with Verbal Reinforcement Learning*, 2023.

## License

MIT License © 2026 GDUT CS 2027
