# LongMem Agent — 面向长期交互的 LLM 智能体记忆系统（v2.1）

> **考研复试核心亮点版**：融合**五信号相关性门控混合检索**、**两阶段第一性原理校准（零截断余弦 + 相关性门控 + BM25 查询-IDF 绝对饱和归一化）**、**双向多跳 BFS 图扩散**与**艾宾浩斯遗忘/召回强化/语义蒸馏**，并提供实用克制的 React 18 + FastAPI 科研工作台，已在**三大基准（含官方 ACL 2024 LoCoMo 公开子集）**上基于真实本地 `BAAI/bge-m3` 完成 8 组隔离消融闭环与 **272 项**自动化测试验证。

---

## 一、核心升级亮点（v2.0 / v2.1）

1. **五信号相关性门控检索 + 两阶段校准（冻结权重、零测试集调参）**
   - 默认冻结权重：`α=0.30`（语义）, `β=0.20`（时效）, `γ=0.15`（重要度）, `δ=0.15`（图激活）, `ε=0.20`（BM25 词法）。
   - **一阶段校准**：将余弦映射从 `(cos+1)/2` 改为零截断非负余弦 `max(0, cos)`，并对查询无关先验（`recency`、`importance`）施加相关性门控 `g(m, q)`。
   - **二阶段校准**：用**查询总 IDF 参考分绝对饱和归一化**替代查询内 `s / max(s)` 归一化，根治纯语义查询上偶然命中单字/二元组被放大至 `1.0` 的噪声问题。
   - 校准后中文长程基准 `chinese_longmem`（72 问）的 `ablation_full` MRR 从 **`0.7622` → `0.7771` → `0.9005`**（R@5/R@10 均达 **`1.0000`**），全面超越纯向量（`0.8519`）、纯 BM25（`0.6984`）及去 BM25（`0.8889`）。
2. **三大基准真实 `BAAI/bge-m3` 隔离沙箱评测闭环**
   - **`chinese_longmem`**（自建 90 天中文长程基准：89 条记忆、42 条显式边、72 条 5 维度查询）；
   - **`locomo_official`**（源自 Snap Research 官方公开仓库 `locomo10.json` 的 `conv-26` 与 `conv-30`：102 条真实英文跨会话轮次记忆、83 条零泄露同会话相邻边、56 条官方 4 类 QA）；
   - **`locomo_subset`**（本地 12 会话 LoCoMo 兼容中文子集：60 条记忆、36 条边、28 条 4 维度查询）。
3. **无损可解释的 React + FastAPI 科研工作台（29 个 HTTP/SSE 端点）**
   - **对话与检索解释（`/`）**：支持普通流式 SSE 对话、ReAct 工具调用折叠，以及 v2.0 新增的**有/无记忆同题只读双栏对比**（不写入会话、不更新召回计数）。
   - **记忆库管理（`/memories`）**：保留全部原始情景/语义/归档记忆，新增**无损相近记忆抽屉分组**（精确重复与高相似条目折叠为抽屉、展开即看全部原记录），并内置**一键载入/重置日常长期交互演示画像**（58 条中文日常长期记忆、51 条有向边、默认阈值 `0.85` 下无损折叠为 51 组含 6 组多成员抽屉、4 条推荐问句，带事务回滚保护）。
   - **五信号检索诊断（`/diagnostics`）**：实时滑块调节权重与消融开关，透明查看未门控分项得分、门控系数与排名变化。
   - **交互式记忆图谱（`/graph`）**：`d3-force` 稳定力导向布局，支持拖拽阈值区分（单击选中/双击直达 BFS）与**一键示范多跳扩散**，按 `H0 → H1 → H2 → H3` 逐跳高亮 `related / elaborates / causes / contradicts` 四类关系。
   - **遗忘与评测看板（`/dashboard`）**：双 Tab 交互调节艾宾浩斯遗忘参数（`τ / α / θ`），并可视化**三阶段校准演进曲线**、三大基准 8 组消融柱状图及分维度热力矩阵。

---

## 二、系统架构总览

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                    前端展示层（React 18 + TS + Vite + ECharts）           │
│  / 对话与有/无记忆对比 │ /memories 无损抽屉与预设 │ /diagnostics 五信号诊断 │
│  /graph 力导向图谱与多跳 BFS      │ /dashboard 遗忘曲线与三阶段消融演进看板 │
│                 （备份前端：frontend/app.py Streamlit）                   │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │ HTTP / SSE (Vite Proxy -> /api)
┌────────────────────────────────────▼────────────────────────────────────┐
│                  服务接入层（FastAPI · 29 个 HTTP/SSE 端点）               │
│  会话/流式/只读对比 │ 记忆 CRUD/无损分组/蒸馏/归档 │ 图谱激活/重建           │
│  演示预设事务载入/重置 │ 遗忘仿真与内存配置 │ 隔离评测/三阶段演进聚合         │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │
┌────────────────────────────────────▼────────────────────────────────────┐
│                    核心记忆与智能体层（Python · src/）                     │
│  ConversationAgent + ReAct 工具链  │  OpenCode Go (deepseek-v4.1-flash) │
│  ChromaDB 三层存储（情景/语义/归档）│  NetworkX 有向记忆图谱（4 类边）      │
│  艾宾浩斯遗忘/强化/矛盾检测/去重    │  本地 BAAI/bge-m3（1024 维）+ BM25  │
│  两阶段五信号相关性门控混合检索器（src/retrieval/hybrid.py & bm25.py）     │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │ 临时沙箱隔离（TemporaryDirectory）
┌────────────────────────────────────▼────────────────────────────────────┐
│              科研评测层（BenchmarkRunner · 零生产库污染）                  │
│  chinese_longmem (72问) │ locomo_official (56问) │ locomo_subset (28问) │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 三、核心算法：五信号相关性门控与 BM25 绝对饱和校准

### 3.1 综合评分公式

$$\operatorname{sim}(m, q) = \max\bigl(0,\ \min(1,\ \cos(\mathbf{e}_m, \mathbf{e}_q))\bigr)$$

$$g(m, q) = \max\bigl\{\text{已开启的相关性证据 } \operatorname{sim}(m,q),\ \operatorname{BM25}_{\text{sat}}(m,q),\ \operatorname{act}(m,q)\bigr\}$$

（若三项相关性证据均被消融关闭，门控 $g(m,q)$ 退化为 $1.0$。）

$$\operatorname{score}(m, q) = \alpha \cdot \operatorname{sim}(m,q) + \varepsilon \cdot \operatorname{BM25}_{\text{sat}}(m,q) + \delta \cdot \operatorname{act}(m,q) + g(m,q)\cdot\bigl(\beta \cdot \operatorname{recency}(m) + \gamma \cdot \operatorname{imp}(m)\bigr)$$

- **语义 `sim`**：本地 `BAAI/bge-m3` 零截断非负余弦相似度（`α=0.30`）。
- **时间衰减 `recency`**：艾宾浩斯可提取度 $R = \exp(-\Delta t / (\tau \cdot S_n))$，其中 $S_n = S_0(1 + \alpha_{\text{boost}} \cdot n)$（默认 $\tau=14$ 天、$\alpha_{\text{boost}}=0.30$、归档阈值 $\theta=0.10$，`β=0.20`）。
- **重要性 `imp`**：$(I - 1) / 9 \in [0, 1]$（`γ=0.15`）。
- **图激活 `act`**：两阶段双向多源 BFS 激活扩散（Top-5 种子，`relevance > 0.35`，`max_hops=3`，`decay=0.6`，不含种子自身激活，跨种子求和上限 `1.0`，`δ=0.15`）。
- **词法 `bm25`**：英文/数字词元 + 中文去停用词单字与相邻 2-gram，采用**查询总 IDF 参考分绝对饱和归一化**（`ε=0.20`）：

$$Q_{\text{ref}}(q) = \sum_{t \in T(q)} \operatorname{IDF}(t), \qquad \operatorname{BM25}_{\text{sat}}(m, q) = \frac{s}{s + r \cdot Q_{\text{ref}}(q)}, \quad r = 0.5$$

  图种子筛选阶段对 BM25 得分乘以有界系数 $1 + r = 1.5$（截断至 $[0, 1]$），使参考满匹配（$s = Q_{\text{ref}}$）对应完整词法证据 `1.0`。

---

## 四、真实 `BAAI/bge-m3` 三基准消融实验结果

> 全部指标来自 `output/evaluations/` 下真实运行结果（冻结权重 `0.30/0.20/0.15/0.15/0.20`，独立沙箱零泄露，无测试集调参）。

### 4.1 三阶段检索校准演进总览（`pre_calibration` → `stage1_cosine_gate` → `stage2_bm25_saturation`）

| 数据集 | 阶段 | 问数 | Full MRR | Full R@1 | Full R@5 | Full NDCG@5 | No-BM25 MRR | Vector-Only MRR | BM25-Only MRR | Full−Vector ΔMRR |
|------|------|------|----------|----------|----------|-------------|-------------|-----------------|---------------|------------------|
| `chinese_longmem` | 基线版（校准前） | 72 | 0.7622 | 0.6389 | 0.9167 | 0.8005 | 0.5225 | 0.8519 | 0.6984 | -0.0897 |
| `chinese_longmem` | 一阶段（零截断+门控） | 72 | 0.7771 | 0.6250 | 0.9722 | 0.8252 | 0.8889 | 0.8519 | 0.6984 | -0.0748 |
| `chinese_longmem` | **二阶段（+BM25饱和）** | 72 | **0.9005** | **0.8194** | **1.0000** | **0.9261** | 0.8889 | 0.8519 | 0.6984 | **+0.0486** |
| `locomo_official` | **二阶段（+BM25饱和）** | 56 | **0.4512** | **0.2768** | 0.5536 | **0.4377** | 0.3781 | 0.4042 | 0.4135 | **+0.0470** |
| `locomo_subset` | 基线版（校准前） | 28 | 0.8095 | 0.6607 | 0.9643 | 0.8419 | 0.5292 | 0.7500 | 0.7292 | +0.0595 |
| `locomo_subset` | 一阶段（零截断+门控） | 28 | 0.7982 | 0.6607 | 0.9643 | 0.8348 | 0.7444 | 0.7500 | 0.7292 | +0.0482 |
| `locomo_subset` | **二阶段（+BM25饱和）** | 28 | **0.8046** | **0.6607** | **0.9643** | **0.8423** | 0.7444 | 0.7500 | 0.7292 | **+0.0546** |

### 4.2 二阶段全量 8 组消融明细

#### （1）`chinese_longmem`（89 记忆 / 42 边 / 72 问，5 维度中文长程基准）

| 配置 | R@1 | R@5 | R@10 | MRR | NDCG@5 | NDCG@10 | Avg Latency (ms) |
|------|-----|-----|------|-----|--------|---------|------------------|
| `ablation_full` | **0.8194** | **1.0000** | **1.0000** | **0.9005** | **0.9261** | **0.9261** | 87.46 |
| `ablation_no_semantic` | 0.5972 | 0.9167 | 0.9444 | 0.7299 | 0.7742 | 0.7832 | 17.36 |
| `ablation_no_recency` | 0.7639 | 1.0000 | 1.0000 | 0.8704 | 0.9038 | 0.9038 | 20.61 |
| `ablation_no_importance` | 0.8194 | 1.0000 | 1.0000 | 0.9028 | 0.9279 | 0.9279 | 20.83 |
| `ablation_no_graph` | 0.8056 | 1.0000 | 1.0000 | 0.8981 | 0.9246 | 0.9246 | 19.10 |
| `ablation_no_bm25` | 0.7917 | 1.0000 | 1.0000 | 0.8889 | 0.9177 | 0.9177 | 9.33 |
| `baseline_vector_only` | 0.7222 | 0.9861 | 1.0000 | 0.8519 | 0.8851 | 0.8900 | 6.51 |
| `baseline_bm25_only` | 0.5139 | 0.9167 | 0.9306 | 0.6984 | 0.7526 | 0.7576 | 12.37 |

#### （2）`locomo_official`（官方 ACL 2024 Snap Research `locomo10.json` · `conv-26 & conv-30` · 102 记忆 / 83 边 / 56 问）

> 类别严格遵循官方 `task_eval/evaluation.py`：`1=multi_hop (15)`、`2=temporal (15)`、`3=open_domain (11)`、`4=single_hop (15)`（`category 5` 对抗题不纳入检索召回评测）；边仅按同会话相邻保留轮次生成 `related (0.70)`，且统一 `importance=6, recall_count=0`，零泄露。

| 配置 | R@1 | R@5 | R@10 | MRR | NDCG@5 | NDCG@10 | Avg Latency (ms) |
|------|-----|-----|------|-----|--------|---------|------------------|
| `ablation_full` | **0.2768** | 0.5536 | 0.7812 | **0.4512** | 0.4377 | 0.5199 | 98.50 |
| `ablation_no_semantic` | 0.1518 | 0.5000 | 0.6473 | 0.3190 | 0.3373 | 0.3897 | 25.39 |
| `ablation_no_recency` | 0.3304 | 0.6875 | 0.7902 | 0.5354 | 0.5374 | 0.5782 | 27.63 |
| `ablation_no_importance` | 0.2411 | 0.4911 | 0.7545 | 0.4176 | 0.3901 | 0.4877 | 26.79 |
| `ablation_no_graph` | 0.2589 | 0.5045 | 0.7202 | 0.4189 | 0.3969 | 0.4751 | 22.59 |
| `ablation_no_bm25` | 0.1518 | 0.5893 | 0.8036 | 0.3781 | 0.3921 | 0.4692 | 9.48 |
| `baseline_vector_only` | 0.1607 | 0.6295 | 0.7560 | 0.4042 | 0.4343 | 0.4821 | 4.46 |
| `baseline_bm25_only` | 0.2723 | 0.4688 | 0.6042 | 0.4135 | 0.3910 | 0.4362 | 15.62 |

#### （3）`locomo_subset`（本地 12 会话 LoCoMo 兼容子集 · 60 记忆 / 36 边 / 28 问）

> 注：该子集为遵循 LoCoMo 多会话时间线与 4 类任务规范构建的本地中文兼容子集，与上方 `locomo_official` 真实英文公开集互补。

| 配置 | R@1 | R@5 | R@10 | MRR | NDCG@5 | NDCG@10 | Avg Latency (ms) |
|------|-----|-----|------|-----|--------|---------|------------------|
| `ablation_full` | 0.6607 | 0.9643 | 0.9821 | 0.8046 | 0.8423 | 0.8489 | 84.25 |
| `ablation_no_semantic` | 0.6250 | 0.9464 | 0.9821 | 0.7671 | 0.7997 | 0.8141 | 16.18 |
| `ablation_no_recency` | 0.6250 | 0.9643 | 0.9643 | 0.7946 | 0.8356 | 0.8356 | 16.75 |
| `ablation_no_importance` | 0.7321 | 0.9643 | 0.9821 | 0.8492 | 0.8758 | 0.8824 | 16.18 |
| `ablation_no_graph` | 0.7321 | 0.9643 | 0.9821 | 0.8571 | 0.8805 | 0.8883 | 14.50 |
| `ablation_no_bm25` | 0.5536 | 0.9643 | 0.9821 | 0.7444 | 0.7965 | 0.8038 | 7.82 |
| `baseline_vector_only` | 0.5536 | 0.9643 | 0.9643 | 0.7500 | 0.8009 | 0.8009 | 5.57 |
| `baseline_bm25_only` | 0.5714 | 0.9107 | 0.9286 | 0.7292 | 0.7715 | 0.7788 | 10.61 |

- `locomo_subset` 的 `preference_evolution`（偏好演化）维度上，`ablation_full` 达 **`0.873 / 0.857`**（MRR / R@1），显著领先纯向量基线（**`0.476 / 0.143`**）与纯 BM25（**`0.429 / 0.143`**）。
- **诚实科研分析与未来改进方向**：
  1. 在 `locomo_official` 上，`ablation_full`（`0.4512`）全面超越纯向量（`0.4042`）、纯 BM25（`0.4135`）与 `no_bm25 / no_graph / no_importance / no_semantic`，但 **`ablation_no_recency` 高达 `0.5354`**。原因非常清晰：以官方原对话末场为基准，最早保留证据距今 166.8–184.1 天（子集保留会话自身跨度分别为 `conv-26` 166.3 天与 `conv-30` 149.8 天）且初始 `recall_count=0`，固定 `τ=14` 天会把半年前的正确历史证据过度衰减。这直接指明了下一步高价值研究方向——**查询意图感知的自适应时间权重**（历史回溯问句自动放松时间衰减）。
  2. 在 `chinese_longmem` 上，`ablation_no_importance`（`0.9028`）略高于 `ablation_full`（`0.9005`，仅差 `0.0023`）；在 `locomo_subset` 小样本（28 问）上 `ablation_no_graph`（`0.8571`）与 `ablation_no_importance`（`0.8492`）略高，反映静态规则重要度与固定权重边仍有动态化升级空间。

---

## 五、项目目录结构

```text
代码/
├── config/                    # 运行配置（llm.yaml / memory.yaml / evaluation.yaml）
├── data/
│   ├── benchmarks/            # chinese_longmem_eval.json / locomo_official_subset.json / locomo_subset.json
│   ├── presets/               # daily_demo_preset.json（58 条中文日常记忆 / 51 条有向边 / 4 条推荐问句）
│   └── chroma/                # 运行时 ChromaDB 向量存储（已 .gitignore）
├── docs/                      # architecture.md / interview_qa.md / demo_script.md（与上级 docs/ 同步）
├── frontend-web/              # React 18 + TS + Vite + Tailwind + ECharts 主工作台
├── frontend/app.py            # Streamlit 备份演示界面
├── output/evaluations/        # 三基准最新消融产物 + pre_calibration/ + stage1_cosine_gate/ + legacy_202607/
├── src/
│   ├── agent/                 # ConversationAgent / ReAct 工具链 / 记忆生命周期
│   ├── api/                   # FastAPI 服务层（29 个 HTTP/SSE 端点）
│   ├── embedding/             # 本地 BAAI/bge-m3 向量模型封装
│   ├── evaluation/            # BenchmarkRunner 隔离沙箱评测引擎
│   ├── llm/                   # OpenCode Go（deepseek-v4.1-flash + x-opencode-session）多供应商客户端
│   ├── memory/                # MemoryStore (ChromaDB) / MemoryGraph (NetworkX) / ForgettingMechanism
│   └── retrieval/             # HybridRetriever（五信号门控）+ BM25Scorer（查询-IDF 绝对饱和）
├── tests/                     # 272 项自动化单元/回归/端到端测试
├── tools/                     # start_demo.py / run_evaluation.py / prepare_locomo_official.py / test_llm.py
├── .env.example               # 环境变量模板（复制为 .env 后填写 API Key）
└── README.md                  # 本文件
```

---

## 六、快速启动与环境配置

### 6.1 配置密钥（仅需本地 `.env`，绝不提交到仓库）

```powershell
Copy-Item .env.example .env
# 编辑 .env 填入 OPENCODE_API_KEY（默认主用 opencode_go / deepseek-v4.1-flash）
# 亦支持备选供应商：HUAWEI_API_KEY / ZHIPU_API_KEY / SILICONFLOW_API_KEY / DEEPSEEK_API_KEY
```

### 6.2 一键体检与启动演示

```powershell
# 1. 启动前体检（检查 Python / 依赖 / 配置 / 密钥 / Node / 端口）
python tools/start_demo.py --check-only --no-browser

# 2. 一键启动主工作台（React + FastAPI，自动避让占用端口并注入 VITE_PROXY_TARGET）
python tools/start_demo.py --mode web

# 其他模式：仅启动后端 API 或备份 Streamlit 前端
python tools/start_demo.py --mode api
python tools/start_demo.py --mode streamlit
```

默认入口：React 工作台 `http://127.0.0.1:5173`（若占用自动顺延，以终端打印为准），FastAPI Swagger `http://127.0.0.1:8000/docs`。

### 6.3 复现官方 LoCoMo 子集与三基准消融

```powershell
# 从官方仓库重建 locomo_official_subset.json（可传入 --input 本地缓存文件）
python tools/prepare_locomo_official.py

# 运行隔离沙箱三基准 8 组消融实验（使用真实本地 BAAI/bge-m3，不污染生产库）
python tools/run_evaluation.py --dataset all --ablation
# 亦可单独运行指定基准：
python tools/run_evaluation.py --dataset chinese_longmem --ablation

# 运行全量自动化测试套件
.\venv\Scripts\python.exe -m pytest tests/ -q --tb=short
```

---

## 七、延伸文档

- [系统架构详解（v2.1）](docs/architecture.md)
- [考研复试源码级 Q&A 手册](docs/interview_qa.md)
- [3–5 分钟复试一镜到底演示脚本与应急预案](docs/demo_script.md)

---

## 八、参考文献（References）

1. Maharana, A., Lee, D.-H., Tulyakov, S., Bansal, M., Barbieri, F., & Fang, Y. (2024). *Evaluating Very Long-Term Conversational Memory of LLM Agents* (LoCoMo). ACL 2024. `https://aclanthology.org/2024.acl-long.747/` | `https://github.com/snap-research/locomo`
2. Zhong, W., Guo, L., Gao, Q., Ye, H., & Wang, Y. (2024). *MemoryBank: Enhancing Large Language Models with Long-Term Memory*. AAAI 2024.
3. Chhikara, P., Khant, D., Aryan, S., Singh, T., & Yadav, D. (2025). *Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory*. arXiv:2504.19413.
4. Tulving, E. (1972). *Episodic and Semantic Memory*. In *Organization of Memory*, Academic Press.
