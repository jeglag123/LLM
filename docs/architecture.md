# 系统架构设计文档

> 版本: **v2.0** | 更新日期: 2026-12-31

---

## 1. 设计哲学与论文溯源

### 1.1 核心设计原则

| 原则 | 描述 | 代码落点 |
|------|------|---------|
| **认知驱动** | 三层分类、艾宾浩斯遗忘与激活扩散均有认知科学理论依据 | `src/memory/storage.py`、`forgetting.py`、`graph.py` |
| **相关性优先门控** | 查询无关先验（时间/重要性）必须由查询相关证据门控，避免劫持排序 | `src/retrieval/hybrid.py` `_compute_scores()` |
| **归档不物理删除** | 默认软归档并支持恢复，仅在显式请求 `hard=true` 时物理删除 | `src/agent/conversation.py`、`src/api/routes.py` |
| **并发安全与非阻塞** | 回复可异步写入后台；会话级 `asyncio.Lock` 与全局 `RLock` 防竞态 | `src/api/services.py`、`src/agent/conversation.py` |
| **可消融与隔离评测** | 五信号独立开关 + 临时沙箱评测，严禁污染生产数据 | `src/retrieval/hybrid.py`、`src/api/services.py`、`tools/run_evaluation.py` |

### 1.2 与经典论文及开源方案的关系

```text
MemGPT (2023)         MemoryBank (2023)      A-MEM (2024) + Mem0 (2025)
    │                      │                        │
    ├─ 三层记忆与预算控制   ├─ R/S 双参数遗忘曲线    ├─ 语义 + 时间多信号检索
    │  └─ working/episodic │  └─ exp(-Δt/(τ·S))     │  └─ 扩展为五信号相关性门控
    │     /semantic        ├─ 召回强化（间隔效应）   │     （+BM25+重要性+图激活）
    └─ 可归档历史层        └─ 低 R 归档与恢复       ├─ NetworkX 双向多源 BFS 扩散
                                                    └─ 冗余检测 (0.92) / 矛盾建边
```

---

## 2. 前后端分离整体架构

```text
React 18 + TypeScript + Vite 工作台 (frontend-web/)
  ├── 对话与检索解释 (/)           — SSE 流式对话 + 五信号拆解
  ├── 记忆库管理 (/memories)       — 分层筛选 / CRUD / 归档恢复 / 蒸馏
  ├── 五信号检索诊断 (/diagnostics) — 权重调节 + 消融开关 + 分项对比
  ├── 记忆图谱 (/graph)            — d3-force 拓扑 + 多源 BFS 扩散
  └── 遗忘与评测看板 (/dashboard)   — ECharts 遗忘仿真 + 双基准消融报告
  （备用前端：frontend/app.py Streamlit）
          │
          │ HTTP / SSE (/api/*)，由 Vite proxy 转发（start_demo.py 自动注入 VITE_PROXY_TARGET）
          ▼
FastAPI 应用工厂 (src/api/app.py, version="0.2.0")
  ├── 统一错误信封 {"error": {"code", "message"}} 与 CORS 白名单
  ├── lifespan 管理 write flush、评测任务收尾与 ChromaDB 客户端关闭
  ├── routes.py（23 个 HTTP 端点）
  └── services.py（Services：per-session _Gate 锁、隔离临时沙箱评测）
          │
          ▼
核心子系统 (src/)
  ├── agent/      ConversationAgent · ReActAgent · Tools · SessionStore（atomic_json）
  ├── retrieval/  HybridRetriever（五信号门控两阶段检索） · BM25Scorer（中英双语）
  ├── memory/     MemoryStore（ChromaDB） · MemoryGraph（NetworkX） · ForgettingMechanism · ImportanceScorer
  ├── embedding/  EmbeddingModel（本地 BAAI/bge-m3，1024 维）
  ├── llm/        LLMClient（默认 opencode_go + x-opencode-session，多供应商可插拔）
  └── evaluation/ BenchmarkRunner（隔离沙箱 + 8 组消融） · LLMJudge
```

---

## 3. 分层记忆架构与完整生命周期

### 3.1 三层记忆模型 + 软归档

| 层级 | 内容 | 存储方式 | 生命周期 |
|------|------|---------|---------|
| **工作记忆（Working）** | 最近 `working_memory_max_turns=10` 轮对话（预算 `4000 tokens`） | 内存 + `SessionStore`（`data/conversations.json`） | 单会话窗口 |
| **情景记忆（Episodic）** | 具体事件与对话片段 | ChromaDB `episodic` 集合（`status="active"`） | 长期，受艾宾浩斯遗忘衰减 |
| **语义记忆（Semantic）** | 蒸馏出的稳定事实、偏好与身份 | ChromaDB `semantic` 集合（`status="active"`） | 持久保留 |
| **归档视图（Archived）** | 低可提取度或软删除的历史记录 | ChromaDB 归档状态（不物理删除） | 可通过 `/restore` 恢复 |

### 3.2 完整记忆生命周期闭环

1. **写入与自动建链**：新记忆经 `ImportanceScorer`（规则默认 + 可选 LLM 打分）与 `BGE-M3` 向量化写入 `episodic`；开启 `auto_link_on_store` 时与相似度 `> 0.75` 的旧记忆自动建立 `related` 边（每节点上限 `max_links_per_node=8`）。
2. **矛盾检测与建边**：写入时调用 `ForgettingMechanism.detect_contradiction()`（基于否定词对如 `"不喜欢"/"喜欢"`、`"不是"/"是"` 等零成本模式匹配）对比相近记忆，命中时在图谱中自动添加 `EDGE_CONTRADICTS`（`contradicts`）有向边。
3. **冗余去重检测**：调用 `ForgettingMechanism.compute_redundancy()` 计算与已有向量的余弦相似度，超过阈值 `0.92` 时记录重复记忆 ID 供响应/前端提示。
4. **召回强化（间隔效应）**：记忆在对话检索中被命中时递增 `recall_count`，稳定性按只增不减原则更新：
   $$S_n = \max\bigl(S_{\text{cur}},\ S_0 \cdot (1 + \alpha_{\text{boost}} \cdot n)\bigr),\quad \alpha_{\text{boost}} = 0.3$$
5. **遗忘衰减与软归档扫描**：
   $$R(t) = \exp\left(-\frac{\Delta t}{\tau \cdot S}\right),\quad \tau = 14\text{ 天}$$
   执行 `/api/memories/archive-scan` 时，将 $R(t) < \theta_{\text{archive}}$（默认 `0.1`）的活跃情景记忆移入归档状态；也可通过 `/api/memories/{id}/restore` 一键恢复至原逻辑层。
6. **语义蒸馏（Episodic → Semantic）**：`/api/memories/distill` 筛选年龄 $\ge 30$ 天（`min_age_days`）且簇规模 $\ge 5$（`cluster_min_size`）的活跃情景记忆，调用 LLM 输出结构化 JSON 事实，以 `importance=7.0`、`tags=[..., "distilled"]` 写入语义记忆层。
7. **检索质量反思（Reflexion）**：`reflect_on_retrieval()` 支持调用 LLM 对检索覆盖率打分（0–1），输出改进建议与遗漏方面。

---

## 4. 五信号相关性门控混合检索（核心算法）

### 4.1 校准推导：为什么需要零截断余弦与相关性门控？

早期实现存在两项尺度压缩问题：
- 余弦相似度采用 `(cos + 1) / 2` 线性映射，将语义无关甚至正交的记忆（`cos ≈ 0`）压缩到 `0.5` 以上；
- 查询无关先验（`recency` 与 `imp`）直接相加，当旧记忆刚好无相关但新近且高重要度时，先验总和足以压过真正相关但较早的记忆，导致Top-K被劫持。

**v2.0 校准方案**（保持 `0.30/0.20/0.15/0.15/0.20` 冻结权重不变）：

1. **语义零截断**：
   $$\text{sim}(m, q) = \max\bigl(0,\ \min(1,\ \cos(\mathbf{e}_m, \mathbf{e}_q))\bigr)$$
   异常或零范数向量安全返回 `0.0`。
2. **相关性门控系数**：
   $$g(m, q) = \begin{cases} \max\bigl(\{\text{sim}(m,q),\ \text{bm25}(m,q),\ \text{act}(m,q)\} \cap \text{已开启信号}\bigr), & \text{至少一项开启} \\ 1.0, & \text{全部关闭（纯先验消融）} \end{cases}$$
3. **综合评分**：
   $$\text{score}(m, q) = \alpha \cdot \text{sim}(m, q) + \varepsilon \cdot \text{bm25}(m, q) + \delta \cdot \text{act}(m, q) + g(m, q) \cdot \bigl(\beta \cdot \text{recency}(m) + \gamma \cdot \text{imp}(m)\bigr)$$

当某条记忆在语义、词法与图扩散三项相关证据上都接近 0 时，$g(m,q) \approx 0$，其时间与重要性先验被同步压制；而在前端诊断与 `RetrievalResult` 中仍保留原始未门控的 `score_recency` 与 `score_importance`，保证解释透明度。

### 4.2 两阶段双路召回 + 双向多源 BFS 激活扩散

```text
查询 q
  ├─ Stage 1: 双路初筛
  │    ├─ Vector: ChromaDB.search(q_vec, n_results=top_k, status="active")
  │    └─ BM25:   BM25Scorer.sync_from_entries() → 中英双语倒排打分（全量 max 归一化）
  │               英文完整词元 + 中文单字（去停用词）+ 中文相邻 2-gram，补入 Top-K 活跃文档
  │
  ├─ Seed 选择: _select_graph_seeds()
  │    └─ 在已开启的 {sim, bm25} 权重下计算归一化相关度 > 0.35，取前 5 个种子
  │
  ├─ Stage 2: 双向多源 BFS 扩散（MemoryGraph.bfs_activate_multi）
  │    ├─ max_hops = 3, decay = 0.6，同时遍历出边（succ）与入边（pred）
  │    ├─ 仅扩散 hop ≥ 1 邻居（不计种子自身激活）
  │    ├─ 每个种子独立维护 visited 集合与分层 frontier：
  │    │    • 成环不会让同一种子重复叠加激活
  │    │    • 同跳多条并行路径/竞争边保留 max 贡献
  │    ├─ 不同种子的贡献累加后截断至 [0, 1]
  │    └─ 补入激活值 > 0.05 且尚未进入候选池的活跃记忆（上限 top_k）
  │
  └─ 统一重排: 对候选池内全部记忆执行五信号相关性门控评分 → 按 (-final_score, memory_id) 截断 final_k
```

### 4.3 校准前后真实 BGE-M3 消融与误差分析

评测使用本地 `BAAI/bge-m3`（完全隔离沙箱、冻结权重 `0.30/0.20/0.15/0.15/0.20`），数据来源 `output/evaluations/`：

- **`chinese_longmem`（72 问，5 维度）**：
  - `ablation_full`：R@5 `0.9167 → 0.9722 (+0.0555)`，R@10 `0.9306 → 0.9861 (+0.0555)`，MRR `0.7622 → 0.7771 (+0.0149)`，NDCG@5 `0.8005 → 0.8252 (+0.0247)`；`semantic` 维度 MRR `0.4917 → 0.6300 (+0.1383)`，`multi_hop_graph` R@5 `0.9333 → 1.0000`。
  - `ablation_no_bm25`：R@1 `0.3611 → 0.7917 (+0.4306)`，R@5 `0.7639 → 1.0000`，MRR `0.5225 → 0.8889 (+0.3664)`（全面超过纯向量基线 `0.8519`）。
- **`locomo_subset`（28 问，跨 12 会话，LoCoMo 兼容本地结构化子集）**：
  - `ablation_full`：R@1 `0.6607`，R@5 `0.9643`，R@10 `0.9821`，MRR `0.8095 → 0.7982`，`single_hop` 升至 `1.0000`；领先纯向量基线 MRR `+0.0482`、R@1 `+0.1071`，领先纯 BM25 基线 MRR `+0.0690`、R@1 `+0.0893`。
  - `ablation_no_bm25`：R@1 `0.3393 → 0.5536 (+0.2143)`，MRR `0.5292 → 0.7444 (+0.2152)`。
  - 静态规则重要性局限：`ablation_no_importance` 在 `locomo_subset` 上 MRR 为 `0.8065`，略高于 `ablation_full`（`0.7982`）。

**核心科学归因（两层机制）**：
1. 第一层“余弦线性映射 + 无门控先验”的尺度压缩已被零截断与相关性门控根治；
2. 第二层暴露出 **`BM25Scorer` 查询内 `max_score` 归一化缺陷**：当查询不含强词法命中时，弱相关文档的 BM25 分数仍会被归一化至 `1.0`，从而重新打开门控 $g(m,q)$ 并放大先验噪声，导致 `chinese_longmem` 上 `ablation_full` 落后于 `ablation_no_bm25`。后续改进将优先把查询内 max 归一化替换为语料级饱和映射，并升级上下文感知重要性打分。

---

## 5. FastAPI 23 端点总览与并发/流式设计

路由前缀统一为 `/api`（详见 `src/api/routes.py`）：

| 分组 | 方法与路径 | 说明 |
|------|-----------|------|
| 健康检查 | `GET /health` | 返回当前供应商、模型、各层计数、图谱与 BM25 统计（不发起推理） |
| 会话管理 | `GET /conversations` · `POST /conversations` · `GET /conversations/{conv_id}` · `DELETE /conversations/{conv_id}` | 会话元数据与消息持久化；删除前等待后台写入完成，可选级联删除所属记忆 |
| 对话推理 | `POST /chat` · `POST /chat/stream` | 同步或 SSE 流式回复；`X-Conversation-ID` 响应头回传会话 ID |
| 记忆管理 | `GET /memories` · `POST /memories` · `PATCH /memories/{memory_id}` · `DELETE /memories/{memory_id}` | 筛选/排序/分页、新建/编辑、默认软归档（`hard=true` 物理删除） |
| 生命周期 | `POST /memories/archive-scan` · `POST /memories/distill` · `POST /memories/{memory_id}/restore` | 低 R 归档扫描、语义蒸馏、归档恢复 |
| 检索诊断 | `POST /retrieval/search` | 使用请求级 BM25 副本与临时权重/消融开关评分，不污染全局运行态 |
| 图谱操作 | `GET /graph` · `POST /graph/activate` · `POST /graph/rebuild` | 返回真实节点与边、只读多源 BFS 传播仿真、从存储重建并持久化图谱 |
| 遗忘与配置 | `GET /forgetting/simulate` · `GET /config/retrieval` · `PATCH /config/retrieval` | 隔离遗忘曲线仿真；读写内存态权重与遗忘参数（不改写 YAML） |
| 科研评测 | `GET /evaluation/reports` · `POST /evaluation/run` | 读取本地 JSON/Markdown 报告；在独立沙箱中触发评测与消融 |

### 关键工程机制

- **OpenCode Go 稳定会话头**：`src/llm/client.py` 对 `require_session_header: true` 或 `opencode.ai` 域名自动注入按会话稳定的 `x-opencode-session` 请求头（`ses_` 前缀）。
- **SSE 事件契约与断连保护**：`/chat/stream` 依次发出 `retrieval` → `reasoning`/`token`（或 `trace`/`token`）→ `memory_written` → `done`（失败发出 `error`）；使用 `contextlib.aclosing()` 在客户端断连时立即关闭底层生成器并释放锁，且仅在完整回复生成后写入 `SessionStore`。
- **双层并发保护**：`Services.conversation(session_id)` 使用引用计数式 per-session `asyncio.Lock`（`_Gate`），串行化同会话的对话与删除而不阻塞其他会话；底层共享存储、图谱与 BM25 通过 `agent.memory_lock`（`RLock`）保护，会话与提醒 JSON 使用 `atomic_json` 原子写盘。
- **隔离评测沙箱**：`Services._evaluate()` 与 `tools/run_evaluation.py` 均使用 `TemporaryDirectory` 建立独立 ChromaDB 与 `MemoryGraph`，`SynchronizedEmbedder` 仅共享只读 `encode()` 计算；收尾阶段执行 `gc.collect()` 与 Windows `winerror 32/33` 文件句柄重试清理；API 层用 `asyncio.shield()` 保护评测任务在断连后仍能安全完成并释放目录。

---

## 6. 配置体系（`config/`）

| 文件 | 关键配置项 | 默认值 |
|------|-----------|-------|
| `config/llm.yaml` | `active` / `model` / `require_session_header` | `opencode_go` / `deepseek-v4.1-flash` / `true`（备选 `huawei`、`zhipu`、`siliconflow`、`deepseek`、`ollama`） |
| `config/memory.yaml` | `weights`（`alpha`/`beta`/`gamma`/`delta`/`epsilon`） | `0.30 / 0.20 / 0.15 / 0.15 / 0.20` |
| `config/memory.yaml` | `top_k` / `final_k` / `graph_bfs_max_hops` / `graph_activation_decay` | `10` / `5` / `3` / `0.6` |
| `config/memory.yaml` | `tau_days` / `recall_boost_factor` / `archive_threshold` | `14` / `0.3` / `0.1` |
| `config/memory.yaml` | `link_similarity_threshold` / `max_links_per_node` | `0.75` / `8` |
| `config/memory.yaml` | `min_age_days` / `cluster_min_size` | `30` / `5` |
| `config/evaluation.yaml` | 数据集路径与报告输出目录 | `data/benchmarks/` → `output/evaluations/` |
