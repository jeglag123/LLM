# 系统架构设计详解（v2.1）

> 本文档严格对齐 `代码/src/`、`代码/frontend-web/` 与 `代码/output/evaluations/` 当前实现，覆盖前后端分离架构、五信号相关性门控与 BM25 查询-IDF 绝对饱和公式、无损抽屉分组、同题只读对比、演示预设事务加载及 29 个 FastAPI HTTP/SSE 端点清单。

---

## 一、总体分层架构

系统采用**前后端彻底分离 + 沙箱隔离评测**的四层架构：

1. **展示层（`frontend-web/`，主；`frontend/app.py`，备份）**
   - 技术栈：React 18.3、TypeScript 5.9、Vite 5.4、TailwindCSS 3.4、ECharts 6.1（按需引入 + `ResizeObserver` + 主题同步）、`d3-force` 3.0。
   - 五大路由页面：
     - `/`（`ChatPage.tsx`）：对话与检索解释，内置「普通流式对话 / 有无记忆同题对比」双模式；
     - `/memories`（`MemoriesPage.tsx`）：记忆库管理，支持「平铺视图 / 无损相近记忆抽屉分组」切换、三层计数与「日常演示画像」一键载入/重置弹窗；
     - `/diagnostics`（`DiagnosticsPage.tsx`）：五信号检索诊断与权重/消融实时试算；
     - `/graph`（`GraphPage.tsx`）：力导向记忆图谱、拖拽阈值防误触、双击直达 BFS 与「一键示范多跳扩散」；
     - `/dashboard`（`DashboardPage.tsx`）：艾宾浩斯遗忘曲线交互实验室 + 三阶段校准演进与三基准消融看板。
2. **服务接入层（`src/api/`）**
   - `app.py` / `routes.py` / `schemas.py` / `services.py` 暴露 **29 个 `@router.*` HTTP/SSE 端点**。
   - 并发隔离：会话级引用计数 `asyncio.Lock`、全局 `agent.memory_lock`（`RLock`）、写排空门控（`_demo_lock` + `_activity` 条件变量）、`atomic_json` 原子落盘与 `contextlib.aclosing()` 流式清理。
3. **核心记忆与智能体层（`src/`）**
   - **LLM 接入（`src/llm/client.py`）**：默认主用 `opencode_go`（`deepseek-v4.1-flash`，按会话注入稳定 `x-opencode-session` 请求头，支持同步与流式 SSE），可无缝切换 `huawei` / `zhipu` / `siliconflow` / `deepseek` / `ollama`。
   - **向量模型（`src/embedding/`）**：本地 `BAAI/bge-m3`（1024 维稠密向量，支持批量编码与中英文统一表征）。
   - **分层存储（`src/memory/storage.py`）**：参考 Tulving (1972) 分层记忆理论，使用 ChromaDB 三个持久化集合：`episodic`（情景记忆）、`semantic`（语义蒸馏记忆）、`archived`（归档记忆，保留原始逻辑 `layer` 便于 `restore_from_archive()` 精确恢复）。
   - **记忆图谱（`src/memory/graph.py`）**：基于 NetworkX `DiGraph`，维护 4 类有向语义边：`related`、`elaborates`、`causes`、`contradicts`，每个有序对 `(source, target)` 仅保留一条边（更新取最大权重）。
   - **遗忘与生命周期（`src/memory/forgetting.py`、`src/agent/conversation.py`）**：艾宾浩斯双参数衰减、召回强化、自动归档/恢复、矛盾建边、冗余去重与语义蒸馏。
4. **隔离评测层（`src/evaluation/benchmark.py`）**
   - 强制在 `TemporaryDirectory` 临时目录构建独立 ChromaDB + NetworkX + BM25 索引，通过 `SynchronizedEmbedder` 共享只读向量编码，退出时重试释放 Windows SQLite 文件句柄（兼容 `winerror 32/33`），保证零生产库污染。

---

## 二、核心检索算法：两阶段五信号相关性门控与 BM25 绝对饱和校准

### 2.1 五信号定义与冻结权重（`config/memory.yaml`）

| 信号 | 权重 | 性质 | 计算公式与值域 |
|------|------|------|----------------|
| `sim`（语义相似度） | `α = 0.30` | 查询相关证据 | $\max(0, \min(1, \cos(\mathbf{e}_m, \mathbf{e}_q))) \in [0, 1]$ |
| `bm25`（词法匹配） | `ε = 0.20` | 查询相关证据 | 查询总 IDF 参考分绝对饱和归一化 $\in [0, 1)$ |
| `act`（图激活扩散） | `δ = 0.15` | 查询相关证据 | 多源双向 BFS 激活分求和截断 $\in [0, 1]$ |
| `recency`（时间衰减） | `β = 0.20` | 查询无关先验（受门控） | $R = \exp(-\Delta t / (\tau \cdot S_n)) \in [0, 1]$ |
| `imp`（重要性加权） | `γ = 0.15` | 查询无关先验（受门控） | $(I - 1) / 9 \in [0, 1]$ |

### 2.2 一阶段校准：零截断余弦 + 相关性门控（`src/retrieval/hybrid.py`）

- **问题根因**：早期将余弦映射为 $(\cos + 1)/2$，使无关记忆在 BGE-M3 上也集中在 `0.50–0.65` 附近，严重压缩有效分差；同时将 `recency` 与 `imp` 无条件线性相加，导致最新或高重要度但完全无关的记忆挤占 Top-K（校准前 `chinese_longmem` 的 `ablation_no_bm25` MRR 暴跌至 `0.5225`）。
- **校准公式**：

$$g(m, q) = \max\bigl(\{\operatorname{sim}(m,q),\ \operatorname{BM25}_{\text{sat}}(m,q),\ \operatorname{act}(m,q)\} \cap \text{已开启信号}\bigr)$$

（若三项相关证据均被关闭，退化为 $g(m, q) = 1.0$，以支持纯先验消融。）

$$\operatorname{score}(m, q) = \alpha \cdot \operatorname{sim} + \varepsilon \cdot \operatorname{BM25}_{\text{sat}} + \delta \cdot \operatorname{act} + g(m,q) \cdot (\beta \cdot \operatorname{recency} + \gamma \cdot \operatorname{imp})$$

- **可解释性保留**：`RetrievalResult` 的 `score_recency` 与 `score_importance` 始终保留**原始未门控值**供前端透明展示，`final_score` 为门控后综合排序分。

### 2.3 二阶段校准：BM25 查询总 IDF 参考分绝对饱和归一化（`src/retrieval/bm25.py`）

- **问题根因**：一阶段后仍残留第二层瓶颈——查询内最大值归一化 $\text{score} / \max_d(\text{score})$ 会将任意弱命中（例如纯语义改写查询中偶然重合的单个汉字/二元组）强行拉伸为 `1.0`，不仅直接贡献 `ε·1.0`，还会重新撑开相关性门控 $g(m,q)=1.0$，把低相关最新高重要度噪声抬到 Top-1。
- **校准推导**：
  1. 分词器 `_tokenize()`：保留英文/数字词元（含 `._+-` 连接符）、中文去停用词单字及相邻中文 2-gram，并支持增量 `sync_from_entries()`。
  2. 计算查询总 IDF 参考分（对应查询词均匀命中参考强度）：
     $$\operatorname{IDF}(t) = \ln\!\left(\frac{N - \mathrm{df}(t) + 0.5}{\mathrm{df}(t) + 0.5} + 1\right), \qquad Q_{\text{ref}}(q) = \sum_{t \in T(q)} \operatorname{IDF}(t)$$
  3. 绝对饱和映射（默认 `saturation_ratio` $r = 0.5$，代码采用双分支防溢出实现并钳位至严格小于 `1.0`）：
     $$\operatorname{BM25}_{\text{sat}}(m, q) = \frac{s / Q_{\text{ref}}(q)}{s / Q_{\text{ref}}(q) + r} = \frac{s}{s + r \cdot Q_{\text{ref}}(q)}$$
  4. **图种子阶段对齐（`HybridRetriever._select_graph_seeds()`）**：当 $s = Q_{\text{ref}}$ 时，$\operatorname{BM25}_{\text{sat}} = \frac{1}{1+r}$。为避免合理词法种子被误杀，图种子相关性计算使用 `lexical_scale = 1.0 + saturation_ratio`（`= 1.5`）并截断至 `[0, 1]`，使参考满匹配恢复为完整词法证据 `1.0`：
     $$\operatorname{relevance}(m, q) = \frac{w_{\text{sim}}\cdot \operatorname{sim} + w_{\text{bm25}}\cdot \min\bigl(1.0,\ (1+r)\cdot \operatorname{BM25}_{\text{sat}}\bigr)}{w_{\text{sim}} + w_{\text{bm25}}}$$
     选取 `relevance > 0.35` 的 Top-5 节点作为种子输入双向多源 BFS。

### 2.4 两阶段候选召回与多源 BFS 激活扩散

1. **阶段一（双路初筛）**：ChromaDB 向量检索 Top-K ∪ BM25 词法检索 Top-K（保留全量校准分用于种子打分与重排）。
2. **阶段二（多跳图扩展与统一重排）**：调用 `MemoryGraph.bfs_activate_multi()`：
   - 沿有向图出边与入边（双向）扩展，默认 `max_hops=3`、`decay=0.6`；
   - **不计种子自身激活**（避免自放大偏差）；
   - **按种子独立维护 `visited` 集合**（防止成环重复叠加），同一层前沿取 `max`，跨多个种子求和后上限截断为 `1.0`；
   - 仅将 `activation > 0.05` 的活跃关联节点补入候选池（上限 `top_k`），随后用同一五信号门控公式统一重排并返回 `final_k`。

---

## 三、v2.0 新增关键工程机制

### 3.1 无损相近记忆抽屉分组（`GET /api/memories/groups`）

- **设计原则**：不删除用户寒暄或日常打卡，也不物理融合覆盖重复条目，保证原始情景记忆 100% 可溯源；在展示层通过聚类抽屉降低视觉噪音。
- **实现机制（`src/api/routes.py`）**：
  1. 先执行完整筛选与排序（`layer / q / tag / min_importance / sort`），再对全量筛选集执行分组分页；
  2. 归一化文本键 `" ".join(entry.content.split()).lower()` 做 O(1) 精确重复合并；
  3. 非精确重复条目与既有分组代表元计算零截断余弦相似度（`HybridRetriever._semantic_score`），大于等于 `threshold`（默认 `0.85`，范围 `[0.5, 1.0]`）则归入该组；
  4. 输出 `match_type`（`single` / `exact` / `similar`）、`representative`、`members`（全部原始记录）、`count` 与 `max_similarity`。

### 3.2 只读并发同题对比（`POST /api/chat/compare`）

- 通过 `asyncio.gather()` 向同一 LLM 供应商并发发送两条请求：
  - **无记忆基线**：仅含通用系统提示词与当前用户问题；
  - **记忆增强版**：注入五信号检索命中的记忆上下文与当前用户问题。
- 使用独立临时会话 ID（`compare_base_{nonce}` / `compare_mem_{nonce}`），**不创建/写入会话记录，不更新任何记忆的 `recall_count` 或 `last_recalled`**，保证复试演示多次重复点击零副作用。

### 3.3 带事务回滚的演示预设加载器（`src/api/services.py`）

- **预设文件规范（`data/presets/daily_demo_preset.json`）**：经 Pydantic `DemoPreset` / `DemoPresetMemory` 严格校验（**58 条中文日常长期记忆**：活跃情景 42 条、活跃语义 11 条、归档 5 条；**51 条有向边**：`related: 18`、`elaborates: 15`、`causes: 10`、`contradicts: 8`；默认阈值 `0.85` 下无损折叠为 51 组，含 6 组多成员抽屉；4 条推荐问句）。
- **并发与事务保护（`apply_demo()`）**：
  1. 置位 `_demo_waiting = True` 并等待 `_active_writers` 归零，排空在途请求与异步后台写入（`flush_pending_writes()`），全程以 `asyncio.shield()` 防止请求断连导致半成品状态；
  2. 在执行任何破坏性删除前，先完成全部向量批量编码与集合维度校验；
  3. 对 ChromaDB 三集合、NetworkX 图谱、`working_memory.json`、`conversations.json` 做完整快照备份，任一步骤异常立即分批回滚并恢复 BM25 索引；
  4. `mode="append"` 时自动为冲突 ID 重映射 `demo_{uuid}`，同步重写边端点。

### 3.4 图谱交互事件修复（`frontend-web/src/pages/GraphPage.tsx`）

- **根因**：此前在 `pointerdown` 阶段直接对父级 `<svg>` 调用 `setPointerCapture()`，浏览器会将随后松开鼠标触发的 `click` 事件重定向给 `<svg>`，导致真人点击节点无法选中（而自动化 `.click()` 绕过了 `pointerdown`）。
- **修复**：引入位移阈值门控——仅当画布拖拽位移 `> 3px` 或节点拖拽位移 `> 4px` 时才延迟调用 `setPointerCapture()`；单击正常触发节点选中与种子切换，双击直接调用 `POST /api/graph/activate`，并提供 `runDemoMultiHop` 一键示范多跳扩散入口。

### 3.5 三阶段评测演进聚合（`GET /api/evaluation/evolution`）

- 自动聚合 `output/evaluations/` 下三个阶段快照：
  - `pre_calibration/`（基线版：`(cos+1)/2` + 加性无门控）；
  - `stage1_cosine_gate/`（一阶段：零截断余弦 + 相关性门控）；
  - 顶层目录（二阶段：+ BM25 查询-IDF 绝对饱和归一化，含新接入的 `locomo_official`）。
- 输出标准化时间线供 `/dashboard` 直接绘制演进趋势与差值分析。

---

## 四、FastAPI 服务层 29 个 HTTP/SSE 端点总览（`src/api/routes.py`）

| 分类 | 方法 | 路径 | 说明 |
|------|------|------|------|
| 健康检查 | GET | `/api/health` | 模型、记忆三层计数、图谱规模与运行时状态 |
| 会话管理 | GET | `/api/conversations` | 会话列表 |
| 会话管理 | POST | `/api/conversations` | 创建会话 |
| 会话管理 | GET | `/api/conversations/{conv_id}` | 读取会话详情 |
| 会话管理 | DELETE | `/api/conversations/{conv_id}` | 删除会话（支持联动删除关联记忆） |
| 对话与对比 | POST | `/api/chat` | 同步对话（含检索依据与工具调用） |
| 对话与对比 | POST | `/api/chat/stream` | 流式 SSE 对话（`retrieval/reasoning/token/memory_written/done`） |
| 对话与对比 | POST | `/api/chat/compare` | **v2.0** 只读并发有/无记忆同题对比（零副作用） |
| 记忆管理 | GET | `/api/memories` | 分页/筛选查询记忆列表 |
| 记忆管理 | GET | `/api/memories/groups` | **v2.0** 无损精确/相近记忆抽屉分组 |
| 记忆管理 | POST | `/api/memories` | 新增记忆 |
| 记忆管理 | POST | `/api/memories/archive-scan` | 扫描低可提取度记忆并归档 |
| 记忆管理 | POST | `/api/memories/distill` | 情景记忆蒸馏为高层语义记忆 |
| 记忆管理 | PATCH | `/api/memories/{memory_id}` | 更新记忆内容/重要度/标签 |
| 记忆管理 | DELETE | `/api/memories/{memory_id}` | 删除记忆及关联边 |
| 记忆管理 | POST | `/api/memories/{memory_id}/restore` | 将归档记忆恢复至原逻辑层 |
| 检索诊断 | POST | `/api/retrieval/search` | 五信号诊断检索（支持覆盖权重与开关） |
| 记忆图谱 | GET | `/api/graph` | 获取节点、边与图统计指标 |
| 记忆图谱 | POST | `/api/graph/activate` | 真实多源双向 BFS 激活扩散 |
| 记忆图谱 | POST | `/api/graph/rebuild` | 重建图谱关联边 |
| 演示预设 | GET | `/api/demo/presets` | **v2.0** 列出可用演示预设 |
| 演示预设 | POST | `/api/demo/load-preset` | **v2.0** 事务式载入预设（`replace` / `append`） |
| 演示预设 | POST | `/api/demo/reset` | **v2.0** 排空写入并清空演示数据 |
| 遗忘仿真 | GET | `/api/forgetting/simulate` | 实时计算 `n=0,1,3,5` 遗忘曲线 |
| 运行配置 | GET | `/api/config/retrieval` | 读取当前五信号权重与遗忘参数 |
| 运行配置 | PATCH | `/api/config/retrieval` | 热更新进程内存参数（不改写 YAML） |
| 科研评测 | GET | `/api/evaluation/reports` | 读取全部历史/最新评测报告 |
| 科研评测 | GET | `/api/evaluation/evolution` | **v2.0** 读取三阶段检索校准演进汇总 |
| 科研评测 | POST | `/api/evaluation/run` | 在隔离沙箱中异步运行基准评测 |

---

## 五、三基准隔离评测设计

| 基准 | 数据来源与规模 | 语言 | 查询维度 | 特点与科研角色 |
|------|----------------|------|----------|----------------|
| `chinese_longmem` | 自建 90 天中文长程基准（89 记忆 / 42 边 / 72 问） | zh-CN | `semantic(15)`, `temporal(15)`, `importance(12)`, `multi_hop_graph(15)`, `lexical_proper_noun(15)` | 五信号高区分度诊断集，验证中文语义与专有名词/时间/图谱协同 |
| `locomo_official` | Snap Research ACL 2024 `locomo10.json`（`conv-26 & conv-30`，102 真实轮次 / 83 相邻边 / 56 问） | en | `multi_hop(15)`, `temporal(15)`, `open_domain(11)`, `single_hop(15)` | 外部公开权威基准；以官方原对话末场为基准，最早保留证据距今 166.8–184.1 天（子集保留会话自身跨度：`conv-26` 166.3 天、`conv-30` 149.8 天），零标签泄露 |
| `locomo_subset` | 本地 12 会话 LoCoMo 兼容子集（60 记忆 / 36 边 / 28 问） | zh-CN | `single_hop(7)`, `temporal_reasoning(7)`, `multi_hop(7)`, `preference_evolution(7)` | 中文多会话偏好演化与矛盾覆盖验证 |

---

## 六、已知限制与下一步演进方向

1. **查询意图感知的自适应时间权重**：在 `locomo_official`（以官方原对话末场为基准，最早保留证据距今 166.8–184.1 天；子集保留会话自身跨度分别为 `conv-26` 166.3 天与 `conv-30` 149.8 天，且初始 `recall_count=0`）上固定 `τ=14` 天的 `recency` 信号过度衰减了历史证据（`ablation_no_recency` MRR `0.5354` vs `ablation_full` `0.4512`）。未来可在检索前轻量判别“历史回溯型”与“当前状态型”问句，动态调节 `β` 权重。
2. **动态语义重要度评估**：`chinese_longmem` 与 `locomo_subset` 上 `ablation_no_importance` 与 `ablation_full` 表现接近或略优，说明静态写入规则重要度仍有改进空间，可探索基于引用频次与 LLM 信息熵的动态重要度更新。
3. **前端首屏按需拆包**：`frontend-web/vite.config.ts` 已通过 `manualChunks` 完成 `vendor-echarts`、`vendor-d3`、`vendor-react`、`vendor-icons` 拆包（当前实测主包 `dist/assets/index-*.js` 为 `280,188 bytes` / `273.62 KiB`）；后续可进一步在路由层引入 `React.lazy` 按页懒加载以压缩首屏执行成本。
