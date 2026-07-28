#!/usr/bin/env python
"""
脚本 1: LLM 连通性测试

用途：
  - 验证华为云 API Key 配置是否正确
  - 测试 LLM 客户端是否能正常调用
  - 输出模型名称、响应延迟、token 用量等关键信息

运行方式：
    python scripts/test_llm.py
"""

import sys
import os
from pathlib import Path

# 修复 Windows SSL 证书问题
os.environ.setdefault("CURL_CA_BUNDLE", "")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# 修复 Windows 控制台编码
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


#!/usr/bin/env python
"""
🔌 LLM 连通性 + 记忆系统集成测试

用途：
  - 验证华为云 API Key 和 LLM 配置
  - 测试 BGE-M3 嵌入模型加载和推理
  - 测试记忆写入、召回、检索功能
  - 验证五信号混合检索权重配置

运行方式：
    python scripts/test_llm.py
"""

import sys
import os
from pathlib import Path

# 修复 Windows SSL 证书问题
os.environ.setdefault("CURL_CA_BUNDLE", "")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# 修复 Windows 控制台编码
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PASS = 0
FAIL = 0


def test(name: str, condition: bool, detail: str = ""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  ✅ {name}")
    else:
        FAIL += 1
        print(f"  ❌ {name}: {detail}")


def check_env():
    """检查环境配置"""
    print("\n[1/7] 检查环境配置...")
    print("-" * 40)

    env_file = PROJECT_ROOT / ".env"
    test(" .env 文件存在", env_file.exists(), f"路径={env_file}")

    from dotenv import load_dotenv
    load_dotenv(env_file)
    api_key = os.getenv("HUAWEI_API_KEY", "")
    test(" API Key 已配置", len(api_key) > 20, f"长度={len(api_key)}")

    import yaml
    with open(PROJECT_ROOT / "configs" / "llm.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    provider = cfg.get("active", "")
    provider_cfg = cfg.get("providers", {}).get(provider, {})
    test(" 供应商配置正确", provider == "huawei", f"当前={provider}")
    test(" 使用 Anthropic 协议", provider_cfg.get("protocol") == "anthropic")
    test(" 模型名已配置", bool(provider_cfg.get("model")), f"模型={provider_cfg.get('model')}")


def check_dependencies():
    """检查核心依赖"""
    print("\n[2/7] 检查核心依赖...")
    print("-" * 40)

    required = {
        "chromadb": "chromadb",
        "networkx": "networkx",
        "httpx": "httpx",
        "yaml": "PyYAML",
        "dotenv": "python-dotenv",
        "streamlit": "streamlit",
        "sentence_transformers": "sentence-transformers",
        "numpy": "numpy",
    }
    for module, pkg in required.items():
        try:
            __import__(module)
            test(f" {pkg} 已安装", True)
        except ImportError:
            test(f" {pkg} 未安装", False)


def test_llm_connectivity():
    """测试 LLM 连通性"""
    print("\n[3/7] LLM 连通性测试...")
    print("-" * 40)

    from src.llm.client import LLMClient

    client = LLMClient()
    result = client.test_connection()
    test(" API 连通性", result.success, f"延迟={result.latency_ms:.0f}ms, 错误={result.error}")
    if result.success:
        test(" 响应包含'连接成功'", "连接成功" in result.response, f"响应={result.response}")


def test_embedding_model():
    """测试嵌入模型"""
    print("\n[4/7] 嵌入模型测试...")
    print("-" * 40)

    try:
        from src.embedding.model import EmbeddingModel
        embedder = EmbeddingModel()
        test(" EmbeddingModel 实例创建成功", True)

        import time
        start = time.monotonic()
        vec = embedder.encode("我想考上211大学的研究生")
        latency = (time.monotonic() - start) * 1000
        test(" 单条编码成功", True, f"维度={vec.shape}, 延迟={latency:.0f}ms")

        # 批量编码
        texts = ["考研目标", "编程偏好", "学习计划", "今天天气不错"]
        vecs = embedder.encode(texts)
        test(" 批量编码成功", vecs.shape[0] == len(texts), f"形状={vecs.shape}")

        # 相似度计算
        vec_a = embedder.encode("我想考上211大学的研究生")
        vec_b = embedder.encode("考研目标院校是什么")
        vec_c = embedder.encode("今天天气真好")
        sim_ab = embedder.similarity(vec_a, vec_b)
        sim_ac = embedder.similarity(vec_a, vec_c)
        test(" 相似度计算正常", sim_ab > sim_ac, f"相关={sim_ab:.4f}, 不相关={sim_ac:.4f}")

        # 缓存统计
        stats = embedder.cache_stats
        test(" 缓存功能正常", stats["size"] > 0, f"缓存={stats['size']}条")

    except Exception as e:
        test(" 嵌入模型测试失败", False, str(e))


def test_memory_system():
    """测试记忆系统（写入 + 召回 + 检索）"""
    print("\n[5/7] 记忆系统测试...")
    print("-" * 40)

    import asyncio

    async def _test():
        from src.agent.conversation import ConversationAgent
        agent = ConversationAgent()

        # 写入测试
        r1 = await agent.turn("我叫小明，在准备2027年考研，目标是211大学")
        test(" 第一轮对话无错误", not r1.error, f"error={r1.error}")
        test(" 记忆已写入", len(r1.written_memory_ids) > 0, f"ids={r1.written_memory_ids}")
        test(" LLM 有回复", len(r1.response) > 10, f"回复={r1.response[:50]}")
        test(" Token 用量正常", r1.tokens_used > 0, f"tokens={r1.tokens_used}")

        # 召回测试
        r2 = await agent.turn("我叫什么名字？我的目标是什么？")
        test(" 第二轮对话无错误", not r2.error, f"error={r2.error}")
        test(" 记忆被成功召回", len(r2.retrieved_memories) > 0, f"召回{len(r2.retrieved_memories)}条")
        test(" 回复包含名字", "小明" in r2.response, f"回复={r2.response[:60]}")

        # 统计测试
        stats = agent.get_memory_stats()
        test(" 记忆统计正常", stats["store_counts"].get("episodic", 0) >= 2,
             f"episodic={stats['store_counts'].get('episodic', 0)}")

        return agent

    asyncio.run(_test())


def test_hybrid_retrieval():
    """测试混合检索功能"""
    print("\n[6/7] 混合检索测试...")
    print("-" * 40)

    import asyncio

    async def _test():
        from src.agent.conversation import ConversationAgent
        agent = ConversationAgent()

        # 写入一些测试记忆
        await agent.turn("我想考计算机专业的研究生")
        await agent.turn("我英语基础不太好，需要重点复习")

        retriever = agent._get_retriever()
        results = retriever.retrieve("考研目标", final_k=5)

        test(" 检索返回结果", len(results) > 0, f"返回{len(results)}条")
        if results:
            r = results[0]
            test(" 综合得分在 [0,1]", 0 <= r.final_score <= 1, f"score={r.final_score:.3f}")
            test(" 语义相似度 >= 0", r.score_sim >= 0, f"sim={r.score_sim:.3f}")

            # 权重验证
            w = retriever.alpha + retriever.beta + retriever.gamma + retriever.delta + retriever.epsilon
            test(" 五信号权重和 ≈ 1.0", abs(w - 1.0) < 0.01, f"sum={w:.2f}")

    asyncio.run(_test())


def test_code_integrity():
    """检查代码完整性"""
    print("\n[7/7] 代码完整性检查...")
    print("-" * 40)

    files = [
        "start.py", "demo/app.py", "demo/neural_graph.html",
        "configs/llm.yaml", "configs/memory.yaml", "configs/evaluation.yaml",
        "src/llm/client.py", "src/agent/conversation.py",
        "src/memory/storage.py", "src/memory/graph.py", "src/memory/importance.py", "src/memory/forgetting.py",
        "src/retrieval/hybrid.py", "src/retrieval/bm25.py",
        "src/embedding/model.py",
        "src/evaluation/benchmark.py", "src/evaluation/judge.py",
        "scripts/test_llm.py", "scripts/run_evaluation.py",
        "tests/test_all.py",
    ]
    for f in files:
        fp = PROJECT_ROOT / f
        test(f" 文件存在: {f}", fp.exists(), f"路径={fp}")

    # 语法检查
    import py_compile
    py_files = ["start.py", "demo/app.py", "src/llm/client.py", "src/agent/conversation.py",
                "src/memory/storage.py", "src/memory/graph.py", "src/memory/importance.py",
                "src/memory/forgetting.py", "src/retrieval/hybrid.py", "src/retrieval/bm25.py",
                "src/embedding/model.py", "src/evaluation/benchmark.py", "src/evaluation/judge.py"]
    for f in py_files:
        try:
            py_compile.compile(str(PROJECT_ROOT / f), doraise=True)
            test(f" 语法正确: {f}", True)
        except py_compile.PyCompileError as e:
            test(f" 语法错误: {f}", False, str(e))


def main():
    global PASS, FAIL
    PASS = 0
    FAIL = 0

    print("=" * 60)
    print("🧪 Agent Memory System — 集成测试")
    print("=" * 60)

    check_env()
    check_dependencies()
    test_llm_connectivity()
    test_embedding_model()
    test_memory_system()
    test_hybrid_retrieval()
    test_code_integrity()

    # 总结
    print("\n" + "=" * 60)
    total = PASS + FAIL
    print(f"📊 测试总结: {PASS}/{total} 通过, {FAIL}/{total} 失败")
    if FAIL == 0:
        print("🎉 全部测试通过！")
    else:
        print(f"⚠️ 有 {FAIL} 个测试失败，请检查")
    print("=" * 60)

    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
