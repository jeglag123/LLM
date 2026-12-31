"""
模块 I: ReAct 推理循环 — 让 Agent 具备自主工具调用和多步推理能力

基于 ReAct (Reasoning + Acting) 范式：
  Thought: 分析当前状态，决定下一步行动
  Action: 选择一个工具
  Action Input: 工具的输入参数
  Observation: 工具执行结果
  ...（循环直到可以给出最终答案）
  Final Answer: 最终回复

设计原则：
  - 纯文本协议，兼容所有 LLM 供应商
  - 最大循环次数限制，防止无限循环
  - 可选的详细推理追踪（用于前端展示）
"""

from __future__ import annotations

import re
import asyncio
import json
import time
import logging
from dataclasses import dataclass, field
from typing import Optional

from .tools import ToolRegistry, ToolResult

logger = logging.getLogger(__name__)


# ============================================================
# 数据结构
# ============================================================

@dataclass
class ReActStep:
    """ReAct 单步记录"""
    thought: str = ""
    action: str = ""
    action_input: str = ""
    observation: str = ""
    timestamp: float = 0.0


@dataclass
class ReActResult:
    """ReAct 循环完整结果"""
    final_answer: str = ""
    steps: list[ReActStep] = field(default_factory=list)
    total_steps: int = 0
    success: bool = True
    error: str = ""
    tokens_used: int = 0
    latency_ms: float = 0.0


# ============================================================
# ReAct 提示词模板
# ============================================================

REACT_SYSTEM_PROMPT = """你是一个具有长期记忆和工具调用能力的 AI 助手。你可以使用工具来获取信息、执行计算、查询记忆等。

## 工具列表
{tool_descriptions}

## 工作方式
当你需要工具来回答问题时，使用以下格式：

Thought: 分析当前情况，思考需要什么信息来回答用户的问题
Action: 工具名称
Action Input: 工具的输入参数（JSON格式）

当你收到工具的返回结果后，继续分析：

Thought: 分析工具返回的结果，决定下一步
Action: 另一个工具名称（如果需要）
Action Input: 参数

或者如果已经足够回答用户问题：

Thought: 我已经有了足够的信息
Final Answer: 你的最终回答

## 重要规则
1. 一次只调用一个工具
2. 仔细阅读工具返回的结果
3. 如果工具返回错误，尝试其他方法
4. 如果不需要工具，直接给出 Final Answer
5. 始终用中文回答用户"""


# ============================================================
# ReAct 解析器
# ============================================================

class ReActParser:
    """解析 LLM 输出中的 ReAct 格式"""

    # 正则模式
    PATTERN_THOUGHT = re.compile(r"Thought:\s*(.*?)(?=Action:|Final Answer:|$)", re.DOTALL)
    PATTERN_ACTION = re.compile(r"Action:\s*(\w+)")
    PATTERN_ACTION_INPUT = re.compile(r"Action Input:\s*(.*?)(?=Thought:|Action:|Observation:|Final Answer:|$)", re.DOTALL)
    PATTERN_OBSERVATION = re.compile(r"Observation:\s*(.*?)(?=Thought:|Action:|Final Answer:|$)", re.DOTALL)
    PATTERN_FINAL = re.compile(r"Final Answer:\s*(.*)", re.DOTALL)

    @classmethod
    def parse_thought(cls, text: str) -> str:
        """提取 Thought 内容"""
        m = cls.PATTERN_THOUGHT.search(text)
        return m.group(1).strip() if m else ""

    @classmethod
    def parse_action(cls, text: str) -> str:
        """提取 Action 名称"""
        m = cls.PATTERN_ACTION.search(text)
        return m.group(1).strip() if m else ""

    @classmethod
    def parse_action_input(cls, text: str) -> str:
        """提取 Action Input 参数"""
        m = cls.PATTERN_ACTION_INPUT.search(text)
        if m:
            return m.group(1).strip().strip('"').strip("'")
        return ""

    @classmethod
    def parse_final_answer(cls, text: str) -> str:
        """提取 Final Answer"""
        m = cls.PATTERN_FINAL.search(text)
        return m.group(1).strip() if m else ""

    @classmethod
    def has_final_answer(cls, text: str) -> bool:
        """检查是否包含 Final Answer"""
        return bool(cls.PATTERN_FINAL.search(text))

    @classmethod
    def has_action(cls, text: str) -> bool:
        """检查是否包含 Action"""
        return bool(cls.PATTERN_ACTION.search(text))


# ============================================================
# ReAct 循环引擎
# ============================================================

class ReActEngine:
    """
    ReAct 推理循环引擎

    用法:
        engine = ReActEngine(llm_client, tool_registry)
        result = await engine.run("计算 2+3*4 等于多少")
        print(result.final_answer)
    """

    def __init__(
        self,
        llm_client=None,
        tool_registry: Optional[ToolRegistry] = None,
        max_steps: int = 6,
        max_tokens_per_step: int = 1024,
    ):
        self._llm = llm_client
        self._tools = tool_registry or ToolRegistry()
        self.max_steps = max_steps
        self.max_tokens_per_step = max_tokens_per_step

    def bind_llm(self, llm_client):
        """绑定 LLM 客户端"""
        self._llm = llm_client

    def bind_tools(self, tool_registry: ToolRegistry):
        """绑定工具注册中心"""
        self._tools = tool_registry

    async def run(
        self,
        user_message: str,
        system_prompt_extra: str = "",
        memory_context: str = "",
        conversation_history: list[dict] = None,
        session_id: str | None = None,
    ) -> ReActResult:
        """
        运行 ReAct 推理循环

        Args:
            user_message: 用户消息
            system_prompt_extra: 额外的系统提示（如对话历史摘要）
            memory_context: 记忆上下文（来自检索）
            conversation_history: 最近对话历史

        Returns:
            ReActResult 包含最终答案和推理步骤
        """
        start = time.monotonic()
        result = ReActResult()
        total_tokens = 0

        if self._llm is None:
            return ReActResult(
                final_answer="抱歉，LLM 客户端未初始化。",
                success=False,
                error="LLM 未初始化",
            )

        # 构建系统提示词
        system_prompt = self._build_system_prompt(memory_context)

        # 准备消息列表
        messages = [{"role": "system", "content": system_prompt}]

        # 添加对话历史
        if conversation_history:
            for msg in conversation_history[-6:]:  # 最近 6 轮
                messages.append(msg)

        # 添加用户消息
        user_content = user_message
        if system_prompt_extra:
            user_content = f"{system_prompt_extra}\n\n{user_message}"
        messages.append({"role": "user", "content": user_content})

        # ReAct 循环
        for step_idx in range(self.max_steps):
            step = ReActStep(timestamp=time.monotonic())

            # 调用 LLM
            try:
                resp = await self._llm.chat(
                    messages,
                    max_tokens=self.max_tokens_per_step,
                    temperature=0.3,
                    **({"session_id": session_id} if session_id else {}),
                )
                response_text = resp.text.strip()
                total_tokens += resp.total_tokens
            except Exception as e:
                logger.error("ReAct 步骤 %s 调用失败 (%s)", step_idx, type(e).__name__)
                result.final_answer = "推理调用失败"
                result.success = False
                result.error = "react_request_failed"
                break

            # 解析响应
            step.thought = ReActParser.parse_thought(response_text)
            action = ReActParser.parse_action(response_text)
            action_input = ReActParser.parse_action_input(response_text)

            step.action = action
            step.action_input = action_input

            logger.info(
                f"ReAct 步骤 {step_idx}: thought='{step.thought[:50]}', "
                f"action={action}, input='{action_input[:50]}'"
            )

            # 检查是否有 Final Answer
            if ReActParser.has_final_answer(response_text):
                final = ReActParser.parse_final_answer(response_text)
                if final:
                    step.observation = "推理完成，准备给出最终答案"
                    result.final_answer = final
                    result.steps.append(step)
                    result.total_steps = step_idx + 1
                    break

            # 检查是否有 Action
            if not action:
                # 没有 Final Answer 也没有 Action → 直接用 LLM 回复
                result.final_answer = response_text
                result.steps.append(step)
                result.total_steps = step_idx + 1
                break

            # 执行工具
            tool_result = await asyncio.to_thread(self._execute_tool, action, action_input)
            observation = tool_result.output if tool_result.success else f"错误: {tool_result.error}"
            step.observation = observation

            logger.info(f"ReAct 工具结果: {action} → {observation[:100]}")

            # 将 ReAct 步骤加入消息历史
            messages.append({"role": "assistant", "content": response_text})
            messages.append({"role": "user", "content": f"Observation: {observation}"})

            result.steps.append(step)

        else:
            # 达到最大步数
            result.final_answer = "我已经分析了多个方面，但可能需要更多信息才能完整回答你的问题。请告诉我更多细节。"
            result.success = True

        result.tokens_used = total_tokens
        result.latency_ms = (time.monotonic() - start) * 1000

        return result

    def _execute_tool(self, action: str, action_input: str) -> ToolResult:
        """执行工具调用"""
        tool = self._tools.get(action)
        if tool is None:
            return ToolResult(success=False, error=f"未知工具: {action}")

        try:
            # 尝试解析 JSON 输入
            if action_input.startswith("{"):
                params = json.loads(action_input)
            else:
                # 简单参数：尝试按工具名推断
                params = self._infer_params(action, action_input)

            return tool.execute(**params)
        except json.JSONDecodeError:
            # JSON 解析失败，作为纯文本参数
            return tool.execute(action_input)
        except Exception as e:
            return ToolResult(success=False, error=f"工具执行异常: {e}")

    def _infer_params(self, action: str, text: str) -> dict:
        """根据工具名推断参数格式"""
        param_map = {
            "calculator": {"expression": text},
            "web_search": {"query": text},
            "get_weather": {"city": text},
            "query_memory": {"query": text},
            "set_reminder": {"text": text},
        }
        return param_map.get(action, {"text": text})

    def _build_system_prompt(self, memory_context: str = "") -> str:
        """构建 ReAct 系统提示词"""
        tool_descriptions = self._format_tool_descriptions()

        prompt = REACT_SYSTEM_PROMPT.format(tool_descriptions=tool_descriptions)

        if memory_context:
            prompt += f"\n\n## 你的长期记忆\n以下是你之前对话中积累的记忆信息：\n{memory_context}"

        return prompt

    def _format_tool_descriptions(self) -> str:
        """格式化工具描述"""
        lines = []
        for schema in self._tools.list_tools():
            name = schema.get("name", "?")
            desc = schema.get("description", "")
            params = schema.get("parameters", {})
            param_str = ", ".join(f"{k}: {v}" for k, v in params.items())
            if param_str:
                lines.append(f"  - {name}: {desc} 参数: {param_str}")
            else:
                lines.append(f"  - {name}: {desc}")

        if not lines:
            return "  (暂无可用工具)"

        return "\n".join(lines)

    def format_trace(self, result: ReActResult) -> str:
        """格式化推理过程追踪（用于前端展示）"""
        if not result.steps:
            return "无推理过程"

        lines = []
        for i, step in enumerate(result.steps):
            if step.thought:
                lines.append(f"💭 **步骤 {i+1} - 思考**")
                lines.append(f"> {step.thought}")
            if step.action:
                lines.append(f"🔧 **工具调用**: `{step.action}`")
                if step.action_input:
                    lines.append(f"📥 **输入**: `{step.action_input}`")
            if step.observation and step.observation != "推理完成，准备给出最终答案":
                lines.append(f"📊 **观察结果**: {step.observation[:200]}")
            lines.append("")

        if result.final_answer:
            lines.append(f"✅ **最终回答**: {result.final_answer}")

        lines.append(f"\n⏱️ 推理步骤: {result.total_steps} 步 | "
                     f"Token: {result.tokens_used} | "
                     f"延迟: {result.latency_ms:.0f}ms")

        return "\n".join(lines)
