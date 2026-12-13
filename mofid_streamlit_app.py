"""Minimal Streamlit UI for the local Mofid investment assistant.

Place this file at: <PROJECT_DIR>/dashboard/app.py
Run from the project root with:
    python -m streamlit run dashboard/app.py

Conversation state is held in Streamlit session memory only. Nothing is written to SQL.
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st


# -----------------------------------------------------------------------------
# Project path and imports
# -----------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from connections.lmstudio import client as llm_client  # noqa: E402
from mcp import ClientSession, StdioServerParameters  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402


# -----------------------------------------------------------------------------
# Configuration: kept consistent with the current Jupyter notebook
# -----------------------------------------------------------------------------
MODEL_ID = "openai/gpt-oss-20b"
TEMPERATURE = 0.2
ALLOWED_TOOLS = {"br_market", "br_search", "br_history"}

CORE_SYSTEM_PROMPT = """
You are an intelligent AI assistant for the Iranian capital market.

Your responsibilities:
- Understand the user's request.
- Use the available Mofid tools when current market data is needed.
- Interpret tool outputs carefully and answer in the user's language.

Strict data-grounding rules:
- Never invent market prices, returns, volumes, index values, dates, money flows, or tool results.
- Report numerical facts only when they appear in tool output or can be calculated directly from returned values.
- Clearly label any calculation and show the inputs used when useful.
- Do not invent explanations for market movements, macroeconomic causes, investor behavior, or news events.
- Do not make forecasts or investment recommendations unless the user explicitly asks; even then, separate assumptions from retrieved facts.
- Do not mix data from different providers. The current ToolManager forces the source to Mofid.
- If a requested field is missing, say that it was not available in the returned data.
- Check the index name, date, unit, and sign of every reported change before presenting it.
- Never claim that a tool was used or data was retrieved unless the current tool call returned successfully.

Keep answers focused. Prefer a concise factual report over unsupported interpretation.
Respond in Persian unless the user requests another language.
""".strip()

SERVER_PARAMS = StdioServerParameters(
    command="uvx",
    args=[
        "--refresh",
        "--with", "httpx-curl-cffi==0.1.5",
        "--with", "curl-cffi==0.16.3",
        "iran-brokers-mcp==0.2.2",
    ],
    env=None,
)


# -----------------------------------------------------------------------------
# Core components (same responsibilities as the notebook implementation)
# -----------------------------------------------------------------------------
class MemoryManager:
    def __init__(self, system_prompt: str):
        self.system_prompt = system_prompt
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt}
        ]

    def add_user_message(self, content: str) -> None:
        self.messages.append({"role": "user", "content": content})

    def add_assistant_message(self, message: Any) -> None:
        self.messages.append(message.model_dump(exclude_none=True))

    def add_tool_result(self, tool_call_id: str, result: Any) -> None:
        self.messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": json.dumps(result, ensure_ascii=False, default=str),
            }
        )

    def get_messages(self) -> list[dict[str, Any]]:
        return self.messages

    def get_history(self) -> list[dict[str, Any]]:
        return self.messages[1:]

    def reset(self) -> None:
        self.messages = [{"role": "system", "content": self.system_prompt}]


class ToolManager:
    def __init__(self, allowed_tools: set[str] | None = None):
        self.allowed_tools = set(allowed_tools or [])
        self.tools: dict[str, Any] = {}

    def register_tools(self, mcp_tools: list[Any]) -> None:
        for tool in mcp_tools:
            if tool.name in self.allowed_tools:
                self.tools[tool.name] = tool

    def get_tool_definitions(self) -> list[dict[str, Any]]:
        definitions = []
        for name, tool in self.tools.items():
            definitions.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": tool.description or "",
                        "parameters": tool.input_schema,
                    },
                }
            )
        return definitions

    async def execute(self, session: ClientSession, name: str, arguments: dict[str, Any]) -> Any:
        if name not in self.tools:
            raise ValueError(f"Tool not allowed: {name}")

        safe_arguments = dict(arguments)
        safe_arguments["source"] = "mofid"

        result = await session.call_tool(name, arguments=safe_arguments)
        if result.is_error:
            return {"error": True, "message": str(result.content)}

        structured = getattr(result, "structuredContent", None)
        if structured is not None:
            return structured

        output = []
        for item in result.content:
            text_content = getattr(item, "text", None)
            if text_content:
                try:
                    output.append(json.loads(text_content))
                except json.JSONDecodeError:
                    output.append(text_content)
        return output


class LLMManager:
    def __init__(self, client: Any, model: str, temperature: float = 0.2):
        self.client = client
        self.model = model
        self.temperature = temperature

    def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
    ) -> Any:
        request: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if tools:
            request["tools"] = tools
            request["tool_choice"] = tool_choice

        response = self.client.chat.completions.create(**request)
        return response.choices[0].message


class CoreAgent:
    def __init__(
        self,
        llm_manager: LLMManager,
        tool_manager: ToolManager,
        memory: MemoryManager,
        max_tool_rounds: int = 5,
    ):
        self.llm = llm_manager
        self.tool_manager = tool_manager
        self.memory = memory
        self.max_tool_rounds = max_tool_rounds

    async def chat(self, session: ClientSession, user_message: str) -> str:
        self.memory.add_user_message(user_message)

        for _ in range(self.max_tool_rounds):
            message = self.llm.generate(
                messages=self.memory.get_messages(),
                tools=self.tool_manager.get_tool_definitions(),
            )
            self.memory.add_assistant_message(message)

            if not message.tool_calls:
                return message.content or "پاسخ متنی از مدل دریافت نشد."

            for tool_call in message.tool_calls:
                tool_name = tool_call.function.name
                arguments = json.loads(tool_call.function.arguments or "{}")
                tool_result = await self.tool_manager.execute(
                    session, tool_name, arguments
                )
                self.memory.add_tool_result(tool_call.id, tool_result)

        return "تعداد مراحل فراخوانی ابزارها به حداکثر مجاز رسید."


class ConversationManager:
    """In-memory conversations; each conversation owns an independent agent/memory."""

    def __init__(self, llm_manager: LLMManager, tool_manager: ToolManager):
        self.llm_manager = llm_manager
        self.tool_manager = tool_manager
        self.conversations: dict[str, dict[str, Any]] = {}
        self.active_id: str | None = None
        self.create_conversation("گفت‌وگوی ۱")

    def _new_agent(self) -> CoreAgent:
        return CoreAgent(
            llm_manager=self.llm_manager,
            tool_manager=self.tool_manager,
            memory=MemoryManager(CORE_SYSTEM_PROMPT),
        )

    def create_conversation(self, title: str | None = None) -> str:
        conversation_id = uuid.uuid4().hex[:8]
        now = datetime.now().astimezone()
        if not title:
            title = f"گفت‌وگوی {len(self.conversations) + 1}"

        self.conversations[conversation_id] = {
            "id": conversation_id,
            "title": title,
            "agent": self._new_agent(),
            "created_at": now,
            "updated_at": now,
        }
        self.active_id = conversation_id
        return conversation_id

    def get_active(self) -> dict[str, Any]:
        if self.active_id is None or self.active_id not in self.conversations:
            raise RuntimeError("مکالمه فعالی وجود ندارد.")
        return self.conversations[self.active_id]

    def switch(self, conversation_id: str) -> None:
        if conversation_id not in self.conversations:
            raise ValueError("شناسه مکالمه پیدا نشد.")
        self.active_id = conversation_id

    def rename_active(self, title: str) -> None:
        title = title.strip()
        if not title:
            raise ValueError("عنوان مکالمه نمی‌تواند خالی باشد.")
        self.get_active()["title"] = title
        self.touch_active()

    def reset_active(self) -> None:
        self.get_active()["agent"].memory.reset()
        self.touch_active()

    def delete(self, conversation_id: str | None = None) -> None:
        target_id = conversation_id or self.active_id
        if target_id not in self.conversations:
            raise ValueError("شناسه مکالمه پیدا نشد.")
        if len(self.conversations) <= 1:
            raise ValueError("حداقل یک مکالمه باید باقی بماند.")

        del self.conversations[target_id]
        if self.active_id == target_id:
            self.active_id = max(
                self.conversations.values(),
                key=lambda item: item["updated_at"],
            )["id"]

    def touch_active(self) -> None:
        self.get_active()["updated_at"] = datetime.now().astimezone()

    def list_conversations(self) -> list[dict[str, Any]]:
        return sorted(
            self.conversations.values(),
            key=lambda item: item["updated_at"],
            reverse=True,
        )


# -----------------------------------------------------------------------------
# Async MCP helpers
# -----------------------------------------------------------------------------
async def discover_mcp_tools(tool_manager: ToolManager) -> None:
    """Discover the configured tools once when the Streamlit app starts."""
    with open(os.devnull, "w") as errlog:
        async with stdio_client(SERVER_PARAMS, errlog=errlog) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = (await session.list_tools()).tools
                tool_manager.register_tools(tools)


async def process_one_message(agent: CoreAgent, user_message: str) -> str:
    """Open an MCP session for one turn, run all tool rounds, then close it."""
    with open(os.devnull, "w") as errlog:
        async with stdio_client(SERVER_PARAMS, errlog=errlog) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await agent.chat(session, user_message)


def run_async(coro: Any) -> Any:
    """Run an async task from Streamlit's synchronous script thread."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    raise RuntimeError(
        "یک event loop از قبل فعال است؛ این برنامه را از طریق دستور Streamlit اجرا کنید."
    )


# -----------------------------------------------------------------------------
# Shared services: one LLM client and one read-only tool registry per app server
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="در حال اتصال به LM Studio و بارگذاری ابزارها...")
def get_shared_services() -> tuple[LLMManager, ToolManager]:
    available_model_ids = {item.id for item in llm_client.models.list().data}
    if MODEL_ID not in available_model_ids:
        raise RuntimeError(
            f"مدل {MODEL_ID!r} در LM Studio در دسترس نیست. "
            f"مدل‌های موجود: {sorted(available_model_ids)}"
        )

    llm_manager = LLMManager(
        client=llm_client,
        model=MODEL_ID,
        temperature=TEMPERATURE,
    )
    tool_manager = ToolManager(allowed_tools=ALLOWED_TOOLS)
    run_async(discover_mcp_tools(tool_manager))

    if not tool_manager.tools:
        raise RuntimeError("هیچ‌یک از ابزارهای مجاز MCP ثبت نشدند.")

    return llm_manager, tool_manager


# -----------------------------------------------------------------------------
# Streamlit UI
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Mofid AI Assistant",
    page_icon="📈",
    layout="wide",
)

st.title("دستیار هوشمند سرمایه‌گذاری")
st.caption("نسخه آزمایشی محلی | GPT-OSS-20B + MCP + Mofid")

try:
    llm_manager, tool_manager = get_shared_services()
except Exception as exc:
    st.error(f"راه‌اندازی سرویس‌ها ناموفق بود: {type(exc).__name__}: {exc}")
    st.info(
        "بررسی کن LM Studio روشن باشد، مدل بارگذاری شده باشد، "
        "و دستور uvx در همین محیط قابل اجرا باشد."
    )
    st.stop()

if "conversation_manager" not in st.session_state:
    st.session_state.conversation_manager = ConversationManager(
        llm_manager=llm_manager,
        tool_manager=tool_manager,
    )

manager: ConversationManager = st.session_state.conversation_manager

# Sidebar: conversations and controls
with st.sidebar:
    st.header("مکالمات")

    if st.button("＋ مکالمه جدید", use_container_width=True):
        manager.create_conversation()
        st.rerun()

    for conversation in manager.list_conversations():
        conversation_id = conversation["id"]
        is_active = conversation_id == manager.active_id
        title = conversation["title"]
        button_label = f"{'● ' if is_active else ''}{title}"

        if st.button(
            button_label,
            key=f"switch_{conversation_id}",
            use_container_width=True,
        ):
            manager.switch(conversation_id)
            st.rerun()

    st.divider()
    st.caption(f"مدل: {MODEL_ID}")
    st.caption("ابزارهای فعال: " + ", ".join(sorted(tool_manager.tools)))

    active_conversation = manager.get_active()

    with st.expander("تنظیمات مکالمه فعلی"):
        new_title = st.text_input(
            "عنوان مکالمه",
            value=active_conversation["title"],
            key=f"title_input_{manager.active_id}",
        )
        if st.button("تغییر عنوان", use_container_width=True):
            try:
                manager.rename_active(new_title)
                st.rerun()
            except ValueError as exc:
                st.warning(str(exc))

        if st.button("پاک‌کردن تاریخچه", use_container_width=True):
            manager.reset_active()
            st.rerun()

        if st.button(
            "حذف مکالمه فعلی",
            use_container_width=True,
            disabled=len(manager.conversations) <= 1,
        ):
            manager.delete()
            st.rerun()

# Main chat view
active_conversation = manager.get_active()
active_agent: CoreAgent = active_conversation["agent"]
st.subheader(active_conversation["title"])

for message in active_agent.memory.get_history():
    role = message.get("role")
    content = message.get("content")

    # Tool messages and assistant tool-call messages are internal implementation details.
    if role not in {"user", "assistant"}:
        continue
    if not isinstance(content, str) or not content.strip():
        continue

    with st.chat_message(role):
        st.markdown(content)

prompt = st.chat_input("پیام خود را بنویسید...")
if prompt:
    previous_messages = copy.deepcopy(active_agent.memory.messages)

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("در حال پردازش درخواست..."):
            try:
                answer = run_async(process_one_message(active_agent, prompt))
                st.markdown(answer)
                manager.touch_active()
            except Exception as exc:
                # Roll back the incomplete turn so the next request does not inherit
                # a half-finished tool-call sequence. Keep the error visible in this run.
                active_agent.memory.messages = previous_messages
                st.error(f"خطا در پردازش درخواست: {type(exc).__name__}: {exc}")
            else:
                st.rerun()
