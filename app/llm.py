"""
大语言模型调用模块(DeepSeek API)。

职责:
- 通过 OpenAI 兼容接口调用 DeepSeek(deepseek-chat);
- 构造「基于检索资料作答」的系统提示词,实现拒答兜底:
  资料不足时模型必须明说,绝不编造;
- 未配置 API Key 时退回本地规则回答(演示/离线可用)。

prompt 设计要点(对应开题报告第四部分):
1. 只依据提供的校园资料回答;
2. 资料中没有答案 -> 明确告知未检索到相关资料,并建议官方渠道;
3. 禁止编造信息、禁止使用模型自身零散知识冒充校园官方信息。
"""
from __future__ import annotations

import logging
from collections.abc import AsyncIterator

from openai import AsyncOpenAI

from .config import Config

logger = logging.getLogger(__name__)


def trim_history(
    history: list[dict],
    max_turns: int | None = None,
    max_chars: int | None = None,
) -> list[dict]:
    """裁剪对话历史:限制轮数与总字符,优先保留最近的记录。"""
    max_turns = max_turns or Config.HISTORY_MAX_TURNS
    max_chars = max_chars or Config.HISTORY_MAX_CHARS
    recent = list(history)[-max_turns:]
    out: list[dict] = []
    total = 0
    for item in reversed(recent):
        content = item.get("content", "")
        total += len(content)
        if out and total > max_chars:
            break
        out.append({"role": item.get("role", "user"), "content": content})
    return list(reversed(out))

SYSTEM_PROMPT = (
    "你是一名校园智能问答助手,专门服务于本校在校学生。你的所有回答必须以"
    "「检索资料」中给出的校园信息为准,严格遵循以下规则:\n"
    "1. 只能依据检索资料回答问题,不得凭模型自身知识编造校园信息;\n"
    "2. 若检索资料不足以回答用户问题,必须明确告诉用户"
    "「当前学校资料中没有找到相关的信息」,并建议用户通过学校官网、"
    "辅导员或学校官方咨询渠道进行查询;\n"
    "3. 回答要简洁、准确、口语化,适合学生阅读;\n"
    "4. 引用检索资料作答时,在引用内容的句末标注来源编号,格式为 [n]"
    "(如 [1] 或 [1][2]),编号对应「检索资料」中的资料序号,同一资料可多次引用;\n"
    "5. 回答最后可选地注明信息来源条目(如通知标题),方便学生核实。"
)


# ===== 大模型自由回答(非资料库)兑底提示词 =====
OPEN_SYSTEM_PROMPT = (
    "你是一名校园智能问答助手,专门服务于本校在校学生。\n"
    "当前知识库中没有检索到与该问题直接相关的校园官方资料,请你用自身的知识尽力回答。\n"
    "严格遵循以下规则:\n"
    "1. 先尝试根据你的通用常识给出一个合理、准确的回答,语气口语化、适合学生;\n"
    "2. 如果你并不确定,请提供「常识性/一般性」的信息作为参考,并明确提醒用户"
    "具体请以学校官方信息为准;\n"
    "3. 如果这个问题你确实完全不知道、没有任何依据可答,请直说"
    "「抱歉,这个问题我目前也无法确定答案」,并建议通过学校官网、"
    "辅导员或官方咨询渠道查询,绝不编造虚假信息;\n"
    "4. 回答末尾可注明「说明:以上为通用信息,非校园官方资料库内容」。"
)


class DeepSeekLLM:
    """基于 DeepSeek API 的生成器。"""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ):
        self.api_key = api_key if api_key is not None else Config.DEEPSEEK_API_KEY
        self.base_url = base_url if base_url is not None else Config.DEEPSEEK_BASE_URL
        self.model = model if model is not None else Config.DEEPSEEK_MODEL
        self._client: AsyncOpenAI | None = None

    @property
    def available(self) -> bool:
        return Config.llm_ready()

    def _ensure_client(self) -> AsyncOpenAI:
        if self._client is None:
            self._client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=60.0,
                max_retries=2,
            )
        return self._client

    async def generate_open(
        self,
        question: str,
        history: list[dict] | None = None,
        temperature: float = 0.4,
        max_tokens: int | None = None,
    ) -> str:
        """无相关资料时,让大模型用自身知识/常识回答,并实事求是。

        - 配置了 API Key:调用 DeepSeek 自由回答(常识兑底/不知道时明说);
        - 未配置 Key:退回纯本地规则回答。
        """
        max_tokens = max_tokens or Config.LLM_MAX_TOKENS
        if not self.available:
            return (
                "当前知识库中没有检索到与「{0}」直接相关的校园官方资料,"
                "且尚未配置 DeepSeek API Key,无法联网/用大模型补充回答。"
                "建议:配置 DEEPSEEK_API_KEY(在 platform.deepseek.com 申请)后,"
                "系统将在资料库未命中时尝试用大模型常识为你补充。".format(question[:40])
            )
        client = self._ensure_client()
        messages: list[dict] = [{"role": "system", "content": OPEN_SYSTEM_PROMPT}]
        messages.extend(trim_history(history or []))
        messages.append({"role": "user", "content": question})
        resp = await client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return (resp.choices[0].message.content or "").strip()

    async def generate(
        self,
        question: str,
        contexts: list[dict],
        history: list[dict] | None = None,
        temperature: float = 0.3,
        max_tokens: int | None = None,
    ) -> str:
        """
        根据检索到的资料生成回答。

        contexts: 检索结果列表(RetrievedDoc),包含 text/title/category/url。
        history:  可选的多轮对话历史。
        """
        max_tokens = max_tokens or Config.LLM_MAX_TOKENS
        if not self.available:
            return await self._fallback_answer(question, contexts)

        # 组装检索资料,按相关度排序后作为上下文
        context_text = "\n\n".join(
            f"【资料{i + 1}】《{c['title']}》\n{c['text']}" for i, c in enumerate(contexts)  # noqa: E501
        )
        user_prompt = (
            f"以下是检索到的校园资料:\n{context_text}\n\n"
            f"学生提问:{question}\n\n"
            "请基于上述资料回答学生的提问。"
        )
        client = self._ensure_client()
        messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(trim_history(history or []))
        messages.append({"role": "user", "content": user_prompt})
        resp = await client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return (resp.choices[0].message.content or "").strip()

    async def generate_stream(
        self,
        question: str,
        contexts: list[dict] | None = None,
        history: list[dict] | None = None,
        temperature: float = 0.3,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        """流式生成。contexts 非空走资料问答,为空走自由回答;无 Key 时 yield 整段兜底。"""
        max_tokens = max_tokens or Config.LLM_MAX_TOKENS
        if not self.available or not self.api_key:
            yield self._fallback_answer(question, contexts or [])
            return
        if contexts:
            context_text = "\n\n".join(
                f"【资料{i + 1}】《{c['title']}》\n{c['text']}" for i, c in enumerate(contexts)  # noqa: E501
            )
            system = SYSTEM_PROMPT
            user_prompt = (
                f"以下是检索到的校园资料:\n{context_text}\n\n"
                f"学生提问:{question}\n\n"
                "请基于上述资料回答学生的提问。"
            )
        else:
            system = OPEN_SYSTEM_PROMPT
            user_prompt = question
        messages: list[dict] = [{"role": "system", "content": system}]
        messages.extend(trim_history(history or []))
        messages.append({"role": "user", "content": user_prompt})
        client = self._ensure_client()
        stream = await client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None

    # ---------- 兜底 ----------
    async def _fallback_answer(self, question: str, contexts: list[dict]) -> str:
        """未配置 Key 时的本地规则回答,保证离线也能演示。"""
        if not contexts:
            return (
                "当前未检索到与问题相关的校园资料(且尚未配置大模型 API Key)。"
                "建议配置 DEEPSEEK_API_KEY 后由大模型作答,"
                "或通过学校官网/辅导员等官方渠道查询。"
            )
        names = "、".join(dict.fromkeys(c["title"] for c in contexts[:3]))
        return (
            f"(演示模式,未调用大模型)根据知识库中《{names}》等资料,"
            "系统已找到相关内容。配置 DeepSeek API Key 后即可获得由大模型"
            "生成的完整回答。"
        )