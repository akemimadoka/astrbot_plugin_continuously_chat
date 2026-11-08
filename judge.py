"""对话相关度判断：判断群里的一条新消息是否在继续与机器人对话。

支持两种后端：
- llm：调用聊天模型，让它输出 0~100 的评分（默认，所有版本可用）。
- decision：调用 AstrBot 的判断提供商（Decision Provider，v4.29.4+），
  直接得到“应当回复”的概率；不可用时自动回退到 llm。
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from astrbot.api import logger

if TYPE_CHECKING:
    from astrbot.api.star import Context

BOT_SPEAKER = "\x00bot"
"""history 中代表机器人自己的说话人标记。"""

JUDGE_SYSTEM_PROMPT = "你是一个群聊对话分类器，只输出一个整数评分，不输出任何其他内容。"

DEFAULT_JUDGE_PROMPT = """群聊中的机器人「{bot_name}」最近在和群成员对话。请判断【最新消息】是否是在继续与机器人对话，即机器人是否应该回复它。

倾向高分：
- 回应、追问或反驳机器人刚才说的内容
- 直接对机器人说话、提问或提出请求（包括用名字称呼机器人）
- 延续与机器人正在讨论的话题，并且看起来在等待机器人回应

倾向低分：
- 明显是在和其他群成员说话
- 与之前和机器人的对话无关的新话题或闲聊
- 无需回应的内容，例如单纯的表情、“哈哈”、“好的”、“谢谢”

【最近对话】
{history}

【最新消息】
{sender}: {message}

只输出一个 0 到 100 的整数，表示机器人应当回复这条最新消息的程度。"""

DECISION_INSTRUCTIONS = (
    "The latest group-chat message continues the conversation with the assistant: "
    "it responds to the assistant, asks the assistant something, or otherwise expects "
    "the assistant to reply, rather than talking to other group members, starting an "
    "unrelated topic, or being a reaction that needs no reply."
)

_THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def parse_score(text: str | None) -> float | None:
    """从模型输出中解析评分，归一化到 [0, 1]。无法解析时返回 None。

    兼容 0~100 的整数，以及模型自作主张给出的 0~1 小数（如 "0.85"）。
    """
    if not text:
        return None
    text = _THINK_RE.sub("", text)
    match = _NUM_RE.search(text)
    if not match:
        return None
    raw = match.group()
    value = float(raw)
    if "." in raw and value <= 1.0:
        return value
    return max(0.0, min(1.0, value / 100.0))


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def format_history(
    history: Iterable[tuple[str, str]], bot_name: str, max_chars: int
) -> str:
    lines = []
    for speaker, text in history:
        who = f"{bot_name}（机器人）" if speaker == BOT_SPEAKER else speaker
        lines.append(f"{who}: {_clip(text, max_chars)}")
    return "\n".join(lines) if lines else "（无）"


def render_prompt(
    template: str,
    *,
    bot_name: str,
    history: str,
    sender: str,
    message: str,
) -> str:
    # 用 replace 而不是 str.format，避免用户自定义模板里的其他花括号报错
    return (
        template.replace("{bot_name}", bot_name)
        .replace("{history}", history)
        .replace("{sender}", sender)
        .replace("{message}", message)
    )


class RelevanceJudge:
    def __init__(
        self,
        context: Context,
        *,
        backend: str,
        provider_id: str,
        decision_provider_id: str,
        prompt_template: str,
        bot_name: str,
        timeout: float,
        max_chars: int,
    ):
        self.context = context
        self.backend = backend
        self.provider_id = provider_id.strip()
        self.decision_provider_id = decision_provider_id.strip()
        self.prompt_template = prompt_template.strip() or DEFAULT_JUDGE_PROMPT
        self.bot_name = bot_name
        self.timeout = timeout
        self.max_chars = max_chars
        self._decision_warned = False

    async def score(
        self,
        umo: str,
        history: list[tuple[str, str]],
        sender: str,
        message: str,
    ) -> float | None:
        """返回 [0, 1] 的相关度；判断失败返回 None（调用方应视为不回复）。"""
        if self.backend == "decision":
            try:
                return await self._score_by_decision(history, sender, message)
            except Exception as e:  # noqa: BLE001 - 任何失败都回退到 LLM
                if not self._decision_warned:
                    logger.warning(
                        f"[连续对话] 判断提供商不可用，回退到聊天模型判断：{e!r}"
                    )
                    self._decision_warned = True
        return await self._score_by_llm(umo, history, sender, message)

    async def _score_by_llm(
        self,
        umo: str,
        history: list[tuple[str, str]],
        sender: str,
        message: str,
    ) -> float | None:
        try:
            provider_id = (
                self.provider_id or await self.context.get_current_chat_provider_id(umo)
            )
            prompt = render_prompt(
                self.prompt_template,
                bot_name=self.bot_name,
                history=format_history(history, self.bot_name, self.max_chars),
                sender=sender,
                message=_clip(message, self.max_chars),
            )
            resp = await asyncio.wait_for(
                self.context.llm_generate(
                    chat_provider_id=provider_id,
                    prompt=prompt,
                    system_prompt=JUDGE_SYSTEM_PROMPT,
                ),
                timeout=self.timeout,
            )
        except asyncio.TimeoutError:
            logger.warning(f"[连续对话] 相关度判断超时（>{self.timeout}s），本条不回复")
            return None
        except Exception as e:  # noqa: BLE001 - 判断失败不能影响主流程
            logger.warning(f"[连续对话] 相关度判断失败，本条不回复：{e!r}")
            return None

        text = getattr(resp, "completion_text", "") or ""
        score = parse_score(text)
        if score is None:
            logger.warning(f"[连续对话] 无法从判断结果中解析评分：{text[:100]!r}")
        return score

    async def _score_by_decision(
        self,
        history: list[tuple[str, str]],
        sender: str,
        message: str,
    ) -> float:
        # 延迟导入：旧版本 AstrBot 没有这些类型
        from astrbot.api.provider import DecisionBooleanQuestion

        decision: Any = getattr(self.context, "decision", None)
        if decision is None:
            raise RuntimeError("当前 AstrBot 版本不支持判断提供商（需要 v4.29.4+）")

        state = {
            "assistant_name": self.bot_name,
            "recent_conversation": [
                {
                    "speaker": "assistant" if who == BOT_SPEAKER else who,
                    "content": _clip(text, self.max_chars),
                }
                for who, text in history
            ],
            "latest_message": {
                "speaker": sender,
                "content": _clip(message, self.max_chars),
            },
        }
        answers = await asyncio.wait_for(
            decision.ask(
                {
                    "continue": DecisionBooleanQuestion(
                        instructions=DECISION_INSTRUCTIONS
                    )
                },
                state=state,
                provider_id=self.decision_provider_id or None,
            ),
            timeout=self.timeout,
        )
        return float(answers["continue"].probability)
