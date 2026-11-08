"""AstrBot 插件：群聊连续对话。

在群聊中被显式唤醒（@ / 唤醒词 / 引用机器人消息）后，开启一个“连续对话窗口”。
窗口内的后续群消息无需再 @，插件会判断其与对话的相关度，足够高就交给 AstrBot
默认的 LLM 流程回复（人格、对话历史、工具调用等全部照常生效）。

窗口分为若干阶段，越往后检查频率越低；所有阶段结束后既不检查也不回复。
私聊消息不受影响。
"""

from __future__ import annotations

import time

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.message_components import At, Reply
from astrbot.api.provider import LLMResponse
from astrbot.api.star import Context, Star

from .judge import BOT_SPEAKER, RelevanceJudge
from .session import DEFAULT_STAGES, SessionManager, parse_stages

LOG_PREFIX = "[连续对话]"
SWEEP_INTERVAL = 60.0
"""清理过期会话的最小间隔（秒）。"""


def _as_int(value: object, default: int, minimum: int | None = None) -> int:
    try:
        result = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        result = default
    return result if minimum is None else max(minimum, result)


def _as_float(value: object, default: float) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _str_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [s for s in (str(v).strip() for v in value) if s]


class ContinuouslyChat(Star):
    def __init__(self, context: Context, config: AstrBotConfig):
        super().__init__(context)
        self.config = config

        self.enabled = bool(config.get("enable", True))
        self.scope = config.get("session_scope", "user")
        self.threshold = _as_float(config.get("relevance_threshold"), 0.6)
        self.refresh_on_continue = bool(config.get("refresh_on_continue", True))
        self.max_continued = _as_int(config.get("max_continuous_replies"), 0, 0)
        self.bot_names = _str_list(config.get("bot_names"))
        self.skip_addressed_to_others = bool(
            config.get("skip_addressed_to_others", True)
        )
        self.whitelist = set(_str_list(config.get("group_whitelist")))
        self.blacklist = set(_str_list(config.get("group_blacklist")))
        self.debug = bool(config.get("debug", False))

        stages = parse_stages(config.get("stages"))
        if not stages:
            logger.warning(f"{LOG_PREFIX} 未配置有效的检查阶段，使用默认阶段")
            stages = list(DEFAULT_STAGES)

        judge_cfg = config.get("judge") or {}
        self.sessions = SessionManager(
            stages, history_size=_as_int(judge_cfg.get("context_size"), 10, 1)
        )
        self.judge = RelevanceJudge(
            context,
            backend=str(judge_cfg.get("backend", "llm")),
            provider_id=str(judge_cfg.get("provider_id") or ""),
            decision_provider_id=str(judge_cfg.get("decision_provider_id") or ""),
            prompt_template=str(judge_cfg.get("custom_prompt") or ""),
            bot_name=self.bot_names[0] if self.bot_names else "Bot",
            timeout=_as_float(judge_cfg.get("timeout"), 15.0),
            max_chars=_as_int(judge_cfg.get("max_chars_per_message"), 200, 20),
        )
        self._last_sweep = time.monotonic()

        stage_desc = " → ".join(
            f"{s.duration:g}s/每{s.check_every}条" for s in self.sessions.stages
        )
        logger.info(
            f"{LOG_PREFIX} 已加载：范围={self.scope}，阶段={stage_desc}，"
            f"阈值={self.threshold}，判断后端={self.judge.backend}"
        )

    # ------------------------------------------------------------------ helpers

    def _log(self, msg: str) -> None:
        if self.debug:
            logger.info(f"{LOG_PREFIX} {msg}")
        else:
            logger.debug(f"{LOG_PREFIX} {msg}")

    def _session_key(self, event: AstrMessageEvent) -> str:
        # 不直接用 unified_msg_origin：开启“会话隔离”时它会按用户区分
        base = f"{event.get_platform_id()}:{event.get_group_id()}"
        if self.scope == "group":
            return base
        return f"{base}:{event.get_sender_id()}"

    def _group_allowed(self, event: AstrMessageEvent) -> bool:
        group_id = str(event.get_group_id())
        ids = {
            group_id,
            event.unified_msg_origin,
            f"{event.get_platform_id()}:GroupMessage:{group_id}",
        }
        if self.blacklist & ids:
            return False
        if self.whitelist and not (self.whitelist & ids):
            return False
        return True

    @staticmethod
    def _addressed_to_others(event: AstrMessageEvent) -> bool:
        """消息是否明确 @ 了别人或引用了别人的消息。"""
        self_id = str(event.get_self_id())
        for comp in event.get_messages():
            if isinstance(comp, At) and str(comp.qq) not in (self_id, "all"):
                return True
            if isinstance(comp, Reply):
                sender_id = str(comp.sender_id or "")
                if sender_id not in ("", "0", self_id):
                    return True
        return False

    def _mentions_bot_name(self, text: str) -> bool:
        lowered = text.lower()
        return any(name.lower() in lowered for name in self.bot_names)

    def _llm_unavailable(self, event: AstrMessageEvent) -> bool:
        """本条消息是否已被处理，或默认 LLM 流程不会运行（此时检查毫无意义）。"""
        if (
            event.is_stopped()
            or event.call_llm
            or getattr(event, "_has_send_oper", False)
        ):
            return True
        try:
            cfg = self.context.get_config(umo=event.unified_msg_origin)
            return not cfg["provider_settings"].get("enable", True)
        except Exception:  # noqa: BLE001
            return False

    def _maybe_sweep(self, now: float) -> None:
        if now - self._last_sweep < SWEEP_INTERVAL:
            return
        self._last_sweep = now
        removed = self.sessions.sweep(now)
        if removed:
            self._log(f"清理了 {removed} 个已结束的会话，剩余 {len(self.sessions)} 个")

    # ----------------------------------------------------------------- handlers

    # 优先级低于默认值 0：让其他插件先处理，它们回复过的消息本插件不再续接
    @filter.event_message_type(filter.EventMessageType.GROUP_MESSAGE, priority=-10)
    async def on_group_message(self, event: AstrMessageEvent):
        """群聊连续对话：唤醒后一段时间内，自动续接与对话相关的消息。"""
        if not self.enabled:
            return
        if not event.get_group_id() or not self._group_allowed(event):
            return
        if str(event.get_sender_id()) == str(event.get_self_id()):
            return
        # 指令消息（如 /reset、/help）不开启也不参与连续对话
        if event.get_extra("handlers_parsed_params"):
            return

        now = time.monotonic()
        self._maybe_sweep(now)
        key = self._session_key(event)
        sender = event.get_sender_name() or str(event.get_sender_id())
        text = (event.message_str or "").strip()

        # 1) 显式唤醒：开启或刷新会话，交给 AstrBot 正常回复
        if event.is_at_or_wake_command:
            session = self.sessions.activate(key, now)
            session.record(sender, text)
            self._log(f"会话 {key} 由显式唤醒开启/刷新")
            return

        # 2) 未唤醒：只处理仍在窗口内的会话
        alive = self.sessions.get(key, now)
        if alive is None:
            return
        session, stage_idx = alive
        history = list(session.history)  # 不含当前消息的快照
        session.record(sender, text or event.get_message_outline())

        if not text:
            return  # 纯图片/表情等无文本消息，不检查
        if self.skip_addressed_to_others and self._addressed_to_others(event):
            self._log(f"会话 {key}：消息在对其他人说话，跳过")
            return
        if self._llm_unavailable(event):
            return

        forced = self._mentions_bot_name(text)
        if not self.sessions.should_check(session, stage_idx, force=forced):
            self._log(
                f"会话 {key} 第 {stage_idx + 1} 阶段"
                f"（每 {self.sessions.stages[stage_idx].check_every} 条检查一次），本条跳过"
            )
            return

        score = await self.judge.score(event.unified_msg_origin, history, sender, text)
        score_str = "失败" if score is None else f"{score:.2f}"
        if score is None or score < self.threshold:
            self._log(
                f"会话 {key} 第 {stage_idx + 1} 阶段：相关度 {score_str} < {self.threshold}，不回复"
            )
            return

        # 判断期间会话可能已被结束/替换，或消息已被别处处理
        if not self.sessions.is_current(key, session) or self._llm_unavailable(event):
            return

        # 标记为“已唤醒”，ProcessStage 会把它交给默认 LLM 流程回复
        event.is_at_or_wake_command = True
        session.continued += 1
        if self.refresh_on_continue:
            session.last_active = time.monotonic()
        self._log(
            f"会话 {key} 第 {stage_idx + 1} 阶段：相关度 {score_str} ≥ {self.threshold}，"
            f"续接回复（第 {session.continued} 次）"
        )
        if self.max_continued and session.continued >= self.max_continued:
            self.sessions.end(key)
            self._log(f"会话 {key} 已达最大续接次数 {self.max_continued}，结束")

    @filter.on_llm_response()
    async def record_bot_reply(self, event: AstrMessageEvent, resp: LLMResponse):
        """记录机器人在群聊中的回复，作为后续相关度判断的上下文。"""
        if not self.enabled or not event.get_group_id():
            return
        alive = self.sessions.get(self._session_key(event), time.monotonic())
        if alive is None:
            return
        text = getattr(resp, "completion_text", "") or ""
        alive[0].record(BOT_SPEAKER, text)

    async def terminate(self):
        """插件卸载/停用时清理会话。"""
        self.sessions.clear()
