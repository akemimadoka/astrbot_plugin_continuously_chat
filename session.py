"""连续对话的会话状态与分级衰减逻辑。

本模块是纯 Python 逻辑，不依赖 AstrBot，方便单独测试。

术语：
- 会话（ChatSession）：机器人在群里被显式唤醒后开启的一段“连续对话窗口”。
- 阶段（Stage）：窗口按时间被划分为若干阶段，越往后检查频率越低。
  所有阶段走完后会话结束，之后既不检查也不回复。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Stage:
    """一个检查阶段。

    Attributes:
        duration: 本阶段持续时长（秒）。
        check_every: 本阶段内每累计 N 条候选消息才做一次相关度检查，1 表示每条都检查。
    """

    duration: float
    check_every: int


DEFAULT_STAGES: tuple[Stage, ...] = (
    Stage(duration=60, check_every=1),
    Stage(duration=120, check_every=2),
    Stage(duration=240, check_every=4),
)


def parse_stages(raw: object) -> list[Stage]:
    """把配置中的阶段列表（template_list）解析为 Stage 列表。

    非法条目（非字典、数值无法解析、时长 <= 0）会被忽略；check_every 最小为 1。
    """
    stages: list[Stage] = []
    if not isinstance(raw, list):
        return stages
    for item in raw:
        if not isinstance(item, dict):
            continue
        try:
            duration = float(item.get("duration", 0))
            check_every = int(item.get("check_every", 1))
        except (TypeError, ValueError):
            continue
        if duration <= 0:
            continue
        stages.append(Stage(duration=duration, check_every=max(1, check_every)))
    return stages


@dataclass
class ChatSession:
    """一个连续对话窗口的状态。"""

    key: str
    last_active: float
    """最近一次“机器人参与对话”的时间（显式唤醒或续接回复），阶段从这里开始计时。"""
    history: deque[tuple[str, str]] = field(default_factory=deque)
    """最近的对话记录 (说话人, 内容)，供相关度判断使用。"""
    pending: int = 0
    """距离上一次相关度检查累计的候选消息数。"""
    continued: int = 0
    """自上次显式唤醒以来，插件续接回复的次数。"""

    def record(self, speaker: str, text: str) -> None:
        text = text.strip()
        if text:
            self.history.append((speaker, text))


class SessionManager:
    """管理所有连续对话窗口。时间均使用调用方传入的单调时钟（time.monotonic）。"""

    def __init__(self, stages: list[Stage] | tuple[Stage, ...], history_size: int):
        if not stages:
            raise ValueError("stages must not be empty")
        self.stages: tuple[Stage, ...] = tuple(stages)
        self.history_size = max(1, history_size)
        self._sessions: dict[str, ChatSession] = {}

    @property
    def total_duration(self) -> float:
        return sum(s.duration for s in self.stages)

    def __len__(self) -> int:
        return len(self._sessions)

    def stage_index(self, session: ChatSession, now: float) -> int | None:
        """返回会话当前所处的阶段下标；所有阶段已结束则返回 None。"""
        elapsed = max(0.0, now - session.last_active)
        boundary = 0.0
        for i, stage in enumerate(self.stages):
            boundary += stage.duration
            if elapsed < boundary:
                return i
        return None

    def get(self, key: str, now: float) -> tuple[ChatSession, int] | None:
        """获取仍然有效的会话及其阶段；已过期的会话会被顺带清理。"""
        session = self._sessions.get(key)
        if session is None:
            return None
        idx = self.stage_index(session, now)
        if idx is None:
            del self._sessions[key]
            return None
        return session, idx

    def activate(self, key: str, now: float) -> ChatSession:
        """显式唤醒：开启新会话，或刷新已有会话（保留对话记录）。"""
        alive = self.get(key, now)
        if alive is None:
            session = ChatSession(
                key=key,
                last_active=now,
                history=deque(maxlen=self.history_size),
            )
            self._sessions[key] = session
        else:
            session = alive[0]
            session.last_active = now
        session.pending = 0
        session.continued = 0
        return session

    def should_check(
        self, session: ChatSession, stage_idx: int, force: bool = False
    ) -> bool:
        """为一条候选消息计数，并决定是否在这条消息上做相关度检查。

        计数器跨阶段累计：例如第 1 阶段每条都检查，进入“每 2 条检查一次”的阶段后，
        需要再累计 2 条候选消息才会检查。force=True 时无视频率直接检查。
        """
        session.pending += 1
        if force or session.pending >= self.stages[stage_idx].check_every:
            session.pending = 0
            return True
        return False

    def is_current(self, key: str, session: ChatSession) -> bool:
        """会话在异步等待期间是否仍是同一个（未被结束或替换）。"""
        return self._sessions.get(key) is session

    def end(self, key: str) -> None:
        self._sessions.pop(key, None)

    def sweep(self, now: float) -> int:
        """清理所有已过期会话，返回清理数量。"""
        expired = [
            key
            for key, session in self._sessions.items()
            if self.stage_index(session, now) is None
        ]
        for key in expired:
            del self._sessions[key]
        return len(expired)

    def clear(self) -> None:
        self._sessions.clear()
