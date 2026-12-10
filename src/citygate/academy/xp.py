"""XP for a finished session, and the level a learner's XP buys."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class SessionKind(StrEnum):
    LESSON = "lesson"
    PRACTICE = "practice"
    CHECKPOINT = "checkpoint"


PRACTICE_XP = 5
CHECKPOINT_XP = 25
DEFAULT_DAILY_GOAL = 30


@dataclass(frozen=True)
class LevelScale:
    """Level ``n`` needs ``xp_step * (n - 1) * n`` XP, so each level costs a bit more than the last."""

    xp_step: int
    level_cap: int


DEFAULT_LEVELS = LevelScale(xp_step=40, level_cap=12)


def session_xp(kind: SessionKind, mistakes: int) -> int:
    """XP for one finished session. ``mistakes`` counts first-try wrong answers."""
    if kind is SessionKind.PRACTICE:
        return PRACTICE_XP
    if kind is SessionKind.CHECKPOINT:
        return CHECKPOINT_XP
    if mistakes == 0:
        return 20
    return 15 if mistakes <= 2 else 10


def xp_for_level(level: int, scale: LevelScale = DEFAULT_LEVELS) -> int:
    """XP needed to reach ``level`` (level 1 needs none)."""
    return scale.xp_step * (level - 1) * level


def level_for_xp(xp: int, scale: LevelScale = DEFAULT_LEVELS) -> int:
    level = 1
    while level < scale.level_cap and xp_for_level(level + 1, scale) <= xp:
        level += 1
    return level


@dataclass(frozen=True)
class LevelProgress:
    level: int
    into: int
    span: int
    maxed: bool


def level_progress(xp: int, scale: LevelScale = DEFAULT_LEVELS) -> LevelProgress:
    """Where the learner is inside their level. At the cap the bar is full and ``maxed`` is true."""
    level = level_for_xp(xp, scale)
    if level >= scale.level_cap:
        span = xp_for_level(level, scale) - xp_for_level(level - 1, scale)
        return LevelProgress(level, span, span, maxed=True)
    start = xp_for_level(level, scale)
    return LevelProgress(level, xp - start, xp_for_level(level + 1, scale) - start, maxed=False)
