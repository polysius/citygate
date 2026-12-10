"""Seeded randomness, so a shuffle is repeatable: the same day always deals the same questions."""

from __future__ import annotations

from collections.abc import Callable, Sequence

_MASK = 0xFFFFFFFF
_FNV_OFFSET = 2166136261
_FNV_PRIME = 16777619


def _imul(a: int, b: int) -> int:
    return (a * b) & _MASK


def seeded_random(seed: int) -> Callable[[], float]:
    """A small seeded generator (mulberry32) returning floats in [0, 1)."""
    state = seed & _MASK

    def next_float() -> float:
        nonlocal state
        state = (state + 0x6D2B79F5) & _MASK
        t = state
        t = _imul(t ^ (t >> 15), t | 1)
        t ^= (t + _imul(t ^ (t >> 7), t | 61)) & _MASK
        return ((t ^ (t >> 14)) & _MASK) / 4294967296

    return next_float


def hash_string(text: str) -> int:
    """A stable 32-bit hash (FNV-1a), unlike ``hash()``, which changes between processes."""
    value = _FNV_OFFSET
    for char in text:
        value = _imul(value ^ ord(char), _FNV_PRIME)
    return value


def shuffled[T](items: Sequence[T], random: Callable[[], float]) -> list[T]:
    copy = list(items)
    for i in range(len(copy) - 1, 0, -1):
        j = int(random() * (i + 1))
        copy[i], copy[j] = copy[j], copy[i]
    return copy


def shuffled_different[T](items: Sequence[T], random: Callable[[], float]) -> list[T]:
    """A shuffle that never returns the original order, for ordering exercises."""
    if len(items) < 2:
        return list(items)
    for _ in range(20):
        result = shuffled(items, random)
        if any(a != b for a, b in zip(result, items, strict=True)):
            return result
    return [*items[1:], items[0]]
