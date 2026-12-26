from __future__ import annotations

import asyncio
from collections import deque
from typing import Generic, TypeVar

T = TypeVar("T")


class LatestQueue(Generic[T]):
    """A single-event-loop queue that drains stale work and returns the newest item.

    Items are appended on the right. `get_latest()` repeatedly `popleft()`s the
    pending deque and returns the last item it removed. This is useful for live
    audio, where staying current is more valuable than replaying a stale backlog.
    """

    def __init__(self, max_pending: int = 64) -> None:
        self._items: deque[T] = deque()
        self._max_pending = max(1, max_pending)
        self._available = asyncio.Event()

    def put_nowait(self, item: T) -> None:
        if len(self._items) >= self._max_pending:
            self._items.popleft()
        self._items.append(item)
        self._available.set()

    async def get_latest(self) -> T:
        while True:
            await self._available.wait()
            if not self._items:
                self._available.clear()
                continue
            latest = self._items.popleft()
            while self._items:
                latest = self._items.popleft()
            self._available.clear()
            return latest

    def clear(self) -> None:
        self._items.clear()
        self._available.clear()

    def __len__(self) -> int:
        return len(self._items)
