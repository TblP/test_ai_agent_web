"""
browser/session.py

Singleton-менеджер браузерной сессии.

Проблема которую решает: LangGraph граф может вызываться из разных
asyncio-контекстов (Streamlit + фоновый поток). Нам нужен один
стабильный экземпляр BrowserController на весь процесс.

Использование:
    session = await get_session()
    ctx = await session.get_page_context()
"""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

from browser.controller import BrowserController


_session: Optional[BrowserController] = None
_lock = asyncio.Lock()

logger_ctrl = logging.getLogger("browser.session")
async def get_session(
        headless: bool = False,
        user_data_dir: str = "./browser_profile",
    ) -> BrowserController:
    """
    Вернуть существующую сессию или создать новую.
    Thread-safe через asyncio.Lock.
    """
    global _session
    async with _lock:
        if _session is not None:
            try:
                page = _session._page
                if page is None or page.is_closed():
                    raise Exception("page closed")
                _ = page.url  # просто проверяем доступность
            except Exception:
                logger_ctrl.warning("Сессия браузера умерла, пересоздаём")
                try:
                    await _session.stop()
                except Exception:
                    pass
                _session = None

        if _session is None:
            _session = BrowserController(
                headless=headless,
                user_data_dir=user_data_dir,
            )
            await _session.start()
    return _session


async def close_session() -> None:
    """Закрыть браузер. Вызывать при завершении работы."""
    global _session

    async with _lock:
        if _session is not None:
            await _session.stop()
            _session = None


async def reset_session(
    headless: bool = False,
    user_data_dir: str = "./browser_profile",
) -> BrowserController:
    """Закрыть и открыть браузер заново (например при зависании)."""
    await close_session()
    return await get_session(headless=headless, user_data_dir=user_data_dir)