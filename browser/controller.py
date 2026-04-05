"""
browser/controller.py

Обёртка над Playwright. Отвечает за:
- Управление persistent browser session
- Выполнение действий (click, type, navigate, scroll, select)
- Захват скриншотов + accessibility tree
- Сжатие контекста до лимита токенов
"""
from __future__ import annotations
import asyncio
import base64
import io
import os
from dataclasses import dataclass
from typing import Optional
from rapidfuzz import fuzz
import re

import logging
from PIL import Image
from playwright.async_api import (
    BrowserContext,
    Page,
    Playwright,
    async_playwright,
)

logger_ctrl = logging.getLogger("browser.controller")


# ── Конфиг ────────────────────────────────────────────────────────────────────

SCREENSHOT_WIDTH  = int(os.getenv("SCREENSHOT_WIDTH",  "1600"))
SCREENSHOT_HEIGHT = int(os.getenv("SCREENSHOT_HEIGHT", "900"))
MAX_A11Y_ELEMENTS = int(os.getenv("MAX_A11Y_ELEMENTS", "200"))

INTERACTIVE_ROLES = {
    "button", "link", "textbox", "searchbox", "combobox",
    "checkbox", "radio", "menuitem", "tab", "option",
    "switch", "slider", "spinbutton",
}
READABLE_ROLES = {
    "heading", "paragraph", "cell", "rowheader",
    "columnheader", "listitem", "article",
}
RELEVANT_ROLES = INTERACTIVE_ROLES | READABLE_ROLES


# ── Типы данных ───────────────────────────────────────────────────────────────

@dataclass
class A11yNode:
    index: int          # порядковый номер — агент использует его для ссылки
    role: str
    name: str
    value: Optional[str] = None
    disabled: bool = False
    level: int = 0      # уровень заголовка или вложенности


@dataclass
class PageContext:
    """Всё что агент получает о текущем состоянии страницы."""
    url: str
    title: str
    screenshot_b64: str
    a11y_nodes: list[A11yNode]
    scroll_position: dict   # {"x", "y", "max_y", "viewport_height"}

    def a11y_text(self) -> str:
        """
        Нумерованный список элементов страницы для LLM.
        Формат: [idx] role "name" [=value] [disabled]
        Агент ссылается на элемент по idx в своих tool_call.
        """
        if not self.a11y_nodes:
            return "(нет интерактивных элементов — возможно страница ещё загружается или нужно прокрутить)"

        lines = []
        for node in self.a11y_nodes:
            parts = [f"[{node.index}]", node.role, f'"{node.name}"']
            if node.value:
                parts.append(f"={node.value!r}")
            if node.disabled:
                parts.append("(disabled)")
            if node.level:
                parts.append(f"(level={node.level})")
            lines.append(" ".join(parts))

        return "\n".join(lines)


@dataclass
class ActionResult:
    success: bool
    message: str
    new_url: Optional[str] = None
    error: Optional[str] = None

# ── Основной класс ────────────────────────────────────────────────────────────
class A11yResolver:
    """Простой нормализатор без сложного scoring — как было в начале."""

    def __init__(self, a11y_index: dict[int, A11yNode]):
        self.a11y_index = a11y_index

    def resolve(self, query: str) -> A11yNode | None:
        if not query or not self.a11y_index:
            return None

        query_norm = self._normalize(query)
        if not query_norm:
            return None

        # Простой поиск по нормализованному имени
        for node in self.a11y_index.values():
            name_norm = self._normalize(node.name)
            if name_norm == query_norm or name_norm in query_norm or query_norm in name_norm:
                return node

        return None

    @staticmethod
    def _normalize(text: str) -> str:
        if not text:
            return ""
        text = text.strip().lower()
        quotes = re.findall(r'["«»](.+?)["«»]', text)
        if quotes:
            text = max(quotes, key=len)
        prefixes = [
            r'поле поиска с placeholder', r'поле ввода с placeholder',
            r'поле поиска', r'поле ввода', r'поле', r'placeholder',
            r'кнопка', r'ссылка', r'элемент', r'карточка',
            r'поле для ввода', r'поисковая строка'
        ]
        for p in prefixes:
            text = re.sub(p, '', text, flags=re.IGNORECASE)
        text = re.sub(r'["«»\[\]№#]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

class _CoordClickTarget:
    """
    Прокси-объект для клика по координатам.
    Используется когда обычный Playwright locator не работает (listitem в SPA).
    Имитирует интерфейс Locator для совместимости с click().
    """
    def __init__(self, page, x: float, y: float):
        self._page = page
        self._x = x
        self._y = y

    async def scroll_into_view_if_needed(self, timeout=5000):
        pass  # координаты уже в viewport

    async def hover(self, timeout=2000):
        await self._page.mouse.move(self._x, self._y)

    async def click(self, timeout=5000, force=False):
        await self._page.mouse.click(self._x, self._y)

    async def evaluate(self, expr):
        return None

    async def is_visible(self, timeout=500):
        return True


class BrowserController:
    """
    Управляет одним браузером с persistent session.
    """

    def __init__(
        self,
        headless: bool = False,
        user_data_dir: str = "./browser_profile",
        slow_mo: int = 100,
    ):
        self.headless = headless
        self.user_data_dir = user_data_dir
        self.slow_mo = slow_mo

        self._playwright: Optional[Playwright] = None
        self._context: Optional[BrowserContext] = None
        self._page: Optional[Page] = None

        # Индекс элементов текущего снимка: idx → (role, name)
        self._a11y_index: dict[int, A11yNode] = {}
        self._resolver: A11yResolver | None = None
    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def start(self) -> None:
        self._playwright = await async_playwright().start()
        self._context = await self._playwright.chromium.launch_persistent_context(
            user_data_dir=self.user_data_dir,
            headless=self.headless,
            slow_mo=self.slow_mo,
            viewport={"width": SCREENSHOT_WIDTH, "height": SCREENSHOT_HEIGHT},
            args=[
                "--disable-blink-features=AutomationControlled",
                "--no-sandbox",
            ],
            ignore_https_errors=True,
        )
        pages = self._context.pages
        self._page = pages[0] if pages else await self._context.new_page()
        self._page.on("dialog", lambda d: asyncio.ensure_future(d.dismiss()))

    async def stop(self) -> None:
        if self._context:
            await self._context.close()
        if self._playwright:
            await self._playwright.stop()

    async def __aenter__(self):
        await self.start()
        return self

    async def __aexit__(self, *_):
        await self.stop()

    @property
    def page(self) -> Page:
        if not self._page:
            raise RuntimeError("Browser not started. Call start() first.")
        return self._page

    # ── Действия ──────────────────────────────────────────────────────────────

    async def navigate(self, url: str) -> ActionResult:
        try:
            if not url.startswith(("http://", "https://")):
                url = "https://" + url
            await self.page.goto(url, wait_until="domcontentloaded", timeout=30_000)
            await self._wait_for_stable()
            return ActionResult(success=True, message=f"Перешёл на {url}", new_url=self.page.url)
        except Exception as e:
            return ActionResult(success=False, message="Ошибка навигации", error=str(e))

    async def click(self, selector: str) -> ActionResult:
        """
        Выполняет клик по элементу.

        Для SPA-сайтов (Яндекс Еда и др.) важно: клик может не изменить URL сразу,
        поэтому мы выполняем клик и возвращаем успех, даже если страница ещё грузится.

        Специальная обработка для группированных элементов (письма в почте):
        Если клик раскрыл группу но не перешёл на страницу — сообщаем агенту.
        """
        try:
            pages_before = set(self._context.pages) if self._context else set()
            url_before = self.page.url
            title_before = await self.page.title()

            # Сохраняем HTML до клика для сравнения структуры
            html_before = await self.page.content()

            element = await self._resolve_element(selector)
            if element is None:
                logger_ctrl.error(f"click: элемент НЕ НАЙДЕН для selector={selector!r}")
                return ActionResult(success=False, message=f"Элемент не найден: {selector!r}")

            logger_ctrl.info(f"click: элемент НАЙДЕН, начинаю попытки клика...")

            # Флаг: был ли выполнен хотя бы один клик
            click_executed = False

            # Пытаемся кликнуть с разными стратегиями
            for strategy in [
                self._click_standard,
                self._click_force,
                self._click_js,
                self._click_coordinates,
                self._click_dispatch_event
            ]:
                logger_ctrl.debug(f"click: пробую стратегию {strategy.__name__}...")
                result = await strategy(element, url_before)
                logger_ctrl.info(f"click: strategy={strategy.__name__} returned {result}")

                # Если стратегия вернула True — значит клик прошёл и страница изменилась
                if result:
                    logger_ctrl.info(f"click: стратегия {strategy.__name__} успешно выполнила клик с навигацией")
                    await self._switch_to_new_tab(pages_before)
                    await self._wait_for_stable()
                    return ActionResult(success=True, message=f"Кликнул на {selector!r}", new_url=self.page.url)

                # Если стратегия выполнила клик (даже без изменения URL), запоминаем это
                # _click_force, _click_js, _click_coordinates, _click_dispatch_event всегда выполняют клик
                if strategy in (self._click_force, self._click_js, self._click_coordinates, self._click_dispatch_event):
                    click_executed = True
                    logger_ctrl.info(f"click: стратегия {strategy.__name__} выполнила клик (ожидание SPA)")

            # Если клик был выполнен, но страница ещё не обновилась (SPA loading)
            if click_executed:
                logger_ctrl.info("click: клик выполнен, ждём обновления SPA...")
                await asyncio.sleep(2)  # Даём время на загрузку

                # Проверяем, изменилось ли содержимое страницы
                if await self._page_content_changed():
                    logger_ctrl.info("click: SPA обновился после клика")
                    await self._switch_to_new_tab(pages_before)
                    return ActionResult(success=True, message=f"Кликнул, SPA обновился", new_url=self.page.url)

                # Проверяем, не раскрылась ли группа элементов (для почты)
                group_expanded = await self._check_if_group_expanded(html_before)
                if group_expanded:
                    logger_ctrl.info("click: обнаружено раскрытие группы элементов")
                    # Возвращаем успех но с специальным сообщением для агента
                    await self._switch_to_new_tab(pages_before)

                    # ВАЖНО: делаем ещё один observe чтобы агент получил обновлённый список элементов
                    # Это критично для работы со вложенными списками
                    await asyncio.sleep(0.5)  # Даём время на рендеринг

                    return ActionResult(
                        success=True,
                        message=f"Группа раскрыта! Появились новые элементы. Теперь выберите КОНКРЕТНЫЙ элемент из обновлённого списка.",
                        new_url=self.page.url,
                        error="GROUP_EXPANDED_NEED_NEW_OBSERVE"
                    )

                # Даже если не видим изменений — возвращаем успех
                # Агент получит новый скриншот на следующем шаге и поймёт что делать
                logger_ctrl.info(f"click: возвращаем success=True (клик выполнен, SPA может грузиться)")
                await self._switch_to_new_tab(pages_before)
                return ActionResult(success=True, message=f"Выполнил клик на {selector!r}", new_url=self.page.url)

            # Если ни одна стратегия не смогла выполнить клик
            logger_ctrl.warning(f"click: ни одна стратегия не выполнила клик для {selector!r}")
            return ActionResult(success=False, message=f"Не удалось кликнуть на {selector!r}")

        except Exception as e:
            logger_ctrl.error(f"click: exception {e}")
            import traceback
            logger_ctrl.error(f"click: traceback: {traceback.format_exc()}")
            return ActionResult(success=False, message=f"Ошибка клика", error=str(e))

    async def _check_if_group_expanded(self, html_before: str) -> bool:
        """
        Проверяет, раскрылась ли группа элементов после клика.
        Используется для обработки сгруппированных писем в почтовых клиентах.

        Признаки раскрытия группы:
        1. URL не изменился
        2. Появились новые элементы с role=listitem или类似结构
        3. Количество интерактивных элементов увеличилось
        """
        try:
            # Считаем количество listitem до и после
            count_before = await self.page.evaluate("""
                () => document.querySelectorAll('[role="listitem"], .message-list-item, [class*="message-item"]').length
            """)

            await asyncio.sleep(0.5)

            count_after = await self.page.evaluate("""
                () => document.querySelectorAll('[role="listitem"], .message-list-item, [class*="message-item"]').length
            """)

            # Если элементов стало значительно больше (>5), вероятно группа раскрылась
            if count_after > count_before + 5:
                logger_ctrl.info(f"_check_if_group_expanded: элементов было {count_before}, стало {count_after}")
                return True

            # Проверяем появление вложенных списков
            nested_lists = await self.page.evaluate("""
                () => {
                    const lists = document.querySelectorAll('[role="list"] [role="list"], ul ul, ol ol');
                    return lists.length > 0;
                }
            """)

            if nested_lists:
                logger_ctrl.info("_check_if_group_expanded: обнаружены вложенные списки")
                return True

        except Exception as e:
            logger_ctrl.debug(f"_check_if_group_expanded: ошибка проверки {e}")

        return False

    async def _click_standard(self, element, url_before) -> bool:
        """Стандартный клик с ожиданием навигации. Возвращает True если URL изменился."""
        try:
            async with self.page.expect_navigation(timeout=3000, wait_until="domcontentloaded"):
                await element.click(timeout=3000)
            return self.page.url != url_before
        except:
            # Клик мог выполниться, но навигации не было (SPA)
            return False

    async def _click_force(self, element, url_before) -> bool:
        """Клик с force=True. Всегда выполняет клик, возвращает True если клик удался."""
        try:
            await element.click(force=True, timeout=3000)
            await asyncio.sleep(0.5)
            return True  # Клик выполнен
        except Exception as e:
            logger_ctrl.debug(f"_click_force: ошибка {e}")
            return False

    async def _click_js(self, element, url_before) -> bool:
        """Клик через JS el.click(). Всегда выполняет клик, возвращает True если клик удался."""
        try:
            await element.evaluate("el => el.click()")
            await asyncio.sleep(0.5)
            return True  # Клик выполнен
        except Exception as e:
            logger_ctrl.debug(f"_click_js: ошибка {e}")
            return False

    async def _click_coordinates(self, element, url_before) -> bool:
        """Клик по координатам центра элемента через mouse.click(). Всегда выполняет клик."""
        try:
            # Если элемент — это _CoordClickTarget, у него уже есть координаты
            if isinstance(element, _CoordClickTarget):
                await element.click()
                await asyncio.sleep(0.5)
                return True  # Клик выполнен

            # Для обычных элементов пытаемся получить bounding box
            box = await element.bounding_box()
            if box:
                x = box['x'] + box['width'] / 2
                y = box['y'] + box['height'] / 2
                logger_ctrl.info(f"_click_coordinates: кликаем по ({x:.1f}, {y:.1f})")
                await self.page.mouse.move(x, y)
                await asyncio.sleep(0.2)
                await self.page.mouse.click(x, y)
                await asyncio.sleep(0.5)
                return True  # Клик выполнен
            return False
        except Exception as e:
            logger_ctrl.debug(f"_click_coordinates: ошибка {e}")
            return False

    async def _click_dispatch_event(self, element, url_before) -> bool:
        """Клик через dispatchEvent. Всегда выполняет клик, возвращает True если клик удался."""
        try:
            await element.evaluate("""
                (el) => {
                    const rect = el.getBoundingClientRect();
                    const x = rect.left + rect.width/2;
                    const y = rect.top + rect.height/2;
                    const event = new MouseEvent('click', {view: window, bubbles: true, clientX: x, clientY: y});
                    el.dispatchEvent(event);
                }
            """)
            await asyncio.sleep(0.5)
            return True  # Клик выполнен
        except Exception as e:
            logger_ctrl.debug(f"_click_dispatch_event: ошибка {e}")
            return False

    async def _page_content_changed(self) -> bool:
        """Проверяет, изменилось ли содержимое страницы (для SPA без смены URL)."""
        # Можно сравнивать заголовок или наличие определённых элементов
        # Упрощённо: ждём появления нового контента
        try:
            await self.page.wait_for_function(
                "document.querySelector('[data-testid=\"menu\"]') !== null",
                timeout=2000
            )
            return True
        except:
            pass

        # Дополнительно: проверяем изменение заголовка страницы
        try:
            initial_title = await self.page.title()
            await asyncio.sleep(0.5)
            await self.page.wait_for_function(
                f"document.title !== '{initial_title}'",
                timeout=3000
            )
            return True
        except:
            pass

        # Дополнительно: проверяем появление карточек товаров/меню
        try:
            await self.page.wait_for_function(
                "() => document.querySelectorAll('[class*=\\\"card\\\"], [class*=\\\"item\\\"], [class*=\\\"product\\\"]').length > 0",
                timeout=2000
            )
            return True
        except:
            pass

        return False

    async def _switch_to_new_tab(self, pages_before: set) -> bool:
        """
        Если после клика открылась новая вкладка — переключаемся на неё.
        Возвращает True если переключение произошло.
        """
        pages_now = set(self._context.pages)
        new_pages = pages_now - pages_before

        if not new_pages:
            return False

        # Берём последнюю открывшуюся вкладку
        new_page = list(new_pages)[-1]

        try:
            # Ждём загрузки новой вкладки
            await new_page.wait_for_load_state("domcontentloaded", timeout=10_000)
        except Exception:
            pass

        # Вешаем обработчик диалогов на новую вкладку
        new_page.on("dialog", lambda d: asyncio.ensure_future(d.dismiss()))

        # Переключаемся
        self._page = new_page
        logger_ctrl.info(f"Переключился на новую вкладку: {new_page.url!r}")
        return True

    async def close_extra_tabs(self) -> int:
        """
        Закрывает все вкладки кроме текущей активной.
        Возвращает количество закрытых вкладок.
        Полезно вызывать после обработки вакансии перед переходом к следующей.
        """
        if not self._context:
            return 0

        closed = 0
        current = self._page

        for page in list(self._context.pages):
            if page != current:
                try:
                    await page.close()
                    closed += 1
                except Exception:
                    pass

        if closed:
            logger_ctrl.info(f"Закрыто лишних вкладок: {closed}")

        return closed

    async def type_text(self, selector: str, text: str, clear_first: bool = True) -> ActionResult:
        """Надёжный ввод текста специально для hh.ru и React-комбобоксов."""
        try:
            element = await self._resolve_element(selector)
            if element is None:
                return ActionResult(
                    success=False,
                    message=f"Поле не найдено: {selector!r}",
                    error="Element not found",
                )

            logger_ctrl.info(f"type_text: найден элемент → '{selector}' | текст='{text[:50]}...'")

            # 1. Прокручиваем и активируем поле (самое важное)
            await element.scroll_into_view_if_needed(timeout=5000)
            await element.click(timeout=4000)      # ← Клик для фокуса
            await asyncio.sleep(0.7)

            # 2. Очищаем поле
            if clear_first:
                await element.fill("")
                await asyncio.sleep(0.4)

            # 3. Вводим текст медленно (имитируем человека)
            await element.pressSequentially(text, delay=30)
            await asyncio.sleep(0.8)

            logger_ctrl.info(f"type_text: ✓ УСПЕШНО ввёл текст в {selector}")

            await self._wait_for_stable()
            return ActionResult(success=True, message=f"Ввёл текст в {selector!r}")

        except Exception as e:
            logger_ctrl.error(f"type_text FAILED для {selector}: {e}")

            # Fallback через keyboard (работает почти всегда)
            try:
                await self.page.keyboard.type(text)
                await asyncio.sleep(1.0)
                logger_ctrl.info("type_text: использован keyboard fallback")
                return ActionResult(success=True, message=f"Ввёл текст (keyboard fallback) в {selector!r}")
            except Exception as fallback_error:
                return ActionResult(
                    success=False,
                    message=f"Ошибка ввода в {selector!r}",
                    error=str(fallback_error)
                )

    async def scroll(self, direction: str, amount: int = 300) -> ActionResult:
        try:
            delta = amount if direction == "down" else -amount
            await self.page.evaluate(f"window.scrollBy(0, {delta})")
            await asyncio.sleep(0.4)
            return ActionResult(success=True, message=f"Прокрутил {direction} на {amount}px")
        except Exception as e:
            return ActionResult(success=False, message="Ошибка скролла", error=str(e))

    async def press_key(self, key: str) -> ActionResult:
        try:
            await self.page.keyboard.press(key)
            await self._wait_for_stable()
            return ActionResult(success=True, message=f"Нажал {key}")
        except Exception as e:
            return ActionResult(success=False, message=f"Ошибка нажатия {key}", error=str(e))

    async def select_option(self, selector: str, value: str) -> ActionResult:
        try:
            element = await self._resolve_element(selector)
            if element is None:
                return ActionResult(success=False, message=f"Select не найден: {selector!r}", error="Not found")
            await element.select_option(value=value)
            await self._wait_for_stable()
            return ActionResult(success=True, message=f"Выбрал '{value}' в {selector!r}")
        except Exception as e:
            return ActionResult(success=False, message=f"Ошибка select", error=str(e))

    async def hover(self, selector: str) -> ActionResult:
        try:
            element = await self._resolve_element(selector)
            if element is None:
                return ActionResult(success=False, message=f"Элемент не найден: {selector!r}", error="Not found")
            await element.hover()
            await asyncio.sleep(0.5)
            return ActionResult(success=True, message=f"Навёл курсор на {selector!r}")
        except Exception as e:
            return ActionResult(success=False, message=f"Ошибка hover", error=str(e))

    async def go_back(self) -> ActionResult:
        try:
            pages = self._context.pages if self._context else []

            # Если вкладок больше одной — закрываем текущую и переключаемся на предыдущую
            if len(pages) > 1:
                current = self._page
                # Берём предыдущую вкладку (обычно та что открыла текущую)
                other_pages = [p for p in pages if p != current]
                prev_page = other_pages[-1]
                await current.close()
                self._page = prev_page
                await self._wait_for_stable()
                logger_ctrl.info(f"go_back: закрыл вкладку, переключился на {prev_page.url!r}")
                return ActionResult(success=True, message="Закрыл вкладку, вернулся назад", new_url=self._page.url)

            # Одна вкладка — обычный go_back
            await self.page.go_back(wait_until="domcontentloaded", timeout=10_000)
            await self._wait_for_stable()
            return ActionResult(success=True, message="Перешёл назад", new_url=self.page.url)
        except Exception as e:
            return ActionResult(success=False, message="Ошибка go_back", error=str(e))

    async def get_element_text(self, selector: str) -> str:
        try:
            if selector == "page":
                return await self.page.inner_text("body")
            element = await self._resolve_element(selector)
            if element:
                return await element.inner_text()
            return ""
        except Exception:
            return ""

    # ── Разрешение элементов ──────────────────────────────────────────────────

    async def _resolve_element(self, selector: str):
        if not selector:
            logger_ctrl.warning("_resolve_element: пустой selector")
            return None

        selector = selector.strip()

        # Убираем скобки: [4] → 4
        bracket_match = re.match(r'^\[(\d+)\]', selector)
        if bracket_match:
            selector = bracket_match.group(1)
            logger_ctrl.info(f"_resolve_element: распарсил индекс → '{selector}'")

        logger_ctrl.info(f"_resolve_element: пришло от LLM → '{selector}'")

        # 1. По индексу
        if selector.isdigit():
            idx = int(selector)
            node = self._a11y_index.get(idx)
            if node:
                logger_ctrl.info(f"_resolve_element: найден по индексу [{idx}]")
                el = await self._find_by_role_and_name(node.role, node.name)
                return el

        # 2. Fuzzy resolver (главный путь)
        if self._resolver is None:
            logger_ctrl.error("_resolve_element: self._resolver is None! (не инициализирован)")
        else:
            best_node = self._resolver.resolve(selector)
            if best_node:
                el = await self._find_by_role_and_name(best_node.role, best_node.name)
                if el:
                    return el
                else:
                    logger_ctrl.warning("_resolve_element: node найден, но Playwright-элемент не получен")

        # 3. Fallback
        logger_ctrl.info("_resolve_element: fallback на старые Playwright-стратегии")
        return await self._find_by_text_strategies(selector)

    async def _find_by_role_and_name(self, role: str, name: str):
        """Ищет элемент по accessibility role + name."""
        playwright_roles = {
            "button": "button", "link": "link", "textbox": "textbox",
            "searchbox": "searchbox", "combobox": "combobox",
            "checkbox": "checkbox", "radio": "radio",
            "menuitem": "menuitem", "tab": "tab", "option": "option",
            "heading": "heading",
            # listitem намеренно убран — Playwright не фильтрует listitem по name
        }
        pw_role = playwright_roles.get(role)
        logger_ctrl.info(f"_find_by_role_and_name: role='{role}' name='{name}' pw_role='{pw_role}'")
        try:
            _ = self.page.url
        except Exception:
            # Страница умерла — берём первую живую вкладку
            if self._context:
                pages = [p for p in self._context.pages if not p.is_closed()]
                if pages:
                    self._page = pages[-1]
                    logger_ctrl.warning(f"_find_by_role_and_name: переключился на живую вкладку {self._page.url}")

        name_first_line = name.split('\n')[0].strip()
        # Берём первые ~6 слов для надёжного частичного совпадения
        name_short = ' '.join(name_first_line.split()[:6])

        # Для listitem (письма в почте, карточки в списках) — ищем по тексту внутри
        if role == "listitem":
            return await self._find_listitem_by_text(name_short or name_first_line)

        if role == "link":
            # Сначала пробуем точное совпадение
            locator = self.page.get_by_role("link", name=name_first_line)
            count = await locator.count()
            logger_ctrl.info(f"_find_by_role_and_name[link]: точный поиск '{name_first_line[:50]}...' → найдено {count}")

            if count > 0:
                link_el = locator.first
                # Проверяем, кликабелен ли сам link
                if await self._is_clickable(link_el):
                    logger_ctrl.info("_find_by_role_and_name[link]: возвращаем clickable link")
                    return link_el
                # Ищем родительский контейнер
                parent = link_el.locator('xpath=ancestor::li|ancestor::article|ancestor::*[@role="listitem"]')
                if await parent.count() > 0:
                    logger_ctrl.info("_find_by_role_and_name: используем родительский контейнер вместо link")
                    return parent.first

            # Если точное совпадение не найдено — ищем по частичному тексту
            logger_ctrl.info(f"_find_by_role_and_name[link]: пробуем частичный поиск по '{name_short}'")
            all_links = self.page.get_by_role("link")
            links_list = await all_links.all()
            for link in links_list:
                try:
                    text = await link.inner_text()
                    if name_short.lower() in text.lower() or name_first_line.lower() in text.lower():
                        logger_ctrl.info(f"_find_by_role_and_name[link]: найдено частичное совпадение: '{text[:50]}...'")
                        if await self._is_clickable(link):
                            return link
                        # Пробуем найти родителя
                        parent = link.locator('xpath=ancestor::li|ancestor::article|ancestor::*[@role="listitem"]')
                        if await parent.count() > 0:
                            return parent.first
                except Exception as e:
                    logger_ctrl.debug(f"_find_by_role_and_name[link]: ошибка при проверке текста: {e}")
                    continue

            # Fallback: ищем по любому тексту содержащему название ресторана
            short_name = name_first_line.split()[0] if name_first_line else ""  # Например "ROSTIC'S"
            if short_name:
                logger_ctrl.info(f"_find_by_role_and_name[link]: fallback поиск по '{short_name}'")
                try:
                    loc = self.page.locator(f'a:has-text("{short_name}"), [role="link"]:has-text("{short_name}")')
                    if await loc.count() > 0:
                        el = loc.first
                        logger_ctrl.info(f"_find_by_role_and_name[link]: найдено через has-text")
                        return el
                except Exception as e:
                    logger_ctrl.debug(f"_find_by_role_and_name[link]: fallback ошибка {e}")
        if pw_role:
            try:
                # Сначала ищем внутри диалога
                dialog = self.page.locator('[role="dialog"]')
                if await dialog.count() > 0:
                    locator = dialog.get_by_role(pw_role, name=name_first_line)
                    if await locator.count() > 0:
                        return locator.first

                # Точный поиск по полному имени
                locator = self.page.get_by_role(pw_role, name=name, exact=True)
                if await locator.count() > 0:
                    return locator.first

                # Поиск по первой строке
                locator = self.page.get_by_role(pw_role, name=name_first_line, exact=True)
                if await locator.count() > 0:
                    return locator.first

                # Нечёткий по первой строке
                locator = self.page.get_by_role(pw_role, name=name_first_line)
                if await locator.count() > 0:
                    return locator.first

            except Exception as e:
                logger_ctrl.error(f"_find_by_role_and_name: exception={e}")

        return await self._find_by_text_strategies(name_first_line)

    async def _is_clickable(self, locator) -> bool:
        try:
            if not await locator.is_visible(timeout=500):
                return False
            box = await locator.bounding_box()
            if box and box['width'] > 0 and box['height'] > 0:
                # Проверяем, не перекрыт ли элемент
                is_covered = await locator.evaluate("""
                    (el) => {
                        const rect = el.getBoundingClientRect();
                        const x = rect.left + rect.width/2;
                        const y = rect.top + rect.height/2;
                        const topEl = document.elementFromPoint(x, y);
                        return topEl !== el && !el.contains(topEl);
                    }
                """)
                return not is_covered
        except:
            pass
        return False
    async def _find_listitem_by_text(self, text: str):
        """
        Специальный поиск для listitem (письма в почте, карточки).
        Ищет [role=listitem] содержащий нужный текст и кликает по нему
        через JS координаты центра — надёжнее чем Playwright click для SPA.
        """
        if not text:
            return None

        # Экранируем текст для JS (убираем кавычки)
        text_escaped = text.replace("'", "\\'").replace('"', '\\"')[:80]

        try:
            # Найти listitem по частичному тексту через JS, вернуть его bounding rect
            result = await self.page.evaluate(f"""
                () => {{
                    const items = document.querySelectorAll('[role="listitem"]');
                    for (const item of items) {{
                        const t = (item.innerText || item.textContent || '').replace(/\\s+/g, ' ').trim();
                        if (t.toLowerCase().includes('{text_escaped.lower()}')) {{
                            const rect = item.getBoundingClientRect();
                            if (rect.width > 0 && rect.height > 0 && rect.top >= 0 && rect.top < window.innerHeight) {{
                                return {{
                                    x: rect.left + rect.width / 2,
                                    y: rect.top + rect.height / 2,
                                    found: true
                                }};
                            }}
                        }}
                    }}
                    return {{ found: false }};
                }}
            """)

            if result and result.get("found"):
                x, y = result["x"], result["y"]
                logger_ctrl.info(f"_find_listitem_by_text: найден listitem по тексту '{text[:50]}' → координаты ({x:.0f}, {y:.0f})")
                # Возвращаем специальный объект-прокси для координатного клика
                return _CoordClickTarget(self.page, x, y)

        except Exception as e:
            logger_ctrl.error(f"_find_listitem_by_text: JS ошибка: {e}")

        # Fallback — попробовать через has-text локатор
        try:
            short = text[:50]
            loc = self.page.locator(f'[role="listitem"]').filter(has_text=short)
            if await loc.count() > 0:
                logger_ctrl.info(f"_find_listitem_by_text: fallback has-text для '{short}'")
                return loc.first
        except Exception as e:
            logger_ctrl.debug(f"_find_listitem_by_text: fallback упал: {e}")

        return None

    async def _find_by_text_strategies(self, text: str):
        """Ищет элемент по тексту через несколько стратегий."""
        # 1. get_by_label (для полей ввода)
        try:
            loc = self.page.get_by_label(text, exact=True)
            if await loc.count() > 0 and await loc.first.is_visible(timeout=500):
                return loc.first
        except Exception:
            pass

        # 2. get_by_placeholder
        try:
            loc = self.page.get_by_placeholder(text, exact=True)
            if await loc.count() > 0 and await loc.first.is_visible(timeout=500):
                return loc.first
        except Exception:
            pass

        # 3. get_by_role с именем
        for role in ("button", "link", "menuitem", "tab", "option"):
            try:
                loc = self.page.get_by_role(role, name=text, exact=True)  # type: ignore[arg-type]
                if await loc.count() > 0 and await loc.first.is_visible(timeout=300):
                    return loc.first
            except Exception:
                pass

        # 4. get_by_text точное совпадение
        try:
            loc = self.page.get_by_text(text, exact=True)
            if await loc.count() > 0 and await loc.first.is_visible(timeout=500):
                return loc.first
        except Exception:
            pass

        # 5. get_by_text частичное
        try:
            short = text[:60]
            loc = self.page.get_by_text(short)
            if await loc.count() > 0:
                for i in range(min(await loc.count(), 5)):
                    el = loc.nth(i)
                    try:
                        if await el.is_visible(timeout=300):
                            return el
                    except Exception:
                        continue
        except Exception:
            pass

        # 6. aria-label / placeholder частичное
        try:
            short = text[:50]
            for attr in ("aria-label", "placeholder", "title", "alt"):
                loc = self.page.locator(f'[{attr}*="{short}"]')
                if await loc.count() > 0 and await loc.first.is_visible(timeout=300):
                    return loc.first
        except Exception:
            pass

        try:
            short = text.split('\n')[0][:60]
            loc = self.page.locator(f'[role="listitem"]:has-text("{short}")')
            if await loc.count() > 0 and await loc.first.is_visible(timeout=300):
                return loc.first
        except Exception:
            pass

        return None
    # loc
    async def get_local_context(self, selector: str, context_size: int = 3) -> str:
        """Возвращает не весь page, а только контекст вокруг конкретного элемента."""
        try:
            element = await self._resolve_element(selector)
            if not element:
                return await self.get_element_text(selector)

            # Берём родительский контейнер + соседей
            result = await element.evaluate(
                f"""(el) => {{
                    let nodes = [];
                    let current = el;
                    // Сам элемент
                    nodes.push(el.outerHTML);

                    // Родительский контейнер (обычно карточка вакансии, блок и т.д.)
                    let parent = el.parentElement;
                    if (parent) nodes.push(parent.outerHTML);

                    // Соседние элементы (до и после)
                    for (let i = 1; i <= {context_size}; i++) {{
                        if (parent) {{
                            const prev = parent.previousElementSibling;
                            const next = parent.nextElementSibling;
                            if (prev) nodes.push(prev.outerHTML);
                            if (next) nodes.push(next.outerHTML);
                        }}
                    }}
                    return nodes.join('\\n\\n---\\n\\n');
                }}"""
            )
            return result[:15000]  # жёсткий лимит
        except Exception as e:
            print(f"Local context error: {e}")
            return await self.get_element_text(selector)
    # ── Наблюдение ────────────────────────────────────────────────────────────

    async def get_page_context(self) -> PageContext:
        url = self.page.url
        title = await self.page.title()
        screenshot_b64 = await self._take_screenshot()
        a11y_nodes = await self._get_a11y_nodes()
        scroll_position = await self._get_scroll_position()

        # Обновляем индекс для резолвера
        self._a11y_index = {node.index: node for node in a11y_nodes}
        self._resolver = A11yResolver(self._a11y_index)
        return PageContext(
            url=url,
            title=title,
            screenshot_b64=screenshot_b64,
            a11y_nodes=a11y_nodes,
            scroll_position=scroll_position,
        )

    # ── Скриншот ──────────────────────────────────────────────────────────────

    async def _take_screenshot(self) -> str:
        raw_bytes = await self.page.screenshot(type="png", full_page=False)
        img = Image.open(io.BytesIO(raw_bytes))
        if img.width > SCREENSHOT_WIDTH or img.height > SCREENSHOT_HEIGHT:
            img.thumbnail((SCREENSHOT_WIDTH, SCREENSHOT_HEIGHT), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        return base64.b64encode(buf.getvalue()).decode()

    # ── Accessibility tree ────────────────────────────────────────────────────

    async def _get_a11y_nodes(self) -> list[A11yNode]:
        try:
            js_script = """
            () => {
                const nodes = [];
                let index = 0;

                const viewportHeight = window.innerHeight;
                const scrollY = window.scrollY;

                const isVisibleInViewport = (el) => {
                    if (!el) return false;
                    const rect = el.getBoundingClientRect();
                    return rect.top < viewportHeight && 
                           rect.bottom > 0 &&
                           rect.width > 0 && 
                           rect.height > 0;
                };

                const isVisible = (el) => {
                    if (!el || el.offsetParent === null) return false;
                    const style = window.getComputedStyle(el);
                    return style.display !== 'none' &&
                           style.visibility !== 'hidden' &&
                           parseFloat(style.opacity) > 0.01;
                };

                let root = document.body;
                const modal = document.querySelector('[role="dialog"], [aria-modal="true"]');
                if (modal && isVisible(modal)) root = modal;

                const candidates = root.querySelectorAll(
                    'a, button, input, textarea, select, [role="button"], [role="link"], ' +
                    '[role="textbox"], [role="searchbox"], [role="combobox"], [role="checkbox"], ' +
                    '[role="radio"], [role="menuitem"], [role="tab"], [role="option"], ' +
                    '[aria-label], [placeholder], ' +
                    '[role="listitem"], [role="row"], [role="gridcell"]' 
                );

                for (const el of candidates) {
                    if (!isVisible(el) || !isVisibleInViewport(el)) continue;

                    let role = el.getAttribute('role') || '';
                    if (!role) {
                        const tag = el.tagName.toLowerCase();
                        if (tag === 'a') role = 'link';
                        else if (tag === 'button') role = 'button';
                        else if (['input','textarea'].includes(tag)) {
                            const inputType = el.getAttribute('type') || '';
                            if (inputType === 'radio') role = 'radio';
                            else if (inputType === 'checkbox') role = 'checkbox';
                            else role = 'textbox';
                        }
                        else if (tag === 'select') role = 'combobox';
                    }

                    let labelText = '';
                    const labelledBy = el.getAttribute('aria-labelledby');
                    if (labelledBy) {
                        const ids = labelledBy.split(' ');
                        labelText = ids
                            .map(id => {
                                const el = document.getElementById(id);
                                return el ? (el.innerText || el.textContent || '').trim() : '';
                            })
                            .filter(Boolean)
                            .join(' ');
                    }
                    
                    // ========= БЕЗОПАСНАЯ ОЧИСТКА (без ошибок regexp) =========
                    let rawName = (el.innerText || el.textContent || '').trim();

                    // Разбиваем на слова и собираем обратно (самый безопасный способ)
                    rawName = rawName
                        .split(/[\\n\\r\\t\\f\\v]+/)  // разбиваем по переносам и табуляциям
                        .map(part => part.trim())
                        .filter(part => part.length > 0)
                        .join(' ');

                    // Убираем множественные пробелы простым способом
                    rawName = rawName.replace(/ +/g, ' ');

                    // Убираем невидимые символы через replace с обычной строкой
                    const invisibleChars = ['\\u200b', '\\u200c', '\\u200d', '\\ufeff', '\\u00a0'];
                    for (const ch of invisibleChars) {
                        rawName = rawName.split(ch).join(' ');
                    }

                    rawName = rawName.trim();
                    // =======================================================
                    let associatedLabel = '';
                    if (el.id) {
                        const label = document.querySelector(`label[for="${el.id}"]`);
                        if (label) associatedLabel = (label.innerText || label.textContent || '').trim();
                    }
                    const name = 
                        labelText ||
                        associatedLabel ||
                        el.getAttribute('aria-label') ||
                        el.getAttribute('placeholder') ||
                        el.getAttribute('alt') ||
                        el.getAttribute('title') ||
                        rawName.substring(0, 160) ||
                        el.value || '';

                    if (name && name.trim()) {
                        nodes.push({
                            role: role || el.tagName.toLowerCase(),
                            name: name.trim(),
                            value: el.value || null,
                            disabled: el.disabled || el.getAttribute('aria-disabled') === 'true',
                            level: parseInt(el.getAttribute('aria-level') || '0')
                        });
                    }
                }

                // Убираем дубликаты
                const unique = [];
                const seen = new Set();
                for (const n of nodes) {
                    const key = `${n.role}|${n.name}`;
                    if (!seen.has(key)) {
                        seen.add(key);
                        unique.push(n);
                    }
                }

                return unique.slice(0, 120);
            }
            """

            raw_nodes = await self.page.evaluate(js_script)

            nodes: list[A11yNode] = []
            for i, item in enumerate(raw_nodes):
                nodes.append(A11yNode(
                    index=i,
                    role=item["role"],
                    name=item["name"],
                    value=item.get("value"),
                    disabled=item.get("disabled", False),
                    level=item.get("level", 0),
                ))

            return nodes

        except Exception as e:
            print(f"⚠️ A11y collection error: {e}")
            return []

    def _collect_a11y(self, node: dict, result: list[dict]) -> None:
        """Рекурсивно собирает a11y-узлы в плоский список."""
        role = node.get("role", "")
        name = (node.get("name") or "").strip()

        if role in RELEVANT_ROLES and name:
            result.append({
                "role": role,
                "name": name[:120],
                "value": node.get("value"),
                "disabled": node.get("disabled", False),
                "level": node.get("level", 0),
            })

        for child in node.get("children", []):
            self._collect_a11y(child, result)

    # ── Scroll / stable ───────────────────────────────────────────────────────

    async def _get_scroll_position(self) -> dict:
        return await self.page.evaluate("""() => ({
            x: window.scrollX,
            y: window.scrollY,
            max_y: Math.max(0, document.documentElement.scrollHeight - window.innerHeight),
            viewport_height: window.innerHeight
        })""")

    async def _wait_for_stable(self, timeout: float = 3.0) -> None:
        try:
            await self.page.wait_for_load_state("networkidle", timeout=int(timeout * 1000))
        except Exception:
            pass
        # Ждём стабилизации URL (важно для SPA с hash-навигацией, например Яндекс.Почта)
        prev_url = self.page.url
        for _ in range(6):
            await asyncio.sleep(0.2)
            cur_url = self.page.url
            if cur_url != prev_url:
                logger_ctrl.info(f"_wait_for_stable: URL изменился → {cur_url!r}")
                prev_url = cur_url
                await asyncio.sleep(0.3)
                break
        await asyncio.sleep(0.3)
