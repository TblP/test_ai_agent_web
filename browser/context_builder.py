from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from browser.controller import PageContext


def build_system_prompt(
    task: str,
    task_memory: str = "",
    current_subgoal: str = "",
    loop_mode: bool = False,
) -> str:
    memory_block = f"<memory>\n{task_memory}\n</memory>" if task_memory else "<memory>Плана пока нет.</memory>"

    loop_block = "\n### ⛔ ВЫХОД ИЗ ЦИКЛА\nТы повторяешь действие. Немедленно вызови complete_current_subgoal." if loop_mode else ""

    return f"""Ты — веб-агент, который **строго следует плану**.

<task>{task}</task>

{memory_block}
<current_subgoal>{current_subgoal}</current_subgoal>
{loop_block}

**ПРАВИЛА (никогда не нарушай):**
1. План в <memory> — это твой главный документ. Не засоряй его сырыми текстами и длинными логами.
2. После каждого полезного действия (click, type_text, navigate и т.д.) **обязательно** вызывай `complete_current_subgoal`.
3. Если нужно прочитать вакансию — используй `read_content`, но не копируй весь текст в память.
4. После `type_text` в поиск сразу делай `press_key` с "Enter".
5. Никогда не повторяй одно и то же действие больше 1 раза без `complete_current_subgoal`.
6. Если список интерактивных элементов ПУСТОЙ — обязательно вызови scroll(down) 
   или navigate чтобы дождаться загрузки страницы. НИКОГДА не кликай по тексту 
   если не видишь элементов в списке выше.
7. В почтовых сервисах (Яндекс.Почта, Gmail) письмо открывается в панели справа — 
   URL страницы может НЕ меняться или меняться только hash (#). Это НОРМАЛЬНО.
   После клика по письму сразу вызывай `complete_current_subgoal`, затем читай через `read_content(selector="page")`.
8. Никогда не кликай по одному письму дважды. Один клик = письмо открыто.
   Если письмо уже открыто — используй `read_content` или действуй дальше по плану.
9. Кнопки действий с письмом (Удалить, Переслать, Архивировать) появляются 
   в верхней панели после того как письмо выбрано/открыто. Ищи их там.
10. Некоторые письма в почте могут быть сгруппированы (например, несколько писем от одного отправителя).
    При клике на такое письмо группа РАСКРЫВАЕТСЯ — показываются отдельные письма внутри.
    Если ты видишь сообщение "Группа элементов раскрыта" — следующий шаг: выбери конкретное письмо внутри группы по его номеру [N].
    НЕ кликай повторно на тот же элемент группы — это снова свернёт/развернёт группу.
Выводи **только** tool call."""

logger = logging.getLogger("agent.cnt_builder")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
def build_observation_messages(
        context: "PageContext",
        task: str,
        step_history: list[dict],
        force_action_hint: Optional[str] = None,
) -> list[dict]:
    """
    Формирует сообщения для LLM.

    Принцип минимализма:
    - Последние 3 шага (не вся история) — только "что я только что делал"
    - Скриншот + URL + скролл
    - Опциональная подсказка (при выходе из цикла)
    """
    messages = []

    # Последние шаги — только для понимания "что я только что делал"
    if step_history:
        recent_text = _format_recent_steps(step_history)
        messages.append({
            "role": "assistant",
            "content": f"[Последние действия]\n{recent_text}",
        })

    # Определяем последнее действие которое ещё не зафиксировано в плане
    unfixed = None
    if step_history:
        last = step_history[-1]
        if last.get("action") not in ("complete_current_subgoal", "update_plan"):
            unfixed = last

    observation = _format_observation(context, force_action_hint, unfixed)
    logger.info(f"build_observation_messages: last step = {step_history[-1] if step_history else None}, unfixed = {unfixed}")
    content: list[dict] = [
        {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/png;base64,{context.screenshot_b64}",
                "detail": "high",
            },
        },
        {"type": "text", "text": observation},
    ]

    messages.append({"role": "user", "content": content})
    return messages


def _format_observation(context: "PageContext", hint: Optional[str] = None, unfixed: Optional[dict] = None) -> str:
    scroll = context.scroll_position
    max_y = scroll.get("max_y", 0)
    cur_y = scroll.get("y", 0)
    pct = int(100 * cur_y / max_y) if max_y > 0 else 0

    scroll_warn = "\n⚠️ Страница почти полностью прокручена." if pct >= 85 else "\n⚠️ Прокручено >60% — кликай, если видишь нужное."

    a11y_text = context.a11y_text()
    a11y_section = ""
    if a11y_text and a11y_text != "(нет интерактивных элементов — возможно страница ещё загружается или нужно прокрутить)":
        a11y_section = f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    ДОСТУПНЫЕ ИНТЕРАКТИВНЫЕ ЭЛЕМЕНТЫ                          ║
║                    (ИСПОЛЬЗУЙ ТОЛЬКО НОМЕРА [N] !)                          ║
╚══════════════════════════════════════════════════════════════════════════════╝
{a11y_text}
"""

    unfixed_block = ""
    if unfixed:
        action = unfixed.get("action", "?")
        result = unfixed.get("result", "")[:80]
        unfixed_block = (
            f"\n⚠️ ПОСЛЕДНЕЕ ДЕЙСТВИЕ ЕЩЁ НЕ ЗАФИКСИРОВАНО В ПЛАНЕ: {action} → {result}\n"
            "Если его результат виден на странице — вызови complete_current_subgoal ПЕРВЫМ.\n"
        )

    hint_block = f"\n\n{hint}" if hint else ""

    return f"""--- ТЕКУЩАЯ СТРАНИЦА ---
URL: {context.url}
Title: {context.title}
Прокрутка: {cur_y}/{max_y}px ({pct}%){scroll_warn}
{unfixed_block} 

{a11y_section}Скриншот выше.

**КРИТИЧЕСКОЕ ПРАВИЛО:**
Для click / type_text / hover используй **только** формат `[N]`, где N — номер из списка выше.
НЕ копируй полный текст письма или длинные названия!
Обращай внимание, на то что могут быть вложенные элементы и кликом ты просто раскроешь подсписок с ними!
{hint_block}"""



def _format_recent_steps(steps: list[dict]) -> str:
    """
    Форматирует последние N шагов максимально кратко.
    Цель: агент понимает "что я только что делал", не перегружая контекст.
    """
    lines = []
    for s in steps:
        action = s.get("action", "?")
        args = s.get("args", {})
        ok = "✓" if s.get("success") else "✗"
        url = s.get("url", "")[:50]

        # Самое важное из аргументов
        arg_summary = ""
        if "element_description" in args:
            arg_summary = f" «{args['element_description'][:50]}»"
        elif "url" in args:
            arg_summary = f" {args['url'][:50]}"
        elif "text" in args:
            arg_summary = f" «{args['text'][:30]}»"

        result = s.get("result", "")[:80]
        lines.append(f"{ok} {action}{arg_summary} [{url}] → {result}")

    return "\n".join(lines)