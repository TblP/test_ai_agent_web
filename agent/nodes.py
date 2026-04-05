"""
agent/nodes.py
Узлы LangGraph графа.

Архитектура памяти:
- task_memory = структурированный план + лог КОНКРЕТНЫХ достижений (URLs, названия)
- В LLM передаётся: план (memory) + текущий шаг + скриншот + последние 3 шага
- Полная история шагов (steps[]) используется ТОЛЬКО для детектора цикла и отчёта
"""
from __future__ import annotations

import asyncio
import json
import os
import logging
import re
from openai import AsyncOpenAI
from langgraph.types import interrupt
from agent.state import AgentState, StepRecord
from agent.tools import BROWSER_TOOLS, ToolExecutor
from browser.context_builder import build_observation_messages, build_system_prompt
from browser.session import get_session
from browser.controller import A11yNode

logger = logging.getLogger("agent.nodes")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)

MAX_STEPS = int(os.getenv("MAX_STEPS", "100"))

_llm: AsyncOpenAI | None = None

def get_llm() -> AsyncOpenAI:
    global _llm
    if _llm is None:
        _llm = AsyncOpenAI(
            base_url=os.getenv("OLLAMA_BASE_URL", "https://openai.bothub.chat/v1"),
            api_key=os.getenv("OPENROUTER_API_KEY"))
    return _llm

MODEL = os.getenv("OLLAMA_MODEL", "qwen3.6-plus:free")

DESTRUCTIVE_KEYWORDS = {
    "delete", "remove", "удалить", "удаление",
    "pay", "оплатить", "оплата", "payment",
    "send", "отправить", "submit",
    "confirm", "подтвердить",
}


# ── observe ───────────────────────────────────────────────────────────────────

async def observe(state: AgentState) -> dict:
    browser = await get_session()
    context = await browser.get_page_context()
    logger.info(f"observe: url={context.url!r}, a11y_nodes={len(context.a11y_nodes)}")
    logger.info("=== A11Y TREE SENT TO LLM (полный список элементов) ===")
    a11y_full = context.a11y_text()
    if a11y_full:
        logger.info(a11y_full)
    else:
        logger.info("(a11y tree пустой)")
    logger.info("=== END A11Y TREE ===\n")

    # Сбрасываем флаг force_observe после выполнения observe
    return {
        "current_url":    context.url,
        "current_title":  context.title,
        "screenshot_b64": context.screenshot_b64,
        "a11y_text":      context.a11y_text(),
        "_scroll":        context.scroll_position,
        "_a11y_nodes": [
            {"index": n.index, "role": n.role, "name": n.name,
             "value": n.value, "disabled": n.disabled, "level": n.level}
            for n in context.a11y_nodes
        ],
        "steps":          state.get("steps", []),
        "status":         state.get("status", "running"),
        "step_count":     state.get("step_count", 0),
        "force_observe":  False,  # Сброс флага после получения нового снимка
    }


# ── Детектор цикла ────────────────────────────────────────────────────────────

def _detect_loop(steps: list, window: int = 8) -> tuple[bool, str]:
    """Детектор циклов с учётом группированных элементов (письма в почте)."""
    if len(steps) < 3:
        return False, ""

    recent = steps[-window:]

    # 🔥 Специальная проверка для кликов по одному элементу
    if recent[-1]["action"] == "click":
        last_desc = recent[-1].get("args", {}).get("element_description", "")
        same_clicks = [
            s for s in recent
            if s["action"] == "click"
               and s.get("args", {}).get("element_description", "") == last_desc  # только одинаковые!
        ]

        # Проверяем, есть ли в результатах признак раскрытой группы
        group_expanded_in_recent = any(
            "группа" in s.get("result", "").lower() or "раскрыт" in s.get("result", "").lower()
            for s in recent[-3:]
        )

        # 🔥 ВАЖНО: Если группа была раскрыта — НЕ считаем это зацикливанием,
        # если агент ещё не успел выбрать элемент внутри группы.
        # Даём до 7 попыток (вместо 3-5) чтобы агент увидел новые элементы и выбрал конкретный.
        threshold = 7 if group_expanded_in_recent else 3

        if len(same_clicks) >= threshold:
            if group_expanded_in_recent:
                return True, f"Клик по '{last_desc[:50]}...' раскрыл группу, но агент не выбирает элемент внутри ×{len(same_clicks)}"
            else:
                return True, f"Клик по '{last_desc[:50]}...' не даёт видимого результата ×{len(same_clicks)}"

    # Стандартная логика (для других действий)
    actions = [s["action"] for s in recent]
    # Используем полный URL включая hash (важно для Яндекс.Почты и других SPA)
    urls = [s.get("url", "") for s in recent]

    last_action, last_url = actions[-1], urls[-1]
    last_desc = recent[-1].get("args", {}).get("element_description", "") if recent else ""
    streak = sum(
        1 for s in reversed(recent)
        if s["action"] == last_action
        and s.get("url", "") == last_url
        and s.get("args", {}).get("element_description", "") == last_desc
    )
    threshold = 5 if last_action in ("scroll", "click") else 3
    if streak >= threshold:
        return True, f"'{last_action}' × {streak} раз на одном URL"

    return False, ""


# ── think ─────────────────────────────────────────────────────────────────────

async def think(state: AgentState) -> dict:
    try:
        step            = state.get("step_count", 0)
        memory          = state.get("task_memory", "")
        current_subgoal = state.get("current_subgoal", "Начать выполнение задачи")
        url             = state.get("current_url", "")
        steps           = state.get("steps", [])

        logger.info(f"think: step={step}, url={url!r}")
        _log_plan_state(
            memory=memory,
            current_subgoal=current_subgoal,
            step=step,
            url=url
        )
        all_done = (
                "ПЛАН:" in memory
                and "— НЕ НАЧАТ" not in memory
                and "— В ПРОЦЕССЕ" not in memory
                and "ВЫПОЛНЕНО" in memory
        )
        if all_done:
            memory = memory + "\n\n✅ Все пункты плана выполнены. Твой следующий и единственный шаг — вызвать task_complete."
        # ── Детектор цикла ─────────────────────────────────────────────────────
        loop_detected, loop_reason = _detect_loop(steps, window=8)
        if loop_detected:
            logger.warning(f"think: LOOP [{loop_reason}]")
            return await _think_anti_loop(state, memory, current_subgoal, url, loop_reason)

        # ── Обычный вызов LLM ──────────────────────────────────────────────────
        ctx_stub = _make_page_context_stub(state)
        # Передаём только последние 3 шага — "что я только что делал"
        # Полная история не нужна: агент опирается на plan в memory
        messages = build_observation_messages(
            context=ctx_stub,
            task=state["task"],
            step_history=steps[-3:],
        )
        await asyncio.sleep(1.5)
        response = await get_llm().chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": build_system_prompt(
                    task=state["task"],
                    task_memory=memory,
                    current_subgoal=current_subgoal,
                )},
                *messages,
            ],
            tools=BROWSER_TOOLS,
            temperature=0.0,
            max_tokens=3000,
        )
        message = response.choices[0].message

        # ← ЗАЩИТА: LLM иногда не возвращает tool_call (rate limit, ошибка и т.д.)
        if not message.tool_calls or len(message.tool_calls) == 0:
            logger.warning("LLM не вернула tool_call → fallback на complete_current_subgoal")
            return {
                "pending_action": {
                    "tool_name": "complete_current_subgoal",
                    "tool_args": {"summary": "LLM не вернула действие — продолжаем"},
                    "reasoning": "llm_fallback_no_tool_call",
                },
                "task_memory": memory,
                "current_subgoal": current_subgoal,
            }
        tc        = response.choices[0].message.tool_calls[0]
        tool_name = tc.function.name
        tool_args = json.loads(tc.function.arguments)

        logger.info(f"think: tool={tool_name!r}")

        updated_memory  = _update_memory(memory, tool_name, tool_args, step, url)
        updated_subgoal = current_subgoal
        if tool_name == "update_plan":
            updated_subgoal = tool_args.get("current_subgoal", current_subgoal)
        elif tool_name == "complete_current_subgoal":
            updated_subgoal = current_subgoal

        return {
            "pending_action":  {"tool_name": tool_name, "tool_args": tool_args, "reasoning": ""},
            "task_memory":     updated_memory,
            "current_subgoal": updated_subgoal,
        }

    except Exception as e:
        logger.exception(f"think crashed: {e}")
        return {"status": "error", "error": f"think crashed: {e}"}


async def _think_anti_loop(
    state: AgentState,
    memory: str,
    current_subgoal: str,
    url: str,
    loop_reason: str,
) -> dict:
    """Отдельная логика выхода из цикла."""
    steps     = state.get("steps", [])
    last_action = steps[-1]["action"] if steps else ""

    loop_note = (
        f"\n\n🚨 ЦИКЛ: {loop_reason}\n"
        "Ты застрял. Возможные причины:\n"
        "  а) Клик не открывает новую страницу (элемент открывает панель на той же странице)\n"
        "  б) Задача уже выполнена, но ты не вызвал complete_current_subgoal\n"
        "  в) Нужно другое действие\n"
        "ДЕЙСТВУЙ: вызови complete_current_subgoal или navigate на другой URL."
    )
    enriched = (memory + loop_note)[-3200:]

    ctx_stub = _make_page_context_stub(state)

    messages = build_observation_messages(
        context=ctx_stub,
        task=state["task"],
        step_history=[],  # чистый контекст при выходе из цикла
        force_action_hint=(
            f"⛔ Запрещено: {last_action} (именно это действие зациклено).\n"
            "✅ Выбери: complete_current_subgoal / navigate (другой URL) / task_complete."
        ),
    )

    try:
        await asyncio.sleep(1.5)
        response = await get_llm().chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": build_system_prompt(
                    task=state["task"],
                    task_memory=enriched,
                    current_subgoal=current_subgoal,
                    loop_mode=True,
                )},
                *messages,
            ],
            tools=BROWSER_TOOLS,
            temperature=0.0,
            max_tokens=1000,
        )
        tc        = response.choices[0].message.tool_calls[0]

        message = response.choices[0].message
        if not message.tool_calls or len(message.tool_calls) == 0:
            logger.warning("anti-loop: LLM не вернула tool_call → fallback complete")
            tool_name = "complete_current_subgoal"
            tool_args = {"summary": f"Вышел из цикла на {url[:60]}"}
        else:
            tc = message.tool_calls[0]
            tool_name = tc.function.name
            tool_args = json.loads(tc.function.arguments)
        # Если LLM снова выбрал то же действие — форсируем complete
        if tool_name == last_action:
            # Не завершаем шаг — просто переходим на другой URL или скроллим
            tool_name = "navigate"
            tool_args = {"url": url}  # перезагрузить текущую страницу
            logger.warning(f"anti-loop: принудительный navigate для выхода из цикла")

        logger.info(f"think (anti-loop): tool={tool_name!r}")
        updated_memory = _update_memory(enriched, tool_name, tool_args, state.get("step_count", 0), url)
        return {
            "pending_action":  {"tool_name": tool_name, "tool_args": tool_args, "reasoning": "anti-loop"},
            "task_memory":     updated_memory,
            "current_subgoal": current_subgoal,
        }
    except Exception as e:
        logger.error(f"anti-loop LLM failed: {e}")
        return {
            "pending_action": {
                "tool_name": "complete_current_subgoal",
                "tool_args": {"summary": f"Вышел из цикла на {url[:60]}"},
                "reasoning": "anti-loop fallback",
            },
            "task_memory": enriched,
        }


def _update_memory(memory: str, tool_name: str, tool_args: dict, step: int, url: str) -> str:
    """Чистая версия — не засоряем план длинными текстами."""
    logger.info(f"✅ Memory updated after {tool_name}")

    if tool_name == "update_plan":
        return tool_args.get("full_plan", memory)

    if tool_name == "complete_current_subgoal":
        return memory

    # Для остальных действий — очень короткие отметки
    short_note = ""
    if tool_name == "navigate":
        short_note = f"→ Перешёл на сайт"
    elif tool_name == "click":
        desc = tool_args.get("element_description", "")[:50]
        short_note = f"→ Кликнул «{desc}»"
    elif tool_name == "type_text":
        short_note = f"→ Ввёл текст в поиск"
    elif tool_name == "read_content":
        short_note = f"→ Прочитал вакансию"

    if short_note and len(memory) < 3800:
        return memory + "\n" + short_note

    return memory


def _mark_plan_step_done(memory: str, summary: str, url: str) -> str:
    if not memory or "ПЛАН:" not in memory:
        return memory + f"\n✅ {summary}"

    lines = [line.rstrip() for line in memory.split("\n")]
    marked = False
    next_subgoal = None

    for i, line in enumerate(lines):
        if ("— В ПРОЦЕССЕ" in line or "— НЕ НАЧАТ" in line) and not marked:
            original = line.split("—", 1)[0].strip()
            new_line = f"{original} — ВЫПОЛНЕНО — {summary[:70]}"
            lines[i] = new_line
            marked = True
            continue

        if marked and "— НЕ НАЧАТ" in line:
            lines[i] = line.replace("— НЕ НАЧАТ", "— В ПРОЦЕССЕ")
            # ← Извлекаем текст следующего шага для subgoal
            next_subgoal = line.split("—", 1)[0].strip()
            # Убираем номер если есть: "3. Найти вакансии" → "Найти вакансии"
            next_subgoal = re.sub(r'^\d+\.\s*', '', next_subgoal).strip()
            break

    return "\n".join(lines), next_subgoal

def _log_plan_state(memory: str, current_subgoal: str, step: int, url: str = "") -> None:
    """Красивое логирование текущего состояния плана и памяти."""
    logger.info("=" * 80)
    logger.info(f"📍 STEP {step} | URL: {url[:80]}")
    logger.info(f"🎯 CURRENT SUBGOAL: {current_subgoal}")
    logger.info("📋 PLAN / MEMORY:")

    # Показываем только план (до первого большого блока) + последние действия
    if "ПЛАН:" in memory:
        plan_part = memory.split("→ click", 1)[0] if "→ click" in memory else memory
        logger.info(plan_part.strip()[:1200])  # первые 1200 символов плана
    else:
        logger.info(memory.strip()[:1000])

    if "→" in memory:
        actions = memory.count("→")
        logger.info(f"   ... + {actions} выполненных действий в памяти")
    logger.info("=" * 80)
# ── security_check ────────────────────────────────────────────────────────────

async def security_check(state: AgentState) -> dict:
    try:
        action    = state.get("pending_action") or {}
        tool_name = action.get("tool_name", "")
        tool_args = action.get("tool_args", {})

        logger.info(f"security_check: tool={tool_name!r} confirmed={action.get('confirmed')}")

        if not action:
            return {}

        # Уже подтверждено — пропускаем
        if action.get("confirmed"):
            logger.info("security_check: действие уже подтверждено")
            return {}

        if tool_name == "ask_user" and tool_args.get("is_destructive"):
            return {"status": "waiting_confirm"}
        if tool_name == "ask_user":
            return {"status": "waiting_input"}
        if tool_name == "task_complete":
            return {}

        # ── УЛУЧШЕННАЯ ПРОВЕРКА ДЛЯ КЛИКОВ ПО ИНДЕКСУ [N] ─────────────────────
        if tool_name == "click":
            desc = str(tool_args.get("element_description", "")).strip()

            # 1. Если пришёл индекс [61] — проверяем настоящее название элемента
            if desc.startswith("[") and desc.endswith("]"):
                try:
                    idx = int(desc[1:-1])
                    a11y_nodes = state.get("_a11y_nodes", [])
                    if 0 <= idx < len(a11y_nodes):
                        node_name = a11y_nodes[idx].get("name", "").lower()
                        logger.info(f"security_check: [индекс {idx}] → реальное имя: {node_name[:80]}")
                        # Проверяем по настоящему имени кнопки
                        if any(kw in node_name for kw in DESTRUCTIVE_KEYWORDS):
                            logger.warning(f"security_check: перехват удаления по индексу [{idx}]")
                            return {"status": "waiting_confirm"}
                except Exception:
                    pass

            # 2. Обычная проверка по тексту (на случай если модель всё-таки пришлёт полный текст)
            args_str = json.dumps(tool_args, ensure_ascii=False).lower()
            if any(kw in args_str for kw in DESTRUCTIVE_KEYWORDS):
                logger.warning(f"security_check: перехват {tool_name!r} по ключевым словам")
                return {"status": "waiting_confirm"}

        return {}
    except Exception as e:
        logger.exception(f"security_check crashed: {e}")
        return {"status": "error", "error": f"security_check failed: {e}"}


# ── wait_confirm ──────────────────────────────────────────────────────────────

async def wait_confirm(state: AgentState) -> dict:
    """Узел теперь idempotent: если уже подтверждено — сразу продолжаем."""
    action = state.get("pending_action") or {}

    # ← КЛЮЧЕВАЯ ЗАЩИТА: уже подтверждено (после resume)
    if action.get("confirmed"):
        logger.info("wait_confirm: уже подтверждено → пропускаем interrupt")
        return {
            "user_input": state.get("user_input"),
            "status": "running",
            "pending_action": action,          # confirmed уже есть
        }

    tool_name = action.get("tool_name", "")
    tool_args = action.get("tool_args", {})

    if tool_name == "ask_user":
        question = tool_args.get("question", "Продолжить?")
    elif action.get("intercepted"):
        question = f"Агент хочет: {tool_name}({tool_args})\nПродолжить?"
    else:
        question = tool_args.get("question", "Продолжить?")

    logger.info(f"wait_confirm: показываем вопрос → {question}")

    # ← Здесь происходит настоящий interrupt (только при первом проходе)
    user_answer = interrupt({"question": question})

    return {
        "user_input": user_answer,
        "status": "running",
        "pending_action": {
            **action,
            "confirmed": True,
        },
    }


# ── act ───────────────────────────────────────────────────────────────────────

async def act(state: AgentState) -> dict:
    action    = state.get("pending_action") or {}
    tool_name = action.get("tool_name", "")
    tool_args = action.get("tool_args", {})
    memory    = state.get("task_memory", "")
    current_subgoal = state.get("current_subgoal", "")

    logger.info(f"act: tool={tool_name!r}")

    try:
        if tool_name == "task_complete":
            return {
                "status":         "done",
                "report":         _format_report(
                    summary=tool_args.get("summary", ""),
                    details=tool_args.get("details", {}),
                    steps=state.get("steps", []),
                    memory=memory,
                ),
                "pending_action": None,
            }

        if tool_name == "update_plan":
            full_plan = tool_args.get("full_plan", "")
            # Защита: если в текущем плане есть ВЫПОЛНЕНО — не даём его затереть
            if "ВЫПОЛНЕНО" in memory and "ВЫПОЛНЕНО" not in full_plan:
                logger.warning("update_plan: попытка затереть выполненные шаги — игнорируем")
                return {
                    "pending_action": None,
                    "task_memory": memory,  # оставляем старый план
                    "current_subgoal": tool_args.get("current_subgoal", current_subgoal),
                    "steps": state.get("steps", []) + [StepRecord(
                        step_num=state.get("step_count", 0) + 1,
                        action="update_plan", args=tool_args,
                        reasoning=action.get("reasoning", ""),
                        success=False, result="⚠️ Отклонено: попытка затереть прогресс",
                        url=state.get("current_url", ""),
                    )],
                    "step_count": state.get("step_count", 0) + 1,
                }

        if tool_name == "complete_current_subgoal":
            summary = tool_args.get("summary", "выполнено")
            url = state.get("current_url", "")
            has_active = "— В ПРОЦЕССЕ" in memory or (
                    "— НЕ НАЧАТ" in memory and "ВЫПОЛНЕНО" in memory
            )
            if not has_active:
                logger.warning("complete_current_subgoal: нет активного шага, пропускаем")
                # Проверяем — может все шаги выполнены?
                all_done = "— НЕ НАЧАТ" not in memory and "— В ПРОЦЕССЕ" not in memory
                hint = "\n✅ Все пункты плана выполнены. Вызови task_complete." if all_done else ""
                return {
                    "pending_action": None,
                    "task_memory": memory + hint,
                    "current_subgoal": current_subgoal,
                    "steps": state.get("steps", []),
                    "step_count": state.get("step_count", 0),
                }

            result = _mark_plan_step_done(memory, summary, url)
            # _mark_plan_step_done теперь возвращает tuple
            if isinstance(result, tuple):
                updated_memory, next_subgoal = result
            else:
                updated_memory, next_subgoal = result, None

            return {
                "pending_action": None,
                "task_memory": updated_memory,
                "current_subgoal": next_subgoal or "Перейти к следующему пункту плана",
                "steps": state.get("steps", []) + [StepRecord(
                    step_num=state.get("step_count", 0) + 1,
                    action="complete_current_subgoal",
                    args=tool_args,
                    reasoning=action.get("reasoning", ""),
                    success=True,
                    result=f"✅ {summary}",
                    url=url,
                )],
                "step_count": state.get("step_count", 0) + 1,
            }

        # Браузерное действие
        browser  = await get_session()
        executor = ToolExecutor(browser)
        result   = await executor.execute(tool_name, tool_args)

        step_num = state.get("step_count", 0) + 1
        step_record = StepRecord(
            step_num=step_num, action=tool_name, args=tool_args,
            reasoning=action.get("reasoning", ""),
            success=result.success, result=result.message,
            url=result.new_url or state.get("current_url", ""),
        )

        new_state: dict = {
            "steps":          state.get("steps", []) + [step_record],
            "step_count":     step_num,
            "pending_action": None,
        }
        if result.new_url:
            new_state["current_url"] = result.new_url

        # 🔥 Специальная обработка для раскрытых групп (письма в почте)
        # Если клик раскрыл группу но не перешёл на страницу — добавляем подсказку в память
        if tool_name == "click" and result.success:
            result_text = str(result.message) if result.message else ""
            if "Группа раскрыта" in result_text or "GROUP_EXPANDED" in result_text:
                group_hint = f"\n⚠️ Группа элементов раскрыта! В списке появились новые элементы. СЛЕДУЮЩИЙ ШАГ: посмотри обновлённый список и выбери КОНКРЕТНЫЙ элемент внутри группы по его новому индексу."
                new_state["task_memory"] = (memory + group_hint)[-3500:]
                logger.info(f"act: добавлена подсказка о раскрытой группе")

        # Результат read_content → кратко в память
        if tool_name == "read_content" and result.success:
            snippet     = result.message[:300].strip()
            page_url    = state.get("current_url", "")
            updated_mem = memory + f"\n📄 [{page_url[:50]}]:\n{snippet}"
            if len(updated_mem) > 3500:
                updated_mem = updated_mem[-3200:]
            new_state["task_memory"] = updated_mem

        return new_state

    except Exception as e:
        logger.error(f"act crashed: {e}")
        return {"status": "error", "error": f"act crashed: {e}"}


# ── check_done ────────────────────────────────────────────────────────────────

async def check_done(state: AgentState) -> dict:
    try:
        if state.get("step_count", 0) >= MAX_STEPS:
            return {
                "status": "error",
                "error":  f"Превышен лимит шагов ({MAX_STEPS}).",
                "report": _format_report("Лимит шагов", {}, state.get("steps", []), state.get("task_memory", "")),
            }

        # 🔥 Специальная обработка: если последняя операция раскрыла группу элементов,
        # нужно сразу сделать observe чтобы агент увидел новые элементы
        steps = state.get("steps", [])
        if not steps:
            return {}

        last_step = steps[-1]

        # last_step может быть dict или объектом с атрибутами
        if isinstance(last_step, dict):
            last_action = last_step.get("action")
            last_result = last_step.get("result", "")
        else:
            last_action = getattr(last_step, "action", None)
            last_result = getattr(last_step, "result", "")

        if last_action == "click":
            result_msg = str(last_result) if last_result else ""
            if "GROUP_EXPANDED" in result_msg or "Группа раскрыта" in result_msg:
                logger.info("check_done: обнаружено раскрытие группы — устанавливаем force_observe=True")
                return {"force_observe": True, "status": "running"}

        return {}
    except Exception as e:
        return {"status": "error", "error": f"check_done failed: {e}"}


# ── report ────────────────────────────────────────────────────────────────────

async def report(state: AgentState) -> dict:
    try:
        if state.get("report"):
            return {}
        return {
            "report": _format_report(
                "Агент завершил работу", {},
                state.get("steps", []),
                state.get("task_memory", ""),
            )
        }
    except Exception as e:
        return {"status": "error", "error": f"report failed: {e}"}

async def create_initial_plan(state: AgentState) -> dict:
    """Самый первый шаг — создаём чистый структурированный план."""
    task = state["task"]

    prompt = f"""Создай пошаговый план выполнения задачи пользователя на уровне логических действий.

ЗАДАЧА: {task}

Требования:

Каждый шаг = 1 логическое действие (не UI-клик и не микро-действие).
Запрещено описывать действия интерфейса (например: "нажать", "ввести", "открыть браузер", "нажать Enter").
Пиши на уровне смысла задачи (например: "найти вакансии", "изучить резюме", "откликнуться").
Не дроби шаги до уровня кликов и ввода текста.
Не объединяй несколько логических действий в один шаг.
Один шаг = один глагол.
Используй простой человеческий язык.

Дополнительно:

Если действие повторяется (например, отклик на несколько вакансий) — разбей на отдельные шаги.

Формат ответа строго такой:

ПЛАН:

[Одно логическое действие] — В ПРОЦЕССЕ
[Одно логическое действие] — НЕ НАЧАТ
[Одно логическое действие] — НЕ НАЧАТ

Пример правильного уровня:

Найти вакансии AI-инженера — В ПРОЦЕССЕ
Откликнуться на первую вакансию — НЕ НАЧАТ

Пример неправильного уровня:

Открыть браузер — ❌
Ввести текст в поле — ❌
Нажать кнопку — ❌

Перед выводом проверь:

Нет ли UI-действий (клики, ввод, кнопки)
Шаги не слишком детализированы
Каждый шаг = 1 логическое действие
Если нет — перепиши"""

    try:
        response = await get_llm().chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "Ты — помощник по планированию задач."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.0,
            max_tokens=800,
            extra_body={
                "enable_thinking": False
                },
        )
        plan = response.choices[0].message.content.strip()
        if not plan.startswith("ПЛАН:"):
            plan = "ПЛАН:\n" + plan

        logger.info("=== ПЛАН УСПЕШНО СОЗДАН ===")
        logger.info(plan[:1200])

        return {
            "task_memory": plan,
            "current_subgoal": "Выполнить пункт 1 плана",
            "status": "running",
            "step_count": 0,
            "steps": [],
            "pending_action": None,
        }
    except Exception as e:
        logger.error(f"create_initial_plan error: {e}")
        fallback = """ПЛАН:
1. Перейти на hh.ru — В ПРОЦЕССЕ
2. Найти вакансии по запросу — НЕ НАЧАТ
3. Открыть 3–4 подходящие вакансии — НЕ НАЧАТ
4. Изучить каждую вакансию — НЕ НАЧАТ
5. Собрать данные (название, компания, зарплата) — НЕ НАЧАТ
6. Сформировать итоговый отчёт — НЕ НАЧАТ"""
        return {"task_memory": fallback, "current_subgoal": "Выполнить пункт 1 плана"}

# ── Вспомогательные ───────────────────────────────────────────────────────────

def _make_page_context_stub(state: AgentState):
    scroll     = state.get("_scroll") or {"x": 0, "y": 0, "max_y": 0, "viewport_height": 720}
    raw_nodes = state.get("_a11y_nodes") or []

    a11y_nodes = [
        A11yNode(**n) if isinstance(n, dict) else n
        for n in raw_nodes
    ]
    class _Stub:
        url             = state.get("current_url", "")
        title           = state.get("current_title", "")
        screenshot_b64  = state.get("screenshot_b64", "")
        scroll_position = scroll

        def a11y_text(self_):
            from browser.controller import PageContext
            return PageContext(
                url=self_.url, title=self_.title,
                screenshot_b64="", a11y_nodes=a11y_nodes,
                scroll_position=scroll,
            ).a11y_text()

    stub = _Stub()
    stub.a11y_nodes = a11y_nodes  # type: ignore[attr-defined]
    return stub


def _format_report(summary: str, details: dict, steps: list, memory: str = "") -> str:
    lines = [f"## Результат\n{summary}\n"]

    if memory:
        lines.append("## Что сделал агент (план)")
        lines.append(memory[:1500])
        lines.append("")

    if details:
        lines.append("## Детали")
        for key, val in details.items():
            if isinstance(val, list):
                lines.append(f"**{key}:**")
                for item in val:
                    lines.append(f"  - {item}")
            else:
                lines.append(f"**{key}:** {val}")
        lines.append("")

    successful = sum(1 for s in steps if s.get("success"))
    lines.append(f"## Шагов: {len(steps)} (успешных: {successful})")
    return "\n".join(lines)