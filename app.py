"""
app.py
Streamlit UI для веб-агента.
"""

from __future__ import annotations
import asyncio
import base64
import os
import sys
from datetime import datetime
from typing import Optional
from langgraph.types import Command
import streamlit as st
import nest_asyncio

nest_asyncio.apply()
if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

from agent.graph import get_graph
from agent.state import AgentState, initial_state, StepRecord


def _get_or_create_loop() -> asyncio.AbstractEventLoop:
    """
    Возвращает один и тот же event loop на всё время жизни сессии.
    Хранится в st.session_state["_event_loop"], чтобы Playwright не терял
    привязку к loop между первым запуском и resume после interrupt.

    Проблема: Playwright привязывает внутренние объекты (page, connection)
    к asyncio event loop в момент создания. Если при resume _get_or_create_loop()
    вернёт другой loop — Playwright падает с:
      "The future belongs to a different loop than the one specified as the loop argument"
    """
    loop = st.session_state.get("_event_loop")
    if loop is None or loop.is_closed():
        try:
            loop = asyncio.get_event_loop()
            if loop.is_closed():
                raise RuntimeError("loop closed")
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        st.session_state["_event_loop"] = loop
    else:
        # Убеждаемся, что asyncio тоже знает об этом loop
        try:
            asyncio.set_event_loop(loop)
        except Exception:
            pass
    return loop


# ── Конфигурация страницы ────────────────────────────────────────────────────

st.set_page_config(
    page_title="Web Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.step-ok  { border-left: 4px solid #4CAF50; padding: 10px 14px; margin: 6px 0;
            background: #1a1a1a; border-radius: 6px; }
.step-err { border-left: 4px solid #f44336; padding: 10px 14px; margin: 6px 0;
            background: #1a1a1a; border-radius: 6px; }
code { background: #2d2d2d; padding: 2px 5px; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ── Session state ────────────────────────────────────────────────────────────

def _init():
    defaults = {
        "graph":          None,
        "thread_id":      f"thread_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "is_running":     False,
        "waiting":        False,
        "current_state":  None,
        "logs":           [],
        "interrupt_q":    None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
    if st.session_state.graph is None:
        st.session_state.graph = get_graph()

_init()

def add_log(msg: str):
    ts = datetime.now().strftime("%H:%M:%S")
    st.session_state.logs.append(f"[{ts}] {msg}")

def decode_b64(b64: str) -> Optional[bytes]:
    if not b64:
        return None
    try:
        return base64.b64decode(b64)
    except Exception:
        return None

def render_step(step: StepRecord):
    ok = step.get("success", False)
    css = "step-ok" if ok else "step-err"
    icon = "✅" if ok else "❌"
    args_str = ", ".join(f"{k}={v!r}" for k, v in step.get("args", {}).items())
    st.markdown(f"""
<div class="{css}">
  <b>{icon} Шаг {step['step_num']}</b>: <code>{step['action']}({args_str})</code><br>
  <small style="color:#aaa">{step.get('reasoning','')[:120]}</small><br>
  <span>{step.get('result','')[:200]}</span>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚙️ Настройки")
    max_steps = st.number_input("Максимум шагов", 10, 200, 50, 10)
    os.environ["MAX_STEPS"] = str(max_steps)

    st.divider()
    st.subheader("📊 Статус")
    if st.session_state.current_state:
        s = st.session_state.current_state
        emoji = {"running":"🔄","waiting_confirm":"⏸️","waiting_input":"💬",
                 "done":"✅","error":"❌"}.get(s.get("status",""), "❓")
        st.metric("Статус",  f"{emoji} {s.get('status','')}")
        st.metric("Шагов",   s.get("step_count", 0))
        st.caption(s.get("current_url","")[:60])
    else:
        st.info("Агент не запущен")

    st.divider()
    st.subheader("📝 Логи")
    for log in st.session_state.logs[-25:]:
        st.text(log)

    st.divider()
    if st.button("🗑️ Сбросить", use_container_width=True):
        for k in ["logs","current_state","is_running","waiting","interrupt_q"]:
            st.session_state[k] = [] if k == "logs" else None if k in ("current_state","interrupt_q") else False
        st.session_state.thread_id = f"thread_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        st.rerun()

# ── Main ─────────────────────────────────────────────────────────────────────

st.title("🤖 Autonomous Web Agent")
st.markdown("AI-агент управляет браузером автономно")

task_disabled = st.session_state.is_running and not st.session_state.waiting
task = st.text_area(
    "📝 Задача",
    placeholder="Например: Найди 3 вакансии Python-разработчика на hh.ru и выведи их названия и компании",
    height=100,
    disabled=task_disabled,
)

col1, col2 = st.columns([3, 1])
with col2:
    start_disabled = not task or st.session_state.is_running
    start_btn = st.button("🚀 Запустить", type="primary",
                          use_container_width=True, disabled=start_disabled)

# ── Хелперы ──────────────────────────────────────────────────────────────────

status_placeholder = st.empty()
subgoal_placeholder = st.empty()
memory_placeholder = st.empty()
steps_placeholder = st.empty()
screenshot_placeholder = st.empty()


def _handle_interrupt(snapshot: dict):
    """Выставляет waiting=True и заполняет interrupt_q из снапшота."""
    action = snapshot.get("pending_action") or {}
    q = (action.get("tool_args") or {}).get("question", "Продолжить?")
    if action.get("intercepted"):
        q = (f"Агент хочет выполнить: {action.get('tool_name')}({action.get('tool_args')})\n"
             "Продолжить?")
    st.session_state.interrupt_q = q
    st.session_state.waiting = True
    st.session_state.is_running = False


# ═══════════════════════════════════════════════════════════════════════════
# RESUME после interrupt
# ═══════════════════════════════════════════════════════════════════════════

def _resume_graph(user_answer: str, cancel: bool = False):
    graph = st.session_state.graph
    config = {"configurable": {"thread_id": st.session_state.thread_id}}

    add_log(f"resume: answer={user_answer!r} (через aupdate_state + as_node)")

    loop = _get_or_create_loop()

    if cancel:
        loop.run_until_complete(
            graph.aupdate_state(
                config,
                {
                    "user_input": "no",
                    "status": "error",
                    "error": "Действие отменено пользователем",
                    "pending_action": None,
                },
            )
        )
        st.session_state.waiting = False
        st.session_state.is_running = False
        st.rerun()
        return

    # 1. Сначала обновляем состояние с resume (синхронно в том же loop)
    async def update_and_resume():
        # Возобновляем прерванный узел
        await graph.aupdate_state(
            config,
            Command(resume=user_answer),
            as_node="wait_confirm",
        )
        add_log("✓ interrupt возобновлён (as_node=wait_confirm)")

        # Дополнительно явно ставим confirmed=True (страховка)
        await graph.aupdate_state(
            config,
            {
                "pending_action": {
                    **(st.session_state.current_state.get("pending_action") or {}),
                    "confirmed": True,
                },
                "status": "running",
            },
        )

    loop.run_until_complete(update_and_resume())

    # 2. Теперь продолжаем выполнение графа в ТОМ ЖЕ цикле
    st.session_state.is_running = True
    st.session_state.waiting = False
    st.session_state.interrupt_q = None

    async def run_stream():
        stream = graph.astream(None, config=config, stream_mode="values")
        try:
            async for state_snapshot in stream:
                st.session_state.current_state = state_snapshot
                status = state_snapshot.get("status", "running")
                step = state_snapshot.get("step_count", 0)
                add_log(f"continue → step={step} status={status}")

                if status in ("waiting_confirm", "waiting_input"):
                    _handle_interrupt(state_snapshot)
                    return

                if status in ("done", "error"):
                    st.session_state.is_running = False
                    st.session_state.waiting = False
                    return

                pending = state_snapshot.get("pending_action") or {}
                if status == "running" and pending.get("confirmed"):
                    add_log("✅ Переходим дальше (confirmed=True)")

        except Exception as e:
            import traceback
            add_log(f"continue ERROR: {e}\n{traceback.format_exc()}")
            st.session_state.is_running = False
            st.session_state.waiting = False
        finally:
            try:
                st.session_state.interrupt_q = None
            except Exception:
                pass

    # Запускаем стрим в том же цикле
    loop.run_until_complete(run_stream())
    st.rerun()


def render_current_state(state: dict,
                         status_ph, subgoal_ph, memory_ph, steps_ph, scr_ph):
    if not state:
        return

    with status_ph.container():
        cur_status = state.get("status", "")
        emoji = {"running": "🔄", "done": "✅", "error": "❌"}.get(cur_status, "❓")
        st.caption(f"{emoji} {cur_status} | шаг {state.get('step_count', 0)}")

    with subgoal_ph.container():
        st.info(f"🎯 **{state.get('current_subgoal', '—')}**")

    with memory_ph.container():
        with st.expander("📋 План", expanded=True):
            st.text(state.get("task_memory", "")[:1500])

    with steps_ph.container():
        steps = state.get("steps", [])
        if steps:
            st.caption(f"Последние шаги:")
            for step in reversed(steps[-5:]):
                render_step(step)

    with scr_ph.container():
        img_bytes = decode_b64(state.get("screenshot_b64", ""))
        if img_bytes:
            st.image(img_bytes, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# ПЕРВЫЙ ЗАПУСК
# ═══════════════════════════════════════════════════════════════════════════

if start_btn and task and not st.session_state.is_running:
    st.session_state.is_running = True
    st.session_state.waiting    = False
    st.session_state.logs       = []
    st.session_state.interrupt_q = None
    st.session_state.thread_id  = f"thread_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    add_log(f"🚀 Задача: {task[:100]}")

    graph  = st.session_state.graph
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    st.session_state.config = config
    init   = initial_state(task=task)

    async def run_until_interrupt(input_data):
        stream = graph.astream(input_data, config=config, stream_mode="values")
        try:
            async for state_snapshot in stream:
                st.session_state.current_state = state_snapshot
                status = state_snapshot.get("status", "running")
                step = state_snapshot.get("step_count", 0)
                add_log(f"step={step} status={status}")

                if status in ("waiting_confirm", "waiting_input"):
                    _handle_interrupt(state_snapshot)
                    await stream.aclose()
                    return

                if status in ("done", "error"):
                    st.session_state.is_running = False
                    st.session_state.waiting = False
                    await stream.aclose()
                    return

        except Exception as e:
            import traceback
            add_log(f"ERROR: {e}\n{traceback.format_exc()}")
            st.session_state.is_running = False
            st.session_state.waiting = False
        finally:
            try:
                await stream.aclose()
            except Exception:
                pass

    with st.spinner("🔄 Агент работает..."):
        _get_or_create_loop().run_until_complete(run_until_interrupt(init))

    st.rerun()

# ═══════════════════════════════════════════════════════════════════════════
# ДИАЛОГ ПОДТВЕРЖДЕНИЯ
# ═══════════════════════════════════════════════════════════════════════════

if st.session_state.waiting and st.session_state.current_state:
    status = st.session_state.current_state.get("status", "")

    if status == "waiting_confirm":
        st.warning("⏸️ **Требуется подтверждение**")
        if st.session_state.interrupt_q:
            st.info(st.session_state.interrupt_q)

        col_y, col_n = st.columns(2)
        with col_y:
            if st.button("✅ Разрешить", type="primary", use_container_width=True):
                _resume_graph("yes")
        with col_n:
            if st.button("❌ Отменить", use_container_width=True):
                _resume_graph("no", cancel=True)
        st.stop()

    elif status == "waiting_input":
        st.info("💬 **Агент задаёт вопрос**")
        if st.session_state.interrupt_q:
            st.markdown(f"**{st.session_state.interrupt_q}**")
        answer = st.text_input("Ваш ответ:", key="user_answer_input")
        if st.button("Отправить", disabled=not answer):
            _resume_graph(answer)
        st.stop()


# ═══════════════════════════════════════════════════════════════════════════
# ОТОБРАЖЕНИЕ ТЕКУЩЕГО СОСТОЯНИЯ
# ═══════════════════════════════════════════════════════════════════════════

if st.session_state.current_state:
    state = st.session_state.current_state
    cur_status = state.get("status", "")

    col_scr, col_info = st.columns([2, 1])

    with col_scr:
        st.subheader("📸 Браузер")
        img_bytes = decode_b64(state.get("screenshot_b64", ""))
        if img_bytes:
            st.image(img_bytes, use_container_width=True)
        else:
            st.info("Нет скриншота")

    with col_info:
        st.subheader("ℹ️ Страница")
        st.code(state.get("current_url", "")[:80])
        st.caption(state.get("current_title", ""))

        st.divider()
        st.subheader("🔍 Отладка агента")

        st.markdown(f"**🎯 Текущая подцель:** {state.get('current_subgoal', '—')}")

        with st.expander("🧠 Память задачи (task_memory)", expanded=True):
            st.text_area(
                "План и память агента",
                value=state.get("task_memory", "Пусто"),
                height=220,
                label_visibility="collapsed"
            )

        pending = state.get("pending_action") or {}
        if pending:
            with st.expander("🤖 Что решила LLM сейчас", expanded=True):
                st.write(f"**Tool:** `{pending.get('tool_name')}`")
                st.write(f"**Args:** `{pending.get('tool_args', {})}`")
                if pending.get("reasoning"):
                    st.markdown(f"**Reasoning:** {pending.get('reasoning', '')}")

        with st.expander("🌳 A11y дерево"):
            st.text(state.get("a11y_text", "")[:3000])

    st.divider()
    steps = state.get("steps", [])
    st.subheader(f"📋 История шагов ({len(steps)})")

    if steps:
        for step in reversed(steps[-15:]):
            render_step(step)
    else:
        st.info("Пока нет шагов")

    if cur_status == "done" and state.get("report"):
        st.divider()
        st.subheader("✅ Отчёт")
        st.markdown(state["report"])

    if cur_status == "error" and state.get("error"):
        st.divider()
        st.error(f"❌ {state['error']}")

st.divider()
st.markdown(
    "<div style='text-align:center;color:gray;font-size:.8em'>"
    "Web Agent — LangGraph + Playwright + OpenAI-compatible LLM"
    "</div>",
    unsafe_allow_html=True,
)