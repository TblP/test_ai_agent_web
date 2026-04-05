"""
agent/graph.py

Сборка LangGraph StateGraph.

Поток выполнения:
  observe → think → security_check → [act | wait_confirm] → check_done → ...
                                                                ↓
                                                           observe (цикл)
                                                                ↓
                                                            done → report
"""
from __future__ import annotations
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from agent.state import AgentState
from agent.nodes import (
    create_initial_plan,
    observe,
    think,
    security_check,
    wait_confirm,
    act,
    check_done,
    report,
)


# ── Роутеры (conditional edges) ───────────────────────────────────────────────

def route_after_security(state: AgentState) -> str:
    import logging
    logger = logging.getLogger("agent.graph")

    status = state.get("status", "running")
    action = state.get("pending_action") or {}
    confirmed = action.get("confirmed", False)
    logger.info(f"🔀 route_after_security: status='{status}', confirmed={confirmed}")
    print(f"🔀 ROUTE DEBUG: status={status}, confirmed={confirmed}")

    # Если пользователь уже подтвердил — сразу в act
    if confirmed:
        logger.info("🔀 → act (confirmed)")
        return "act"

    if status in ("waiting_confirm", "waiting_input"):
        logger.info("🔀 → wait_confirm")
        return "wait_confirm"

    logger.info("🔀 → act")
    return "act"


def route_after_check_done(state: AgentState) -> str:
    """После check_done: продолжить цикл, завершить или ошибка."""
    status = state.get("status", "running")

    # 🔥 Специальная обработка: если обнаружено раскрытие группы — сразу на observe
    if state.get("force_observe"):
        #logger.info("🔀 route_after_check_done: force_observe=True → observe")
        return "observe"

    if status == "done":
        return "report"
    if status == "error":
        return "report"
    return "observe"   # продолжаем цикл


# ── Сборка графа ──────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    builder = StateGraph(AgentState)

    # Узлы
    builder.add_node("create_initial_plan", create_initial_plan)
    builder.add_node("observe",         observe)
    builder.add_node("think",           think)
    builder.add_node("security_check",  security_check)
    builder.add_node("wait_confirm",    wait_confirm)
    builder.add_node("act",             act)
    builder.add_node("check_done",      check_done)
    builder.add_node("report",          report)

    # Новый порядок: START → create_initial_plan → observe → ...
    builder.add_edge(START, "create_initial_plan")
    builder.add_edge("create_initial_plan", "observe")

    builder.add_edge("observe",        "think")
    builder.add_edge("think",          "security_check")

    builder.add_conditional_edges(
        "security_check",
        route_after_security,
        {"wait_confirm": "wait_confirm", "act": "act"},
    )

    builder.add_edge("wait_confirm",   "act")
    builder.add_edge("act",            "check_done")

    builder.add_conditional_edges(
        "check_done",
        route_after_check_done,
        {"observe": "observe", "report": "report", "error": "report"},
    )

    builder.add_edge("report",         END)

    return builder


def compile_graph():
    """
    Компилируем граф с MemorySaver checkpointer.
    MemorySaver нужен для interrupt()/resume() в wait_confirm.
    """
    checkpointer = MemorySaver()
    return build_graph().compile(checkpointer=checkpointer)


# Singleton скомпилированного графа
_graph = None

def get_graph():
    global _graph
    if _graph is None:
        _graph = compile_graph()
    return _graph