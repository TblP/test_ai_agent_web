"""
agent/state.py
Состояние графа LangGraph.
"""
from __future__ import annotations
from typing import Any, Optional
from typing_extensions import TypedDict


class StepRecord(TypedDict):
    step_num:  int
    action:    str
    args:      dict
    reasoning: str
    success:   bool
    result:    str
    url:       str


class AgentState(TypedDict):
    # Задача
    task: str

    task_memory: str
    current_subgoal: str

    # Контекст страницы
    current_url:    str
    current_title:  str
    screenshot_b64: str
    a11y_text:      str

    # Внутренние поля observe — не для UI
    _a11y_nodes:    Optional[list]
    _scroll:        Optional[dict]   # позиция скролла

    # История
    steps:      list[StepRecord]

    # Управление потоком
    status:         str              # "running" | "waiting_confirm" | "waiting_input" | "done" | "error"
    pending_action: Optional[dict]
    user_input:     Optional[str]

    # Результат
    report: Optional[str]
    error:  Optional[str]

    # Служебное
    step_count: int
    force_observe: bool  # Флаг для принудительного перехода на observe после раскрытия группы


def initial_state(task: str) -> AgentState:
    return AgentState(
        task=task,
        current_url="",
        current_title="",
        screenshot_b64="",
        a11y_text="",
        _a11y_nodes=None,
        _scroll=None,
        steps=[],
        status="running",
        pending_action=None,
        user_input=None,
        report=None,
        error=None,
        step_count=0,
        force_observe=False,
        task_memory="Пока ничего не изучено.",
        current_subgoal="Начать выполнение задачи",
    )