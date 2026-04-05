"""
agent/tools.py

1. BROWSER_TOOLS — JSON-схемы для LLM
2. ToolExecutor   — исполняет tool_call через BrowserController
"""

from __future__ import annotations
from browser.controller import ActionResult, BrowserController


BROWSER_TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "complete_current_subgoal",
            "description": (
                "Вызывай когда результат текущего пункта плана уже виден на странице — "
                "страница изменилась, элемент исчез, действие подтверждено визуально. "
                "Один вызов = один пункт плана. Не вызывай дважды за один пункт. "
                "НЕ выполняет действий сам — только фиксирует уже свершившееся. "
                "После вызова план обновляется автоматически — следующий пункт становится активным. "
                "Если все пункты плана выполнены — вызови task_complete."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "Короткий (до 70 символов) итог того, что именно было выполнено в этом пункте плана. Только факты."
                    }
                },
                "required": ["summary"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "update_plan",
            "description": (
                "Создать или полностью переписать план задачи. "
                "Используй ТОЛЬКО если плана ещё нет совсем. "
                "НИКОГДА не используй если план уже существует и есть ВЫПОЛНЕННЫЕ шаги — "
                "ты потеряешь прогресс. Для обновления статуса используй complete_current_subgoal."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "full_plan": {
                        "type": "string",
                        "description": (
                            "Полный план в формате:\n"
                            "ПЛАН:\n"
                            "1. Описание шага — ВЫПОЛНЕНО / В ПРОЦЕССЕ / НЕ НАЧАТ\n"
                            "2. ..."
                        )
                    },
                    "current_subgoal": {
                        "type": "string",
                        "description": "Текущий активный шаг который выполняется прямо сейчас"
                    }
                },
                "required": ["full_plan", "current_subgoal"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "navigate",
            "description": (
                "Перейти по URL — ТОЛЬКО если URL точно известен (из задачи пользователя, "
                "из памяти, или из адресной строки браузера на скриншоте). "
                "НЕЛЬЗЯ угадывать URL. Если нужно попасть на страницу которую видишь на скриншоте — "
                "используй click по ссылке/кнопке, а не navigate."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "Точный URL (например https://hh.ru). Не придумывай пути вроде /resume или /vacancies."
                    }
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "click",
            "description": (
                "Кликнуть по элементу который виден на скриншоте. "
                "Используй для навигации по сайту — кнопки, ссылки в меню, карточки вакансий. "
                "Это основной способ перемещения по сайту. "
                "Если не знаешь URL страницы — найди ссылку на скриншоте и кликни по ней."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "element_description": {
                        "type": "string",
                        "description": (
                            "Точный текст элемента как он написан на скриншоте. "
                            "Примеры: 'Мои резюме', 'Откликнуться', 'Python Developer в Яндекс', "
                            "'Войти', 'Найти вакансии', 'ссылка Резюме в шапке сайта'"
                        )
                    }
                },
                "required": ["element_description"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "type_text",
            "description": "Ввести текст в поле ввода которое видно на скриншоте",
            "parameters": {
                "type": "object",
                "properties": {
                    "element_description": {
                        "type": "string",
                        "description": (
                            "Описание поля как оно выглядит на скриншоте: "
                            "placeholder, подпись, или контекст. "
                            "Примеры: 'поле поиска с placeholder Должность', "
                            "'поле Сопроводительное письмо', 'строка поиска вакансий'"
                        )
                    },
                    "text": {"type": "string"},
                    "clear_first": {
                        "type": "boolean",
                        "description": "Очистить поле перед вводом (по умолчанию true)",
                        "default": True,
                    },
                },
                "required": ["element_description", "text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "scroll",
            "description": (
                "Прокрутить страницу вверх или вниз. "
                "Используй только если нужный элемент не виден на текущем экране. "
                "Не используй для 'изучения страницы' — если видишь нужное, сразу кликай."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "direction": {"type": "string", "enum": ["up", "down"]},
                    "amount": {"type": "integer", "default": 400},
                },
                "required": ["direction"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "press_key",
            "description": "Нажать клавишу на клавиатуре. Используй Enter после заполнения поля поиска.",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {
                        "type": "string",
                        "description": "Название клавиши: Enter, Escape, Tab, ArrowDown, ArrowUp"
                    }
                },
                "required": ["key"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "hover",
            "description": "Навести курсор на элемент чтобы раскрыть выпадающее меню или тултип",
            "parameters": {
                "type": "object",
                "properties": {
                    "element_description": {
                        "type": "string",
                        "description": "Описание элемента как на скриншоте"
                    }
                },
                "required": ["element_description"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "select_option",
            "description": "Выбрать значение в выпадающем списке (select / combobox)",
            "parameters": {
                "type": "object",
                "properties": {
                    "element_description": {
                        "type": "string",
                        "description": "Описание выпадающего списка как на скриншоте"
                    },
                    "value": {"type": "string"},
                },
                "required": ["element_description", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "go_back",
            "description": "Вернуться на предыдущую страницу (кнопка Назад браузера)",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_content",
            "description": (
                "Прочитать текст со страницы или конкретного элемента. "
                "Используй selector='page' чтобы прочитать всю страницу. "
                "Используй для извлечения данных (текст вакансии, данные из резюме) — "
                "не для 'изучения' страницы перед действием."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "selector": {
                        "type": "string",
                        "description": "'page' для всей страницы, или описание конкретного элемента"
                    }
                },
                "required": ["selector"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_user",
            "description": (
                "Задать вопрос пользователю. Используй когда задача неоднозначна "
                "или требуется подтверждение необратимого действия (оплата, удаление)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "is_destructive": {
                        "type": "boolean",
                        "default": False,
                        "description": "True если действие необратимо (оплата, удаление)"
                    },
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "task_complete",
            "description": (
                "Завершить задачу и сформировать итоговый отчёт. "
                "Вызывай когда все пункты плана выполнены."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "Краткий итог: что сделано, какие результаты получены"
                    },
                    "details": {
                        "type": "object",
                        "description": "Структурированные данные результата (вакансии, письма и т.д.)"
                    },
                },
                "required": ["summary"],
            },
        },
    },
]

TOOL_NAMES = {t["function"]["name"] for t in BROWSER_TOOLS}


# ── Исполнитель ───────────────────────────────────────────────────────────────

class ToolExecutor:
    def __init__(self, browser: BrowserController):
        self.browser = browser

    async def execute(self, tool_name: str, tool_args: dict) -> ActionResult:
        if tool_name not in TOOL_NAMES:
            return ActionResult(success=False, message=f"Unknown tool: {tool_name}", error="Unknown tool")

        try:
            match tool_name:
                case "navigate":
                    return await self.browser.navigate(tool_args["url"])

                case "click":
                    return await self.browser.click(tool_args["element_description"])

                case "type_text":
                    element_desc = tool_args.get("element_description", "НЕТ ОПИСАНИЯ")
                    text = tool_args.get("text", "НЕТ ТЕКСТА!!!")
                    print(
                        f"\n🔥 DEBUG TYPE_TEXT: element='{element_desc}' | text='{text}' | length={len(text) if text else 0}\n")
                    return await self.browser.type_text(
                        selector=tool_args["element_description"],
                        text=tool_args["text"],
                        clear_first=tool_args.get("clear_first", True),
                    )

                case "scroll":
                    return await self.browser.scroll(
                        direction=tool_args["direction"],
                        amount=tool_args.get("amount", 400),
                    )

                case "complete_current_subgoal":
                    return ActionResult(
                        success=True,
                        message=f"✅ {tool_args.get('summary', 'выполнено')}"
                    )

                case "press_key":
                    return await self.browser.press_key(tool_args["key"])

                case "select_option":
                    return await self.browser.select_option(
                        selector=tool_args["element_description"],
                        value=tool_args["value"],
                    )

                case "hover":
                    return await self.browser.hover(tool_args["element_description"])

                case "go_back":
                    return await self.browser.go_back()

                case "update_plan":
                    return ActionResult(success=True, message="✅ План обновлён")

                case "read_content":
                    selector = tool_args.get("selector", "page")

                    if selector.lower() == "page":
                        raw = await self.browser.get_element_text("page")
                        lines = [l.strip() for l in raw.split("\n") if l.strip()]

                        summary_lines = []
                        vacancy_count = 0
                        for line in lines:
                            if any(x in line for x in ["ваканс", "₽", "Откликнуться", "Python", "AI", "разработчик"]):
                                summary_lines.append(line)
                                if "₽" in line or "Откликнуться" in line:
                                    vacancy_count += 1
                            if vacancy_count >= 5:
                                break

                        clean = "\n".join(summary_lines[:25])
                        if len(clean) < 100:
                            clean = raw[:3000]
                        message = f"КРАТКИЙ ОБЗОР:\n{clean}\n\n(~{vacancy_count} релевантных элементов)"
                    else:
                        text    = await self.browser.get_local_context(selector)
                        message = text[:7000].strip()

                    return ActionResult(
                        success=True,
                        message=message[:5800] if len(message) > 5800 else message,
                    )

                case "ask_user":
                    return ActionResult(
                        success=True,
                        message=f"Question: {tool_args.get('question', '')}",
                    )

                case "task_complete":
                    return ActionResult(
                        success=True,
                        message=tool_args.get("summary", "Task complete"),
                    )

                case _:
                    return ActionResult(success=False, message=f"No handler for {tool_name}", error="Not implemented")

        except KeyError as e:
            return ActionResult(success=False, message=f"Missing argument: {e}", error=str(e))
        except Exception as e:
            import traceback
            return ActionResult(success=False, message=f"Error in {tool_name}: {e}", error=str(e))