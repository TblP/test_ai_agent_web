# test_act.py
import asyncio
import sys

sys.path.insert(0, ".")


async def test_act():
    from agent.state import initial_state
    from agent.nodes import act

    print("🧪 Создаю тестовое состояние...")
    state = initial_state(task="тест")
    state["pending_action"] = {
        "tool_name": "navigate",
        "tool_args": {"url": "https://example.com"},
        "reasoning": "тест"
    }

    print("🧪 Вызываю act...")
    result = await act(state)
    print(f"✅ act вернул: {result}")


if __name__ == "__main__":
    asyncio.run(test_act())