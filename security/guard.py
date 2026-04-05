"""
guard.py
Дополнительный слой защиты (guardrails) для веб-агента.
Проверяет действия на соответствие политикам безопасности.
"""
from __future__ import annotations
from typing import Any, Optional
from dataclasses import dataclass
from enum import Enum


class RiskLevel(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class GuardResult:
    allowed: bool
    risk_level: RiskLevel
    reason: str
    suggested_action: Optional[str] = None


# Политики безопасности
ALLOWED_DOMAINS: Optional[set[str]] = None  # None = все домены разрешены
BLOCKED_DOMAINS: set[str] = {
    "bank.com",
    "payment.example.com",
}

# Паттерны опасных действий
DANGEROUS_PATTERNS = {
    "delete": RiskLevel.HIGH,
    "remove": RiskLevel.HIGH,
    "destroy": RiskLevel.CRITICAL,
    "permanent": RiskLevel.CRITICAL,
    "irreversible": RiskLevel.CRITICAL,
}


class SecurityGuard:
    """
    Guard layer для проверки действий агента.
    Работает вместе с security_check в nodes.py
    """

    @staticmethod
    def validate_url(url: str) -> GuardResult:
        """Проверка URL на соответствие политикам."""
        from urllib.parse import urlparse

        parsed = urlparse(url)
        domain = parsed.netloc.lower()

        # Проверка на заблокированные домены
        if domain in BLOCKED_DOMAINS:
            return GuardResult(
                allowed=False,
                risk_level=RiskLevel.CRITICAL,
                reason=f"Домен {domain} заблокирован политиками безопасности",
            )

        # Проверка на разрешённые домены (если заданы)
        if ALLOWED_DOMAINS and domain not in ALLOWED_DOMAINS:
            return GuardResult(
                allowed=False,
                risk_level=RiskLevel.HIGH,
                reason=f"Домен {domain} не входит в список разрешённых",
            )

        # Проверка на HTTPS
        if parsed.scheme != "https" and domain not in ["localhost", "127.0.0.1"]:
            return GuardResult(
                allowed=True,
                risk_level=RiskLevel.MEDIUM,
                reason="Соединение не использует HTTPS",
                suggested_action="Предупредить пользователя",
            )

        return GuardResult(
            allowed=True,
            risk_level=RiskLevel.LOW,
            reason="URL безопасен",
        )

    @staticmethod
    def validate_action(tool_name: str, tool_args: dict) -> GuardResult:
        """
        Проверка действия на безопасность.
        Более детальная чем в nodes.py security_check
        """

        # Навигация — проверка URL
        if tool_name == "navigate":
            url = tool_args.get("url", "")
            return SecurityGuard.validate_url(url)

        # Клик — проверка на опасные паттерны в описании
        if tool_name == "click":
            description = tool_args.get("description", "").lower()
            for pattern, risk in DANGEROUS_PATTERNS.items():
                if pattern in description:
                    return GuardResult(
                        allowed=True,  # Разрешаем, но с подтверждением
                        risk_level=risk,
                        reason=f"Обнаружено опасное действие: {pattern}",
                        suggested_action="require_confirm",
                    )

        # Ввод текста — проверка на чувствительные данные
        if tool_name == "type_text":
            text = tool_args.get("text", "")

            # Простая эвристика для обнаружения паролей/карт
            if len(text) > 20 and text.replace(" ", "").isdigit():
                return GuardResult(
                    allowed=True,
                    risk_level=RiskLevel.MEDIUM,
                    reason="Возможно ввод чувствительных данных (числа)",
                    suggested_action="warn_user",
                )

        # Чтение контента — проверка на попытку чтения всей страницы
        if tool_name == "read_content":
            selector = tool_args.get("selector", "")
            if selector == "page":
                return GuardResult(
                    allowed=True,
                    risk_level=RiskLevel.LOW,
                    reason="Чтение всей страницы (может быть много токенов)",
                )

        return GuardResult(
            allowed=True,
            risk_level=RiskLevel.LOW,
            reason="Действие безопасно",
        )

    @staticmethod
    def should_require_confirm(tool_name: str, tool_args: dict) -> bool:
        """
        Решает требуется ли подтверждение пользователя.
        Используется вместе с security_check в nodes.py
        """
        result = SecurityGuard.validate_action(tool_name, tool_args)
        return result.risk_level in [RiskLevel.HIGH, RiskLevel.CRITICAL]

    @staticmethod
    def get_warning_message(tool_name: str, tool_args: dict) -> Optional[str]:
        """Возвращает предупреждение для пользователя если есть."""
        result = SecurityGuard.validate_action(tool_name, tool_args)
        if result.risk_level != RiskLevel.LOW and result.reason:
            return f"⚠️ {result.reason}"
        return None