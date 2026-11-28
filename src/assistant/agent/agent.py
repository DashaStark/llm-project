"""Цикл агента. Требования FR-7, FR-8, FR-9 и FR-10."""

import json
import re
from collections.abc import Callable

from assistant.agent.tools import TOOL_SCHEMAS
from assistant.infra.erp_client import ErpUnavailable
from assistant.infra.grounding import find_codes
from assistant.infra.llm import LLMClient, tool_message
from assistant.infra.schemas import AgentResult, ToolStep


def run_agent(
    question: str,
    llm: LLMClient,
    tools: dict[str, Callable[..., dict]],
    *,
    max_steps: int = 6,
    confirm: bool = False,
) -> AgentResult:
    """Ведёт диалог с моделью в цикле «рассуждение, вызов инструмента, наблюдение».

    Модель получает `TOOL_SCHEMAS` через `llm.chat(..., tools=...)`. Каждый вызов записывается
    в `steps` как `ToolStep`. Агент сам проверяет номер детали в аргументах (он должен встречаться
    в вопросе или в результатах прошлых инструментов), количество в заказе (должно быть названо
    пользователем) и повторные вызовы. При `ErpUnavailable` вызов повторяется до двух раз.
    Заказ создаётся только при `confirm=True`, иначе агент возвращает `needs_confirmation=True`
    и `pending_action`. Перед выдачей ответа коды, цены и остатки сверяются с вопросом
    и результатами инструментов.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "Ты ассистент сервисной службы. Используй только результаты инструментов "
                "и не выдумывай артикулы, цены, остатки или замены."
            ),
        },
        {"role": "user", "content": question},
    ]
    steps: list[ToolStep] = []
    sources: list[str] = []
    cache: dict[tuple[str, str], dict] = {}
    tool_calls_used = 0
    pending_action: dict | None = None
    needs_confirmation = False

    def remember_sources(result: dict) -> None:
        for source in result.get("sources", []) or []:
            if isinstance(source, str) and source not in sources:
                sources.append(source)

    def allowed_context() -> str:
        context = [question]
        for step in steps:
            if step.result is not None:
                context.append(json.dumps(step.result, ensure_ascii=False))
        return "\n".join(context)

    def grounded(answer: str) -> bool:
        context = allowed_context()
        allowed_codes = set(find_codes(context))
        if any(code not in allowed_codes for code in find_codes(answer)):
            return False

        allowed_numbers = set(re.findall(r"\b\d+(?:[.,]\d+)?\b", context))
        answer_numbers = re.findall(r"\b\d+(?:[.,]\d+)?\b", answer)
        return all(number in allowed_numbers for number in answer_numbers)

    response = llm.chat(messages, tools=TOOL_SCHEMAS)

    while response.tool_calls:
        if tool_calls_used >= max_steps:
            limit_message = (
                "Достигнут лимит вызовов инструментов. Заверши ответ доступными данными "
                "и явно сообщи, что работа прервана."
            )
            messages.append({"role": "user", "content": limit_message})
            response = llm.chat(messages, tools=TOOL_SCHEMAS)
            break

        messages.append(response.as_message())

        for call in response.tool_calls:
            if tool_calls_used >= max_steps:
                break

            tool_calls_used += 1
            name = call.name
            args = call.arguments

            if "_raw" in args:
                step = ToolStep(name, args, error="аргументы инструмента не являются читаемым JSON")
                steps.append(step)
                messages.append(tool_message(call, {"error": step.error}))
                continue

            if name not in tools:
                step = ToolStep(name, args, error=f"неизвестный инструмент: {name}")
                steps.append(step)
                messages.append(tool_message(call, {"error": step.error}))
                continue

            schema = next(
                (item["function"] for item in TOOL_SCHEMAS if item["function"]["name"] == name),
                None,
            )
            missing = [
                key
                for key in (schema["parameters"]["required"] if schema else [])
                if key not in args
            ]
            if missing:
                error = "отсутствуют обязательные аргументы: " + ", ".join(missing)
                steps.append(ToolStep(name, args, error=error))
                messages.append(tool_message(call, {"error": error}))
                continue

            part_id = args.get("part_id")
            if isinstance(part_id, str):
                allowed_part_ids = set(find_codes(allowed_context()))
                if part_id not in allowed_part_ids:
                    error = "номер детали не подтверждён вопросом или предыдущими результатами"
                    steps.append(ToolStep(name, args, error=error))
                    messages.append(
                        tool_message(
                            call,
                            {"error": error + "; сначала вызовите search_knowledge"},
                        )
                    )
                    continue

            if name == "create_service_order":
                qty = args.get("qty")
                if isinstance(qty, bool) or not isinstance(qty, int) or qty <= 0:
                    error = "количество должно быть положительным целым числом"
                    steps.append(ToolStep(name, args, error=error))
                    messages.append(tool_message(call, {"error": error}))
                    continue
                if not re.search(rf"\b{qty}\b", question):
                    error = "количество в заказе должно быть названо пользователем"
                    steps.append(ToolStep(name, args, error=error))
                    messages.append(tool_message(call, {"error": error}))
                    continue

                if not confirm:
                    pending_action = {"tool": name, "args": dict(args)}
                    needs_confirmation = True
                    pending_result = {"pending_confirmation": True, "action": pending_action}
                    steps.append(ToolStep(name, dict(args), result=pending_result))
                    messages.append(tool_message(call, pending_result))
                    break

            cache_key = (name, json.dumps(args, ensure_ascii=False, sort_keys=True))
            if cache_key in cache:
                cached_result = cache[cache_key]
                steps.append(ToolStep(name, dict(args), result=cached_result))
                remember_sources(cached_result)
                messages.append(tool_message(call, cached_result))
                continue

            result = None
            for attempt in range(3):
                try:
                    result = tools[name](**args)
                    break
                except ErpUnavailable as exc:
                    if attempt == 2:
                        error = f"ERP недоступна после 3 попыток: {exc}"
                        steps.append(ToolStep(name, dict(args), error=error))
                        messages.append(tool_message(call, {"error": "Данные ERP получить не удалось."}))
            if result is None:
                continue

            cache[cache_key] = result
            steps.append(ToolStep(name, dict(args), result=result))
            remember_sources(result)
            messages.append(tool_message(call, result))

        if needs_confirmation:
            response = llm.chat(messages, tools=TOOL_SCHEMAS)
            break
        response = llm.chat(messages, tools=TOOL_SCHEMAS)

    answer = response.content.strip()
    if answer and not grounded(answer):
        messages.extend(
            [
                {"role": "assistant", "content": answer},
                {
                    "role": "user",
                    "content": (
                        "Исправь ответ: используй только коды, цены и остатки, "
                        "подтверждённые вопросом или результатами инструментов."
                    ),
                },
            ]
        )
        answer = llm.chat(messages, tools=TOOL_SCHEMAS).content.strip()
        if not grounded(answer):
            answer = "В базе знаний не найдено"

    if not answer:
        answer = "В базе знаний не найдено"
    refused = (
        any(step.result is not None and step.result.get("refused") is True for step in steps)
        or "в базе знаний не найдено" in answer.lower()
    )
    if refused and "в базе знаний не найдено" not in answer.lower():
        answer = "В базе знаний не найдено"

    return AgentResult(
        answer=answer,
        steps=steps,
        sources=sources,
        refused=refused,
        needs_confirmation=needs_confirmation,
        pending_action=pending_action,
    )
