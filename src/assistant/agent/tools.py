"""Инструменты агента. Требование FR-6."""

import re
from collections.abc import Callable

from assistant.graphrag.search import global_search, local_search
from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase

# Описания пяти инструментов в формате function calling:
# search_knowledge, summarize_topic, check_stock, get_price, create_service_order.
# У параметра warehouse четыре склада задаются перечислением.
TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "Найти конкретную информацию в документации и базе знаний.",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "Конкретный вопрос об ошибке, модели, узле или детали.",
                    }
                },
                "required": ["question"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_topic",
            "description": "Получить обобщённый ответ по обзорному вопросу по базе знаний.",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "Обзорный вопрос по документации или отчётам.",
                    }
                },
                "required": ["question"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_stock",
            "description": "Проверить остаток детали на указанном складе в ERP.",
            "parameters": {
                "type": "object",
                "properties": {
                    "part_id": {
                        "type": "string",
                        "pattern": r"^P-\d{4}[A-Z]?$",
                        "description": "Артикул детали в формате P-1042 или P-1042B.",
                    },
                    "warehouse": {
                        "type": "string",
                        "enum": ["Москва", "Санкт-Петербург", "Казань", "Новосибирск"],
                        "description": "Название склада.",
                    },
                },
                "required": ["part_id", "warehouse"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_price",
            "description": "Получить стоимость детали и сведения о снятии её с производства.",
            "parameters": {
                "type": "object",
                "properties": {
                    "part_id": {
                        "type": "string",
                        "pattern": r"^P-\d{4}[A-Z]?$",
                        "description": "Артикул детали в формате P-1042 или P-1042B.",
                    }
                },
                "required": ["part_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_service_order",
            "description": "Подготовить заказ на детали. Создание выполняется только после подтверждения человека.",
            "parameters": {
                "type": "object",
                "properties": {
                    "part_id": {
                        "type": "string",
                        "pattern": r"^P-\d{4}[A-Z]?$",
                        "description": "Артикул детали в формате P-1042 или P-1042B.",
                    },
                    "warehouse": {
                        "type": "string",
                        "enum": ["Москва", "Санкт-Петербург", "Казань", "Новосибирск"],
                        "description": "Название склада.",
                    },
                    "qty": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Положительное количество деталей.",
                    },
                    "model": {
                        "type": "string",
                        "description": "Модель оборудования.",
                    },
                },
                "required": ["part_id", "warehouse", "qty", "model"],
                "additionalProperties": False,
            },
        },
    },
]


def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    """Словарь «имя инструмента -> функция». Каждая функция возвращает словарь.

    Функция проверяет свои аргументы до обращения к ERP: склад из списка, номер детали вида P-1042
    или P-1042B, количество больше нуля. При ошибке возвращает {"error": "..."} и ничего не выполняет.
    `ErpNotFound` и `ErpRejected` превращаются в {"error": "..."} с разным текстом, чтобы исходы
    оставались различимыми. `ErpUnavailable` передаётся дальше: повторы делает агент (FR-8).
    """
    warehouses = ["Москва", "Санкт-Петербург", "Казань", "Новосибирск"]
    part_pattern = re.compile(r"P-\d{4}[A-Z]?")

    def valid_part(part_id: object) -> bool:
        return isinstance(part_id, str) and part_pattern.fullmatch(part_id) is not None

    def search_knowledge(question: str) -> dict:
        if not isinstance(question, str) or not question.strip():
            return {"error": "вопрос должен быть непустой строкой"}
        answer = local_search(question, kb, llm)
        return {
            "answer": answer.text,
            "facts": answer.facts,
            "sources": answer.sources,
            "refused": answer.refused,
        }

    def summarize_topic(question: str) -> dict:
        if not isinstance(question, str) or not question.strip():
            return {"error": "вопрос должен быть непустой строкой"}
        answer = global_search(question, kb, llm)
        return {
            "answer": answer.text,
            "sources": answer.sources,
            "refused": answer.refused,
        }

    def check_stock(part_id: str, warehouse: str) -> dict:
        if not valid_part(part_id):
            return {"error": "номер детали должен иметь формат P-1042 или P-1042B"}
        if warehouse not in warehouses:
            return {"error": f"неизвестный склад {warehouse}"}
        try:
            return erp.get_stock(part_id, warehouse)
        except ErpNotFound as exc:
            return {"error": f"данных нет: {exc}"}
        except ErpRejected as exc:
            return {"error": f"запрос отклонён ERP: {exc}"}

    def get_price(part_id: str) -> dict:
        if not valid_part(part_id):
            return {"error": "номер детали должен иметь формат P-1042 или P-1042B"}
        try:
            return erp.get_price(part_id)
        except ErpNotFound as exc:
            return {"error": f"данных нет: {exc}"}
        except ErpRejected as exc:
            return {"error": f"запрос отклонён ERP: {exc}"}

    def create_service_order(part_id: str, warehouse: str, qty: int, model: str) -> dict:
        if not valid_part(part_id):
            return {"error": "номер детали должен иметь формат P-1042 или P-1042B"}
        if warehouse not in warehouses:
            return {"error": f"неизвестный склад {warehouse}"}
        if isinstance(qty, bool) or not isinstance(qty, int) or qty <= 0:
            return {"error": "количество должно быть положительным целым числом"}
        if not isinstance(model, str) or not model.strip():
            return {"error": "модель оборудования должна быть непустой строкой"}
        try:
            return erp.create_order(part_id, warehouse, qty, model)
        except ErpNotFound as exc:
            return {"error": f"данных нет: {exc}"}
        except ErpRejected as exc:
            return {"error": f"запрос отклонён ERP: {exc}"}

    return {
        "search_knowledge": search_knowledge,
        "summarize_topic": summarize_topic,
        "check_stock": check_stock,
        "get_price": get_price,
        "create_service_order": create_service_order,
    }
