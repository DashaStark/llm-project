"""Сообщества графа и их сводки. Требование FR-3."""
from collections import Counter

import networkx as nx

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает узлы на сообщества алгоритмом Лувена с фиксированным `seed`.

    Каждый узел входит ровно в одно сообщество. Поле `summary` здесь остаётся пустым.
    """
    # TODO: снять направление рёбер, разбить с учётом weight, вернуть Community с номерами по порядку
    if not graph:
        return []

    # убрать направление ребер - суммирование встречных
    no_dir_graph = nx.Graph()
    no_dir_graph.add_nodes_from(sorted(graph.nodes))
    for u, v, data in sorted(graph.edges(data=True)):
        weight = data.get("weight", 1)
        if no_dir_graph.has_edge(u, v):
            no_dir_graph[u][v]["weight"] += weight
        else:
            no_dir_graph.add_edge(u, v, weight=weight)

    if no_dir_graph.size(weight="weight") == 0:
        groups = [{node} for node in no_dir_graph]
    else:
        # разбить с учётом weight
        groups = nx.community.louvain_communities(no_dir_graph, weight="weight", seed=42)
    
    return [
        Community(i, nodes) 
        for i, nodes in enumerate(
            sorted(
                sorted(group) for group in groups
                )
            )
    ]
    
def _statistics_block(rows: list[str], limit: int = 120) -> str:
    """
    Сохраняет целые строки статистики; резервирует место для описания LLM.
    """
    kept: list[str] = []
    for row in rows:
        # резерв на пометку об усечении и заголовок.
        if len(" ".join([*kept, row]).split()) > limit - 8:
            break
        kept.append(row)
    if len(kept) < len(rows):
        kept.append("Статистика неполная: часть строк опущена из-за лимита.")
    return "\n".join(kept)

def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Сводка сообщества не длиннее 150 слов: какие сущности входят, как связаны, что встречается чаще.

    Все числа считает код по весам рёбер и передаёт модели готовыми. Модель их только формулирует.
    """
    # TODO: собрать факты и подсчёты сообщества, попросить модель написать сводку
    members = set(community.nodes)
    facts = []
    by_model: Counter[str] = Counter()
    by_component: Counter[str] = Counter()
    by_line: Counter[tuple[str, str]] = Counter()
    model_lines: dict[str, list[str]] = {}

    for u, v, data in sorted(graph.edges(data=True)):
        if u not in members and v not in members:
            continue
        kind = data["type"]
        weight = data["weight"]
        facts.append(f"{u} -{kind}-> {v} (вес {weight})")
    
        if kind != "FAILED":
            facts.append(f"{u} -{kind}-> {v}")
            continue
        if u not in members:
            continue
        model = graph.nodes[u]["name"]
        component = graph.nodes[v]["name"]
        by_model[model] += weight
        by_component[component] += weight
        lines = sorted(graph.nodes[t]["name"] for t, edge in graph[u].items() if edge["type"] == "BELONGS_TO")
        model_lines[model] = lines
        for line in lines:
            by_line[line, component] += weight

    rows = ["Статистика FAILED (веса чанков, только модели этого сообщества):"]
    if by_model:
        if any(len(lines) > 1 for lines in model_lines.values()):
            rows.append("Линейки через / противоречивы; их веса могут пересекаться.")
        rows.append("По моделям:")
        for model, weight in sorted(by_model.items()):
            lines = "/".join(model_lines[model]) or "неизвестная линейка"
            rows.append(f"{model} ({lines}): {weight};")
        rows.append("По узлам:")
        rows.extend(f"{component}: {weight};" for component, weight in by_component.most_common())
        rows.append("По линейкам и узлам:")
        rows.extend(f"{line}, {component}: {weight};" for (line, component), weight in sorted(by_line.items()))
    else:
        rows.append("Нет учтённых FAILED в этом сообществе; это не статистика всей базы.")
    
    statistics = _statistics_block(rows)
    messages = [
        {"role": "system", "content": (
            "Ты аналитик сервисной службы. Напиши краткое качественное описание сообщества по-русски. "
            "Используй только приведённые факты: принадлежность моделей, состав, коды ошибок, "
            "регламенты, замены и поставщиков. Не придумывай связи и не переноси их между моделями. "
            "Если принадлежность противоречива, не делай однозначного вывода. "
            "Статистику FAILED код добавит отдельно: не пересказывай её, не считай числа и не делай "
            "выводы о частоте отказов. Сохраняй точные коды, названия и направления замен."
        )},
        {"role": "user", "content": (
            f"Узлы сообщества: {', '.join(sorted(members))}\n\n"
            "Факты (включая граничные связи, без весов):\n"
            + "\n".join(facts)
            + "\n\nГотовая статистика (не переписывай её):\n"
            + statistics
        )},
    ]
    response = llm.chat(messages)

    label = "Описание LLM (не источник численной статистики):"
    remaining = 150 - len(statistics.split()) - len(label.split())
    description = " ".join(response.content.split()[: max(0, remaining)])
    if not description:
        return statistics
    return f"{statistics}\n\n{label}\n{description}"

