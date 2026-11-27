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

    for u, v, data in sorted(graph.edges(data=True)):
        if u not in members and v not in members:
            continue
        kind = data["type"]
        weight = data["weight"]
        facts.append(f"{u} -{kind}-> {v} (вес {weight})")
    
        if kind != "FAILED" or u not in members:
            continue
        model = graph.nodes[u]["name"]
        component = graph.nodes[v]["name"]
        by_model[model] += weight
        by_component[component] += weight
        for target, edge in graph[u].items():
            if edge["type"] == "BELONGS_TO":
                line = graph.nodes[target]["name"]
                by_line[line, component] += weight

    newline = '\n'
    model_weight_sum = [
        f'{model}: {weight}' 
        for model, weight in by_model.most_common()
    ]
    component_weight_sum = [
        f'{component}: {weight}' 
        for component, weight in by_component.most_common()
    ]
    lines_weight_sum = [
        f'{line}, {component}: {weight}' 
        for (line, component), weight in by_line.most_common()
    ]
    messages = [
        {
            "role": "system",
            "content": (
                "Ты аналитик сервисной службы. Напиши по-русски сводку сообщества графа до 150 слов. "
                "Опиши линейки, модели, частые отказы, связи и замены деталей, если они есть в фактах. "
                "Сохраняй точные коды и названия. Используй только готовые численные показатели, "
                "не вычисляй новые и не придумывай факты. Вес — число чанков, а не число аварий. "
                "Статистика относится к моделям этого сообщества, а не ко всей базе знаний. "
                "Граничные связи служат контекстом; не учитывай их повторно в статистике."
            ),
        },
        {
            "role": "user", 
            "content": (
                f"Узлы сообщества: {', '.join(sorted(members))}"
                f"Факты (включая граничные связи): {newline.join(facts)}"
                "Суммы весов FAILED по моделям:"
                f"{newline.join(model_weight_sum)}"
                "Суммы весов FAILED по узлам оборудования:"
                f"{newline.join(component_weight_sum)}"
                "Суммы весов FAILED по линейкам и узлам оборудования:"
                f"{newline.join(lines_weight_sum)}"
            ),
        },
    ]
    response = llm.chat(messages)
    return " ".join(response.content.split()[:150])
    
