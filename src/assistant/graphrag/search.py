"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""

import json
from itertools import combinations

import networkx as nx

from assistant.infra.grounding import code_type, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase

REFUSAL = "В базе знаний не найдено."
MAX_FACTS_LENGTH = 8000

def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на вопрос о конкретных сущностях по фактам из графа.

    Опорные сущности ищутся без модели: коды через `find_codes`, названия через `find_names`.
    При двух и более опорных сущностях берутся факты на путях длиной до трёх связей между ними
    и цепочки `REPLACED_BY` от деталей на этих путях. При одной берётся окрестность на глубину
    до двух связей. Модель получает пронумерованный список фактов и отвечает только по нему.
    Если в вопросе есть код, которого нет в графе, или фактов нет, возвращается
    `Answer(..., refused=True)` без вызова модели.
    """
    # TODO: опорные сущности, отбор фактов, запрос к модели, источники
    
    # опорные сущности
    anchors = {f"{code_type(code)}:{code}" for code in find_codes(question)}
    if not anchors.issubset(kb.graph.nodes):
        anchors = []
    for kind, name in find_names(question, kb.vocabulary):
        node = f"{kind}:{name}"
        if node in kb.graph:
            anchors.add(node)
    anchors = sorted(anchors)
    if not anchors:
        return Answer(REFUSAL, refused=True)

    # ребра путей
    undirected = kb.graph.to_undirected(as_view=True)
    edges: set[tuple[str, str]] = set()
    if len(anchors) == 1:
        nodes = nx.single_source_shortest_path_length(undirected, anchors[0], cutoff=2)
        edges.update(kb.graph.subgraph(nodes).edges())
    else:
        for start, end in combinations(anchors, 2):
            for path in nx.all_simple_paths(undirected, start, end, cutoff=3):
                for u, v in zip(path[:-1], path[1:], strict=True):
                    if kb.graph.has_edge(u, v):
                        edges.add((u, v))
                    if kb.graph.has_edge(v, u):
                        edges.add((v, u))
    if len(anchors) >= 2 and edges:
        # + цепочки замен
        nodes = set(anchors)
        for u, v in edges:
            nodes.update((u, v))
        pending = [node for node in nodes if kb.graph.nodes[node]["type"] == "Part"]
        visited: set[str] = set()
        while pending:
            part = pending.pop()
            if part in visited:
                continue
            visited.add(part)
            for target, data in kb.graph[part].items():
                if data["type"] == "REPLACED_BY":
                    edges.add((part, target))
                    pending.append(target)
                elif data["type"] == "SUPPLIED_BY":
                    edges.add((part, target))
    # факты и источники
    facts: list[str] = []
    sources: set[str] = set()
    length = 0
    ordered = sorted(edges, 
        key=lambda edge: (kb.graph.edges[edge]["type"] != "REPLACED_BY", edge)
    )
    for u, v in ordered:
        data = kb.graph.edges[u, v]
        fact = f"{kb.graph.nodes[u]['name']} -{data['type']}-> {kb.graph.nodes[v]['name']}"
        numbered = f"{len(facts) + 1}. {fact}"
        added_length = len(numbered) + bool(facts)
        if length + added_length > MAX_FACTS_LENGTH:
            break
        facts.append(fact)
        length += added_length
        sources.update(chunk.split("#", 1)[0] for chunk in data.get("sources", []))
    
    sources = sorted(sources) # list
    if not facts:
        return Answer(REFUSAL, refused=True)
        
    context = "\n".join(f"{i}. {fact}" for i, fact in enumerate(facts, 1))
    messages = [
        {"role": "system", "content": (
            "Ответь по-русски только по приведённым фактам. Не придумывай коды, цены или остатки. "
            "Если нужна актуальная деталь, следуй REPLACED_BY до конца цепочки. "
            "Учитывай направление связей и модель оборудования из вопроса. "
            "Если данных недостаточно, напиши: в базе знаний не найдено."
        )},
        {"role": "user", "content": f"Вопрос: {question}\nФакты:\n{context}"},
    ]

    answer_text = (llm.chat(messages).content).strip()
    if not answer_text or "в базе знаний не найдено" in answer_text.lower():
        return Answer(REFUSAL, refused=True)
    return Answer(text=answer_text, sources=sources, facts=facts or [])


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на обзорный вопрос по сводкам сообществ в два шага.

    Шаг map: для каждой сводки модель даёт частичный ответ и оценку полезности от 0 до 10.
    Шаг reduce: частичные ответы с оценкой выше 0 объединяются в итоговый ответ.
    Если таких ответов нет, возвращается `Answer(..., refused=True)`.
    """
    # TODO: частичные ответы по сводкам, объединение
    
    # map
    partials: list[tuple[int, str]] = []
    sources: set[str] = set()
    for community in kb.communities:
        messages = [
            {"role": "system", "content": (
                "Ответь только по сводке сообщества. Верни JSON с полями answer и score (целое от 0 до 10). "
                "Если сводка не помогает ответить, поставь score=0. "
                "Сохраняй точные числа, коды и названия из сводки. Не выдавай локальную статистику за общую."
                )},
            {"role": "user", "content": f"Вопрос: {question}\nСводка: {community.summary}"},
        ]
        response = llm.chat(messages, json_schema=MAP_SCHEMA)
        try:
            result = json.loads(response.content)
        except (ValueError, TypeError):
            continue
        if not isinstance(result, dict):
            continue
        answer, score = result.get("answer"), result.get("score")
        if not isinstance(answer, str) or not answer.strip():
            continue
        if type(score) is not int or not 0 < score <= 10:
            continue
        partials.append((score, answer))

        members = set(community.nodes) & set(kb.graph.nodes)
        chunks = set()
        for node in members:
            chunks.update(kb.graph.nodes[node].get("sources", []))
        for u, v, data in kb.graph.edges(data=True):
            if u in members or v in members:
                chunks.update(data.get("sources", []))
        
        sources.update({chunk.split("#", 1)[0] for chunk in chunks})
    if not partials:
        return Answer(REFUSAL, refused=True)
    partials.sort(key=lambda item: item[0], reverse=True)

    # reduce
    context = "\n".join(f"{i}. (полезность {score}) {text}" for i, (score, text) in enumerate(partials, 1))
    messages = [
        {"role": "system", "content": (
            "Объедини частичные ответы в единый ответ по-русски. Используй только предоставленные данные. "
            "Не путай оценку полезности с количеством отказов. Не считай повторяющиеся факты дважды. "
            "Если данных недостаточно, напиши: в базе знаний не найдено."
        )},
        {"role": "user", "content": f"Вопрос: {question}\nЧастичные ответы:\n{context}"},
    ]
    answer_text = (llm.chat(messages).content).strip()
    if not answer_text or "в базе знаний не найдено" in answer_text.lower():
        return Answer(REFUSAL, refused=True)
    return Answer(text=answer_text, sources=sorted(sources), facts=[])
