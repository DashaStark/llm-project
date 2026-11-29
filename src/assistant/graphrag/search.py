"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""

import json
from collections import Counter
from itertools import combinations

import networkx as nx

from assistant.infra.grounding import code_type, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase

REFUSAL = "В базе знаний не найдено."
MAX_FACTS_LENGTH = 8000
ERP_LIMIT = (
    "У тебя нет доступа к ERP. Не утверждай, что проверены цены, остатки или оформлен заказ. "
    "Не выдавай предположения за данные ERP. Если нужны внешние операции, сообщи об ограничении; "
    "если известна часть ответа из базы знаний, сообщи только подтверждённую часть. "
)


def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на вопрос о конкретных сущностях по фактам из графа.

    Опорные сущности ищутся без модели: коды через `find_codes`, названия через `find_names`.
    При двух и более опорных сущностях берутся факты на путях длиной до трёх связей между ними
    и цепочки `REPLACED_BY` от деталей на этих путях. При одной берётся окрестность на глубину
    до двух связей. Модель получает пронумерованный список фактов и отвечает только по нему.
    Если в вопросе есть код, которого нет в графе, или фактов нет, возвращается
    `Answer(..., refused=True)` без вызова модели.
    """
    # опорные сущности
    anchors = {f"{code_type(code)}:{code}" for code in find_codes(question)}
    if not anchors.issubset(kb.graph.nodes):
        return Answer(REFUSAL, refused=True)
    for kind, name in find_names(question, kb.vocabulary):
        node = f"{kind}:{name}"
        if node in kb.graph:
            anchors.add(node)
    ordered_anchors = sorted(anchors)
    if not ordered_anchors:
        return Answer(REFUSAL, refused=True)

    # ребра путей
    undirected = kb.graph.to_undirected(as_view=True)
    edges: set[tuple[str, str]] = set()
    if len(ordered_anchors) == 1:
        nodes = nx.single_source_shortest_path_length(undirected, ordered_anchors[0], cutoff=2)
        edges.update(kb.graph.subgraph(nodes).edges())
    else:
        for start, end in combinations(ordered_anchors, 2):
            for path in nx.all_simple_paths(undirected, start, end, cutoff=3):
                for u, v in zip(path[:-1], path[1:], strict=True):
                    if kb.graph.has_edge(u, v):
                        edges.add((u, v))
                    if kb.graph.has_edge(v, u):
                        edges.add((v, u))
    if len(ordered_anchors) >= 2 and edges:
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
    context_facts: list[str] = []
    sources: set[str] = set()
    length = 0
    ordered = sorted(
        edges,
        key=lambda edge: (kb.graph.edges[edge]["type"] != "REPLACED_BY", edge),
    )
    for u, v in ordered:
        data = kb.graph.edges[u, v]
        fact = f"{kb.graph.nodes[u]['name']} -{data['type']}-> {kb.graph.nodes[v]['name']}"
        numbered = f"{len(facts) + 1}. {fact}"
        added_length = len(numbered) + bool(facts)
        if length + added_length > MAX_FACTS_LENGTH:
            break
        facts.append(fact)
        context_facts.append(numbered)
        length += added_length
        sources.update(chunk.split("#", 1)[0] for chunk in data.get("sources", []))

    if not facts:
        return Answer(REFUSAL, refused=True)

    context = "\n".join(context_facts)
    question_lower = question.lower()
    erp_instruction = (
        " Нет доступа к ERP: не утверждай, что проверены цены, остатки или оформлен заказ."
        if any(word in question_lower for word in ("цен", "стоим", "стоит", "склад", "остат", "оформ"))
        else ""
    )
    messages = [
        {"role": "system", "content": (
            "Ответь по-русски только по приведённым фактам. Не придумывай коды, цены или остатки. "
            "Если нужна актуальная деталь, следуй REPLACED_BY до конца цепочки. "
            "Учитывай направление связей и модель оборудования из вопроса. "
            "Если данных недостаточно, напиши: в базе знаний не найдено."
            + erp_instruction
        )},
        {"role": "user", "content": f"Вопрос: {question}\nФакты:\n{context}"},
    ]

    answer_text = (llm.chat(messages).content).strip()
    if not answer_text or "в базе знаний не найдено" in answer_text.lower():
        return Answer(REFUSAL, refused=True)
    return Answer(text=answer_text, sources=sorted(sources), facts=facts)


def _filter_line_statistics(summary: str, line: str) -> str | None:
    """
    Выбирает статистику FAILED указанной линейки.
    """
    marker = "По линейкам и узлам:"

    if marker not in summary:
        return None

    statistics = summary.split(marker, 1)[1]
    statistics = statistics.split("Описание LLM", 1)[0]
    prefix = f"{line},"
    rows = [
        row.strip()
        for row in statistics.splitlines()
        if row.strip().startswith(prefix)
    ]

    return "\n".join(rows)

def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на обзорный вопрос по сводкам сообществ в два шага.

    Шаг map: для каждой сводки модель даёт частичный ответ и оценку полезности от 0 до 10.
    Шаг reduce: частичные ответы с оценкой выше 0 объединяются в итоговый ответ.
    Если таких ответов нет, возвращается `Answer(..., refused=True)`.
    """
    # TODO: частичные ответы по сводкам, объединение

    # неизвестные коды проверяются до обращения к модели.
    codes = {f"{code_type(code)}:{code}" for code in find_codes(question)}
    if not codes.issubset(kb.graph.nodes):
        return Answer(REFUSAL, refused=True)

    # map
    partials: list[tuple[int, int, str]] = []
    line_totals: Counter[str] = Counter()
    statistics_communities: set[int] = set()
    sources: set[str] = set()
    lines = [ name
        for kind, name in find_names(question, kb.vocabulary)
        if kind == "ProductLine"
    ]

    question_lower = question.lower()

    line_statistics_query = (
        len(lines) == 1
        and "узел" in question_lower
        and "отказ" in question_lower
        and any(word in question_lower for word in ("чаще всего", "наиболее часто", "самый частый"))
    )
    for community in kb.communities:
        summary = community.summary
        if line_statistics_query:
            filtered = _filter_line_statistics(
                summary, lines[0]
            )
            if filtered is not None:
                for row in filtered.splitlines():
                    _, comma, remainder = row.partition(",")
                    component, colon, weight = remainder.rpartition(":")
                    component = component.strip()
                    weight = weight.strip().rstrip(";").strip()
                    if comma and colon and component and weight.isdecimal():
                        line_totals[component] += int(weight)
                        statistics_communities.add(community.community_id)
                summary = (
                    "Статистика FAILED по указанной линейке:\n"
                    + (filtered or "Нет данных.")
                )
        messages = [
            {"role": "system", "content": (
                "Ответь только по сводке сообщества. Верни JSON с полями answer и score (целое от 0 до 10). "
                "Если сводка не помогает ответить, поставь score=0. "
                "Совпадение отдельного кода, модели или компонента не доказывает нужную связь. "
                "Не переноси факты между моделями и линейками. Не угадывай. "
                "Для вопроса о частоте отказов бери только готовую статистику FAILED, не описание LLM. "
                "Верни все относящиеся к вопросу численные строки с линейкой, моделью или узлом, "
                "а не только локального лидера. Отмечай противоречивую принадлежность и неполные данные. "
                "Если нет относящихся к вопросу фактов или численных строк, верни score=0 и пустой answer. "
                "Сохраняй точные числа, коды и названия. Не выдавай локальную статистику за общую. "
                + ERP_LIMIT
            )},
            {"role": "user", "content": f"Вопрос: {question}\nСводка: {summary}"},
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
        if "в базе знаний не найдено" in answer.lower():
            continue
        partials.append((score, community.community_id, answer))

    if not partials:
        return Answer(REFUSAL, refused=True)
    partials.sort(key=lambda item: item[0], reverse=True)

    # Источники всех принятых ответов и сообществ, чьи числа вошли в итог.
    source_communities = {community_id for _, community_id, _ in partials}
    source_communities.update(statistics_communities)
    for community in kb.communities:
        if community.community_id not in source_communities:
            continue
        members = set(community.nodes) & set(kb.graph.nodes)
        chunks = set()
        for node in members:
            chunks.update(kb.graph.nodes[node].get("sources", []))
        for u, v, data in kb.graph.edges(data=True):
            if u in members or v in members:
                chunks.update(data.get("sources", []))
        sources.update(chunk.split("#", 1)[0] for chunk in chunks)

    # reduce
    context = "\n".join(
        f"Сообщество {community_id} (полезность {score}): {text}"
        for score, community_id, text in partials
    )
    if line_statistics_query and line_totals:
        totals_text = "\n".join(
            f"{component}: {weight}"
            for component, weight in line_totals.most_common()
        )
        maximum = max(line_totals.values())
        leaders = ", ".join(
            component for component, weight in sorted(line_totals.items())
            if weight == maximum
        )
        # Оценки полезности Map не участвуют в количественном сравнении.
        partial_text = "\n".join(
            f"Сообщество {community_id}: {answer}"
            for _, community_id, answer in partials
        )
        context = (
            f"Линейка: {lines[0]}\n"
            "Итоговые веса FAILED по всем сообществам (расчёт Python):\n"
            f"{totals_text}\n"
            f"Максимальный вес: {maximum}. Лидер(ы): {leaders}.\n"
            "Для ответа о частоте отказов используй только этот готовый итог. "
            "Не пересчитывай веса. При равенстве назови всех лидеров. "
            "Вес — число подтверждающих чанков, не число аварий.\n\n"
            f"Частичные ответы Map (только дополнительный контекст):\n{partial_text}"
        )
    messages = [
        {"role": "system", "content": (
            "Объедини частичные ответы в единый ответ по-русски. Используй только предоставленные данные. "
            "Не путай полезность с весом FAILED. Для статистики используй только готовые численные строки. "
            "Для вопроса о линейке исключай сведения о других линейках. Сопоставляй одинаковые узлы "
            "по весам FAILED из разных сообществ; статистика исходных моделей не дублируется. "
            "Не складывай одновременно итоги по моделям, узлам и линейкам: это разные срезы одних данных. "
            "Не считай повторяющиеся факты дважды; при неоднозначности не придумывай итог. "
            "Ответь кратко. "
            + ERP_LIMIT
            + "Если данных недостаточно, напиши: в базе знаний не найдено."
        )},
        {"role": "user", "content": f"Вопрос: {question}\nЧастичные ответы:\n{context}"},
    ]
    answer_text = (llm.chat(messages).content).strip()
    if not answer_text or "в базе знаний не найдено" in answer_text.lower():
        return Answer(REFUSAL, refused=True)
    return Answer(text=answer_text, sources=sorted(sources), facts=[])
