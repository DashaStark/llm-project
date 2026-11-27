"""Сборка графа знаний из результатов извлечения. Требование FR-2."""

import networkx as nx

from assistant.infra.schemas import ExtractionResult


def build_graph(results: list[ExtractionResult]) -> nx.DiGraph:
    """Объединяет результаты по всем чанкам в один направленный граф.

    Узел: идентификатор `Entity.node_id`, атрибуты `type`, `name`, `sources` (список chunk_id).
    Ребро: атрибуты `type`, `weight` (число разных чанков, где связь найдена), `sources`.
    Связи, не соответствующие схеме (`Relation.matches_schema`), отбрасываются. Если между двумя
    деталями есть `REPLACED_BY` в обе стороны, остаётся связь с большим весом, при равенстве
    отбрасываются обе. Число таких конфликтов записывается в `graph.graph["conflicts"]`.
    """
    # TODO: узлы, рёбра с весами, проверка схемы, разбор встречных замен
    graph = nx.DiGraph()
    
    for result in results:
        for entity in result.entities:
            if entity.node_id not in graph:
                graph.add_node(entity.node_id, 
                               type=entity.type, 
                               name=entity.name, 
                               sources=set())
            graph.nodes[entity.node_id]["sources"].add(result.chunk_id)
    
        for relation in result.relations:
            if not relation.matches_schema():
                continue

            u, v = relation.subject.node_id, relation.object.node_id
            u_type, v_type = relation.subject.type, relation.object.type
            u_name, v_name = relation.subject.name, relation.object.name
            
            if u not in graph:
                graph.add_node(u, type=u_type, name=u_name, sources=set())
            graph.nodes[u]["sources"].add(result.chunk_id)
            if v not in graph:
                graph.add_node(v, type=v_type, name=v_name, sources=set())
            graph.nodes[relation.object.node_id]["sources"].add(result.chunk_id)

            if not graph.has_edge(u, v):
                graph.add_edge(u, v, type=relation.type, sources=set())
            graph.edges[u, v]["sources"].add(result.chunk_id)
    
    for _, data in graph.nodes(data=True):
        # преобразование в list
        data["sources"] = sorted(data["sources"])
    
    for _, _, data in graph.edges(data=True):
        # преобразование в list
        data["sources"] = sorted(data["sources"])
        data["weight"] = len(data["sources"])

    # встречные замены
    conflicts = 0
    for u, v, data in list(graph.edges(data=True)):
        if u >= v or data["type"] != "REPLACED_BY":
            continue
        reverse = graph.get_edge_data(v, u)
        if reverse is None or reverse["type"] != "REPLACED_BY":
            continue
    
        conflicts += 1
        if data["weight"] <= reverse["weight"]:
            graph.remove_edge(u, v)
        if reverse["weight"] <= data["weight"]:
            graph.remove_edge(v, u)

    # колво конфликтов
    graph.graph["conflicts"] = conflicts
    return graph
