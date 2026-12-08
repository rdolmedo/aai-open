"""PaperBench rubric trees: the subset of paperbench.rubric.tasks.TaskNode and paperbench.judge.graded_task_node that
Code-Dev grading uses (frontier-evals @ b78dab1d), without the package's openai/structlog/nanoeval dependencies.

Ported verbatim in behaviour: from_dict, code_only (reduce_to_category "Code Development"; an empty result becomes the
root as a single Code Development leaf, as grade.run_judge does), get_prior_nodes, and score_from_children (weighted
mean of the children; total weight 0 -> 0.0).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

CODE_DEV = 'Code Development'


@dataclass(frozen=True)
class Node:
    id: str
    requirements: str
    weight: float
    sub_tasks: tuple['Node', ...] = field(default_factory=tuple)
    task_category: str | None = None
    finegrained_task_category: str | None = None

    def is_leaf(self) -> bool:
        return len(self.sub_tasks) == 0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> 'Node':
        return cls(id=d['id'], requirements=d['requirements'], weight=d['weight'],
                   sub_tasks=tuple(cls.from_dict(s) for s in d['sub_tasks']),
                   task_category=d.get('task_category'), finegrained_task_category=d.get('finegrained_task_category'))

    @classmethod
    def load(cls, path: str | Path) -> 'Node':
        return cls.from_dict(json.loads(Path(path).read_text()))

    def leaves(self) -> list['Node']:
        if self.is_leaf():
            return [self]
        out = []
        for s in self.sub_tasks:
            out += s.leaves()
        return out

    def find_path_to_descendant(self, descendant_id: str) -> list['Node'] | None:
        if self.id == descendant_id:
            return [self]
        for s in self.sub_tasks:
            sub = s.find_path_to_descendant(descendant_id)
            if sub:
                return [self] + sub
        return None

    def get_prior_nodes(self, root: 'Node', max_prior_nodes: int | None = None) -> list['Node']:
        """Ancestors, preceding siblings, and preceding siblings of ancestors (official TaskNode.get_prior_nodes)."""
        if self.id == root.id:
            return []
        path = root.find_path_to_descendant(self.id)
        if path is None:
            raise ValueError(f"Task with id '{self.id}' not found.")
        required = [root]
        for i in range(1, len(path)):
            node, parent = path[i], path[i - 1]
            ids = [c.id for c in parent.sub_tasks]
            required += list(parent.sub_tasks[: ids.index(node.id) + 1])
        required = required[:-1]
        if max_prior_nodes is not None:
            required = required[-max_prior_nodes:]
        return required


def reduce_to_category(node: Node, category: str) -> Node | None:
    if node.is_leaf():
        return node if node.task_category == category else None
    kept = tuple(p for p in (reduce_to_category(s, category) for s in node.sub_tasks) if p is not None)
    if not kept and node.task_category != category:
        return None
    return replace(node, sub_tasks=kept)


def code_only(root: Node) -> Node:
    """grade.run_judge: `task_tree.code_only() or task_tree.set_task_category("Code Development").set_sub_tasks([])`."""
    pruned = reduce_to_category(root, CODE_DEV)
    return pruned if pruned is not None else replace(root, task_category=CODE_DEV, sub_tasks=())


def score_from_children(children: list[dict]) -> float:
    total = sum(c['weight'] for c in children)
    if total == 0:
        return 0.0
    return sum(c['score'] * c['weight'] for c in children) / total


def aggregate(node: Node, leaf_grades: dict[str, dict]) -> dict:
    """The graded tree as a dict (official GradedTaskNode.to_dict shape, judge metadata kept per leaf in
    leaf_grades): leaves take their grade, internal nodes the weighted mean of their children."""
    if node.is_leaf():
        g = leaf_grades[node.id]
        return {'id': node.id, 'requirements': node.requirements, 'weight': node.weight, 'score': float(g['score']),
                'valid_score': bool(g['valid_score']), 'task_category': node.task_category,
                'explanation': g.get('explanation', ''), 'sub_tasks': []}
    subs = [aggregate(s, leaf_grades) for s in node.sub_tasks]
    return {'id': node.id, 'requirements': node.requirements, 'weight': node.weight,
            'score': score_from_children(subs), 'valid_score': True, 'task_category': node.task_category,
            'explanation': 'Aggregated score from sub-tasks.', 'sub_tasks': subs}
