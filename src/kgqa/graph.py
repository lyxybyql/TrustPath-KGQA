"""MetaQA knowledge-graph loading and executable relation-path enumeration.

The graph stores each triple in both directions.  Inverse edges use the suffix
``_inv`` so that a path is a plain sequence of relation symbols.  Enumerating
relation skeletons (rather than raw entity paths) keeps the search explicit:
every skeleton is executed symbolically from the topic entity and its frontier
is tracked step by step.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, FrozenSet, Iterable, List, Mapping, Sequence, Set, Tuple


INV = "_inv"
BASE_RELATIONS: Tuple[str, ...] = (
    "directed_by",
    "written_by",
    "starred_actors",
    "release_year",
    "in_language",
    "has_genre",
    "has_tags",
    "has_imdb_rating",
    "has_imdb_votes",
)


@dataclass(frozen=True)
class Candidate:
    """One executable relation skeleton and its answer frontier."""

    relations: Tuple[str, ...]
    answers: FrozenSet[str]
    frontier_sizes: Tuple[int, ...]
    edge_trace_count: int

    @property
    def depth(self) -> int:
        return len(self.relations)


class KGGraph:
    """Bidirectional multi-relational graph with set-valued traversal."""

    def __init__(self, triples: Iterable[Tuple[str, str, str]]):
        # head -> relation -> set(tail), augmented with inverse edges
        self.adj: Dict[str, Dict[str, Set[str]]] = defaultdict(lambda: defaultdict(set))
        self.entities: Set[str] = set()
        self.n_edges = 0
        for h, r, t in triples:
            if r.endswith(INV):
                raise ValueError(f"Base relation must not end in {INV}: {r}")
            self.adj[h][r].add(t)
            self.adj[t][r + INV].add(h)
            self.entities.update((h, t))
            self.n_edges += 1
        self.relation_vocab: Tuple[str, ...] = tuple(
            sorted({r for rs in self.adj.values() for r in rs})
        )
        self._candidate_cache: Dict[Tuple[str, int], Tuple[Candidate, ...]] = {}

    @classmethod
    def from_metaqa(cls, path: str | Path) -> "KGGraph":
        triples: List[Tuple[str, str, str]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("|")
                if len(parts) != 3:
                    raise ValueError(f"Malformed KB line: {line[:120]!r}")
                triples.append((parts[0], parts[1], parts[2]))
        return cls(triples)

    def has_edge(self, head: str, relation: str, tail: str) -> bool:
        return tail in self.adj.get(head, {}).get(relation, set())

    def neighbours(self, entity: str, relation: str) -> Set[str]:
        return self.adj.get(entity, {}).get(relation, set())

    def executable_candidates(self, subject: str, max_hops: int) -> Tuple[Candidate, ...]:
        """Enumerate every executable relation skeleton of length 1..max_hops.

        At each prefix we merge frontiers reached through the same relation
        sequence.  This is exact set-valued path execution; branching is driven
        by the actual graph rather than by a fixed template list.
        """

        key = (subject, max_hops)
        if key in self._candidate_cache:
            return self._candidate_cache[key]
        if subject not in self.entities:
            self._candidate_cache[key] = tuple()
            return tuple()

        out: List[Candidate] = []

        def expand(frontier: FrozenSet[str], seq: List[str], sizes: List[int]) -> None:
            if len(seq) == max_hops:
                return
            by_rel: Dict[str, Set[str]] = defaultdict(set)
            for entity in frontier:
                for relation, tails in self.adj.get(entity, {}).items():
                    by_rel[relation].update(tails)
            for relation in sorted(by_rel):
                nxt = frozenset(by_rel[relation])
                new_seq = seq + [relation]
                new_sizes = sizes + [len(nxt)]
                # Number of underlying (entity,edge) choices before aggregation.
                trace_count = sum(
                    len(self.adj.get(entity, {}).get(relation, set()))
                    for entity in frontier
                )
                out.append(
                    Candidate(
                        relations=tuple(new_seq),
                        answers=nxt,
                        frontier_sizes=tuple(new_sizes),
                        edge_trace_count=trace_count,
                    )
                )
                expand(nxt, new_seq, new_sizes)

        expand(frozenset([subject]), [], [])
        result = tuple(out)
        self._candidate_cache[key] = result
        return result

    def execute(self, subject: str, relations: Sequence[str]) -> FrozenSet[str]:
        frontier: FrozenSet[str] = frozenset([subject])
        for relation in relations:
            by_rel: Set[str] = set()
            for entity in frontier:
                by_rel.update(self.adj.get(entity, {}).get(relation, set()))
            frontier = frozenset(by_rel)
            if not frontier:
                break
        return frontier

    def stats(self) -> Dict[str, int]:
        return {
            "entities": len(self.entities),
            "triples": self.n_edges,
            "materialized_directed_edges": sum(
                len(tails) for rs in self.adj.values() for tails in rs.values()
            ),
            "relation_symbols": len(self.relation_vocab),
        }

    def find_witness_path(
        self, subject: str, relations: Sequence[str], target: str
    ) -> List[Tuple[str, str, str]]:
        """Return one concrete entity-level path for explainability."""

        def dfs(node: str, depth: int, trail: List[Tuple[str, str, str]]) -> bool:
            if depth == len(relations):
                return node == target
            relation = relations[depth]
            for nxt in sorted(self.adj.get(node, {}).get(relation, set())):
                trail.append((node, relation, nxt))
                if dfs(nxt, depth + 1, trail):
                    return True
                trail.pop()
            return False

        trail: List[Tuple[str, str, str]] = []
        if dfs(subject, 0, trail):
            return trail
        return []


_BRACKET = re.compile(r"\[(.+?)\]")


def extract_subject(question: str) -> str:
    match = _BRACKET.search(question)
    if not match:
        raise ValueError(f"No bracketed topic entity in question: {question!r}")
    return match.group(1)


def strip_markers(question: str) -> str:
    """Remove MetaQA's bracketed entity markers for encoder/prompt input."""

    return _BRACKET.sub(lambda m: m.group(1), question)


@dataclass(frozen=True)
class QAExample:
    question: str
    subject: str
    answers: FrozenSet[str]
    hop: int


def load_qa(path: str | Path, hop: int, limit: int | None = None) -> List[QAExample]:
    examples: List[QAExample] = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            line = line.rstrip("\n")
            if not line:
                continue
            question, answer_text = line.split("\t")
            examples.append(
                QAExample(
                    question=question,
                    subject=extract_subject(question),
                    answers=frozenset(answer_text.split("|")),
                    hop=hop,
                )
            )
    return examples
