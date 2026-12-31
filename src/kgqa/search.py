"""Heuristic path-search operators for executable relation skeletons.

All operators query the same cheap, bounded utility function (the dense
retrieval affinity) but explore the relation-prefix space differently:

* A*       : best-first branch-and-bound using an admissible upper bound on
             the best leaf utility below each prefix;
* GA       : population-based global search with uniform crossover and
             position-wise mutation over executable skeletons;
* MCTS     : tree search with UCB1 selection and utility-weighted rollouts.

The functions return ranked leaves plus a compact trace for auditing.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
import random
from typing import Callable, Dict, Iterable, List, Mapping, Sequence, Tuple

from .graph import Candidate

Key = Tuple[str, ...]


@dataclass
class SearchTrace:
    name: str
    ranking: List[Key]
    expanded: int
    evaluated_leaves: int
    extra: Dict[str, float]


def rank_by_utility(candidates: Sequence[Candidate], utility: Mapping[Key, float]) -> List[Key]:
    return [
        c.relations
        for c in sorted(
            candidates,
            key=lambda c: (utility.get(c.relations, 0.0), -len(c.answers), c.relations),
            reverse=True,
        )
    ]


def astar_search(
    candidates: Sequence[Candidate], utility: Mapping[Key, float], top_k: int = 6
) -> SearchTrace:
    """Best-first prefix search with an admissible completion upper bound."""

    import heapq

    # For every prefix, ubest is the largest leaf utility in its subtree.
    ubest: Dict[Key, float] = {}
    for c in candidates:
        u = float(utility.get(c.relations, 0.0))
        for d in range(len(c.relations) + 1):
            prefix = c.relations[:d]
            ubest[prefix] = max(ubest.get(prefix, -1e18), u)
    counter = 0
    heap: List[Tuple[float, int, Key]] = [(-ubest[()], counter, ())]
    expanded = 0
    ranked: List[Key] = []
    seen_leaves = set()
    leaf_set = {c.relations for c in candidates}
    while heap and len(ranked) < top_k:
        neg_bound, _, prefix = heapq.heappop(heap)
        expanded += 1
        if prefix in leaf_set:
            if prefix not in seen_leaves:
                seen_leaves.add(prefix)
                ranked.append(prefix)
            continue
        children = {c.relations[: len(prefix) + 1] for c in candidates if c.relations[: len(prefix)] == prefix and len(c.relations) > len(prefix)}
        for child in children:
            counter += 1
            heapq.heappush(heap, (-ubest[child], counter, child))
    return SearchTrace("A*", ranked, expanded, len(candidates), {"root_bound": ubest.get((), 0.0)})


def ga_search(
    candidates: Sequence[Candidate],
    utility: Mapping[Key, float],
    top_k: int = 6,
    population_size: int = 24,
    generations: int = 18,
    elite: int = 4,
    crossover_rate: float = 0.9,
    mutation_rate: float = 0.25,
    seed: int = 0,
) -> SearchTrace:
    """Genetic search over executable relation skeletons."""

    rng = random.Random(seed)
    keys = [c.relations for c in candidates]
    if not keys:
        return SearchTrace("GA", [], 0, 0, {})
    depth = len(keys[0])
    key_set = set(keys)

    def fitness(key: Key) -> float:
        return float(utility.get(key, 0.0))

    initial = rank_by_utility(candidates, utility)[: max(1, population_size // 2)]
    rest = [k for k in keys if k not in initial]
    rng.shuffle(rest)
    pop = list(dict.fromkeys(initial + rest[: population_size - len(initial)]))[:population_size]

    def tournament() -> Key:
        if len(pop) == 1:
            return pop[0]
        a, b = rng.sample(pop, k=2)
        return a if fitness(a) >= fitness(b) else b

    best_history: List[float] = []
    for _ in range(generations):
        pop = sorted(pop, key=fitness, reverse=True)
        best_history.append(fitness(pop[0]))
        new_pop = pop[:elite]
        attempts = 0
        while len(new_pop) < population_size and attempts < population_size * 20:
            attempts += 1
            p1, p2 = tournament(), tournament()
            if rng.random() < crossover_rate and depth > 1:
                cut = rng.randrange(1, depth)
                child = p1[:cut] + p2[cut:]
            else:
                child = p1
            if child not in key_set:
                child = p1
            if rng.random() < mutation_rate:
                pos = rng.randrange(depth)
                pool = {k[pos] for k in keys}
                replacement = rng.choice(sorted(pool))
                mutant = child[:pos] + (replacement,) + child[pos + 1 :]
                if mutant in key_set:
                    child = mutant
            if child not in new_pop:
                new_pop.append(child)
        pop = new_pop
    pop = sorted(pop, key=fitness, reverse=True)
    return SearchTrace(
        "GA",
        pop[:top_k],
        generations * population_size,
        len(candidates),
        {"best_history_last": best_history[-1] if best_history else 0.0},
    )


def mcts_search(
    candidates: Sequence[Candidate],
    utility: Mapping[Key, float],
    top_k: int = 6,
    simulations: int = 96,
    c_uct: float = 1.25,
    rollout_temperature: float = 0.08,
    seed: int = 0,
) -> SearchTrace:
    """UCT search over the executable prefix tree with stochastic rollouts."""

    rng = random.Random(seed)
    if not candidates:
        return SearchTrace("MCTS", [], 0, 0, {})
    children: Dict[Key, List[Key]] = defaultdict(list)
    leaves_by_prefix: Dict[Key, List[Key]] = defaultdict(list)
    for cand in candidates:
        key = cand.relations
        for d in range(len(key)):
            children[key[:d]].append(key[: d + 1])
            leaves_by_prefix[key[:d]].append(key)
        leaves_by_prefix[key].append(key)
    for k in children:
        children[k] = sorted(set(children[k]))
    visits: Dict[Key, int] = defaultdict(int)
    value_sum: Dict[Key, float] = defaultdict(float)
    expanded = 0

    def rollout(prefix: Key) -> Key:
        leaves = leaves_by_prefix[prefix]
        if len(leaves) == 1:
            return leaves[0]
        maxu = max(utility.get(x, 0.0) for x in leaves)
        weights = [math.exp((utility.get(x, 0.0) - maxu) / rollout_temperature) for x in leaves]
        return rng.choices(leaves, weights=weights, k=1)[0]

    # Seed every root child with one rollout so that UCB values are defined.
    for child in children[()]:
        leaf = rollout(child)
        r = float(utility.get(leaf, 0.0))
        for d in range(1, len(child) + 1):
            node = child[:d]
            visits[node] += 1
            value_sum[node] += r
            expanded += 1
    for _ in range(max(0, simulations - len(children[()]))):
        prefix: Key = ()
        while prefix in children:
            options = children[prefix]
            total = visits[prefix] if prefix else sum(visits[x] for x in options)
            best, best_score = options[0], -1e18
            for child in options:
                n = visits[child]
                if n == 0:
                    score = 1e18
                else:
                    q = value_sum[child] / n
                    score = q + c_uct * math.sqrt(math.log(max(1, total)) / n)
                if score > best_score:
                    best, best_score = child, score
            prefix = best
        leaf = rollout(prefix)
        reward = float(utility.get(leaf, 0.0))
        for d in range(1, len(prefix) + 1):
            node = prefix[:d]
            visits[node] += 1
            value_sum[node] += reward
            expanded += 1
    leaves = [c.relations for c in candidates]
    # Visit count is the primary statistic; mean value breaks ties.
    ranked = sorted(
        leaves,
        key=lambda x: (visits[x], value_sum[x] / max(1, visits[x]), utility.get(x, 0.0)),
        reverse=True,
    )
    return SearchTrace(
        "MCTS",
        ranked[:top_k],
        expanded,
        len(candidates),
        {"max_visits": float(visits[ranked[0]]) if ranked else 0.0},
    )


def hybrid_candidates(
    candidates: Sequence[Candidate],
    retrieval_scores: Mapping[Key, float],
    retrieval_k: int = 4,
    per_search_k: int = 2,
    seed: int = 0,
) -> Tuple[List[Key], Dict[str, SearchTrace]]:
    """Combine complementary heuristic searches without querying the LLM yet.

    The output is an ordered, duplicate-free shortlist: retrieval leaders are
    followed by the best distinct leaves discovered by A*, GA, and MCTS.
    """

    ranked_ret = rank_by_utility(candidates, retrieval_scores)
    traces: Dict[str, SearchTrace] = {}
    traces["retrieval"] = SearchTrace("retrieval", ranked_ret, len(candidates), len(candidates), {})
    traces["A*"] = astar_search(candidates, retrieval_scores, top_k=per_search_k)
    traces["GA"] = ga_search(candidates, retrieval_scores, top_k=per_search_k, seed=seed)
    traces["MCTS"] = mcts_search(candidates, retrieval_scores, top_k=per_search_k, seed=seed)
    shortlist: List[Key] = []
    for key in ranked_ret[:retrieval_k]:
        if key not in shortlist:
            shortlist.append(key)
    for name in ("A*", "GA", "MCTS"):
        for key in traces[name].ranking:
            if key not in shortlist:
                shortlist.append(key)
    return shortlist, traces
