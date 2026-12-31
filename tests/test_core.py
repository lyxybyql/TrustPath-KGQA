from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kgqa.graph import KGGraph  # noqa: E402
from kgqa.retrieval import fuse_scores  # noqa: E402
from kgqa.search import astar_search, ga_search, mcts_search, rank_by_utility  # noqa: E402


TRIPLES = [
    ("Inception", "directed_by", "Christopher Nolan"),
    ("Inception", "has_genre", "Action"),
    ("Inception", "starred_actors", "Leonardo DiCaprio"),
    ("Memento", "directed_by", "Christopher Nolan"),
    ("Memento", "has_genre", "Mystery"),
    ("Memento", "starred_actors", "Guy Pearce"),
    ("Interstellar", "directed_by", "Christopher Nolan"),
    ("Interstellar", "has_genre", "Science Fiction"),
]


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.g = KGGraph(TRIPLES)

    def test_bidirectional_and_execution(self):
        got = self.g.execute("Christopher Nolan", ("directed_by_inv", "has_genre"))
        self.assertEqual(got, frozenset({"Action", "Mystery", "Science Fiction"}))
        self.assertTrue(self.g.has_edge("Christopher Nolan", "directed_by_inv", "Inception"))

    def test_candidate_pool_and_witness(self):
        cands = [c for c in self.g.executable_candidates("Inception", 2) if c.depth == 2]
        keys = {c.relations for c in cands}
        self.assertIn(("directed_by", "directed_by_inv"), keys)
        wanted = next(c for c in cands if c.relations == ("directed_by", "directed_by_inv"))
        self.assertEqual(wanted.answers, frozenset({"Inception", "Memento", "Interstellar"}))
        trail = self.g.find_witness_path("Inception", ("directed_by", "directed_by_inv"), "Memento")
        self.assertEqual(trail[0], ("Inception", "directed_by", "Christopher Nolan"))
        self.assertEqual(trail[-1][-1], "Memento")


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.g = KGGraph(TRIPLES)
        self.cands = [c for c in self.g.executable_candidates("Inception", 2) if c.depth == 2]
        self.utility = {c.relations: (i + 1) / 100.0 for i, c in enumerate(sorted(self.cands, key=lambda c: c.relations))}

    def test_astar_finds_best_leaf_first(self):
        best = rank_by_utility(self.cands, self.utility)[0]
        trace = astar_search(self.cands, self.utility, top_k=3)
        self.assertEqual(trace.ranking[0], best)
        self.assertEqual(set(trace.ranking), set(rank_by_utility(self.cands, self.utility)[:3]))

    def test_ga_and_mcts_return_executable_keys(self):
        valid = {c.relations for c in self.cands}
        ga = ga_search(self.cands, self.utility, top_k=3, seed=7)
        mcts = mcts_search(self.cands, self.utility, top_k=3, seed=7)
        self.assertTrue(set(ga.ranking) <= valid)
        self.assertTrue(set(mcts.ranking) <= valid)
        self.assertEqual(len(ga.ranking), min(3, len(valid)))

    def test_fusion_range(self):
        dense = {c.relations: i * 0.1 for i, c in enumerate(self.cands)}
        lexical = {c.relations: 1.0 / (i + 1) for i, c in enumerate(self.cands)}
        fused = fuse_scores(lexical, dense, alpha=0.9)
        self.assertTrue(all(0.0 <= v <= 1.6 for v in fused.values()))


if __name__ == "__main__":
    unittest.main()
