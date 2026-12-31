"""Local Qwen2.5 semantic planner for relation-path search.

The LLM is a *guide*, not a fact store: it proposes a relation chain but every
proposed step must be executable in the knowledge graph.  This separation is
central to the hallucination-control argument in the paper.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .graph import strip_markers
from .relations import PLANNER_DEMONSTRATIONS, RELATION_CATALOG


SYSTEM_PROMPT = (
    "You are a precise knowledge-graph query planner. "
    "Translate an English movie question into an ordered relation path. "
    "Use only relations from the catalog. Return JSON only."
)


def build_messages(question: str) -> List[Dict[str, str]]:
    catalog = "\n".join(f"- {name}: {desc}" for name, desc in RELATION_CATALOG.items())
    demos = []
    for q, chain in PLANNER_DEMONSTRATIONS:
        demos.append({"role": "user", "content": f"QUESTION: {q}"})
        demos.append({"role": "assistant", "content": json.dumps({"relations": chain}, ensure_ascii=False)})
    user = (
        "Relation catalog (direction is from the subject on the left to the object on the right):\n"
        + catalog
        + "\n\nRules:\n"
        "1. Start from the entity in the question, which may be a movie, person, year, language, genre, rating, or tag.\n"
        "2. Use inverse relations (_inv) when the question starts from a director, actor, writer, year, genre, language, rating, or tag.\n"
        "3. Use 1, 2, or 3 relations according to the question's semantic depth.\n"
        "4. A chain that goes movie -> attribute -> movie -> another attribute is common for 'same/shared' questions.\n"
        "5. Output exactly a JSON object of the form {\"relations\": [\"relation_1\", ...]} and nothing else.\n\n"
        f"QUESTION: {strip_markers(question)}"
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, *demos, {"role": "user", "content": user}]


_JSON_RE = re.compile(r"\{[^{}]*\"relations\"[^{}]*\}", re.S)


def parse_relations(text: str) -> Optional[Tuple[str, ...]]:
    """Parse the first relation JSON object from a model response."""

    candidates = _JSON_RE.findall(text)
    if not candidates:
        # tolerate a bare JSON list or fenced JSON
        match = re.search(r"\[(.*?)\]", text, re.S)
        if not match:
            return None
        try:
            raw = json.loads("[" + match.group(1) + "]")
        except Exception:
            return None
        if isinstance(raw, list) and all(isinstance(x, str) for x in raw):
            return tuple(x.strip() for x in raw if x.strip())
        return None
    for blob in candidates:
        try:
            obj = json.loads(blob)
            rels = obj.get("relations")
            if isinstance(rels, list) and all(isinstance(x, str) for x in rels):
                cleaned = tuple(x.strip() for x in rels if x.strip())
                if cleaned and all(x in RELATION_CATALOG for x in cleaned):
                    return cleaned
        except Exception:
            continue
    return None


def describe_chain(relations: Sequence[str]) -> str:
    """Render a relation skeleton as a readable arrow chain."""

    parts = []
    for relation in relations:
        desc = RELATION_CATALOG.get(relation, "?")
        parts.append(f"{relation} ({desc})")
    return " -> ".join(parts)


def build_judge_messages(question: str, candidates: Sequence[Sequence[str]]) -> List[Dict[str, str]]:
    lines = []
    for i, chain in enumerate(candidates, 1):
        lines.append(f"{i}. {describe_chain(chain)}")
    body = (
        "Choose the single relation path that correctly transforms the question's starting entity into the requested answer.\n"
        "Read directions carefully. In a 'movies directed by X' question starting from a director, use directed_by_inv first. "
        "For a 'shared attribute' question (same director/actor/writer/genre/year), first traverse to the shared attribute, "
        "then traverse its inverse to other movies, then apply the final asked relation if needed.\n\n"
        f"Question: {strip_markers(question)}\n\n"
        "Candidate executable paths:\n" + "\n".join(lines) + "\n\n"
        "Reply with the number of the best candidate only."
    )
    return [
        {"role": "system", "content": "You are a careful movie knowledge-graph query planner. Reply with a single number."},
        {"role": "user", "content": body},
    ]


def parse_choice(text: str, n_candidates: int) -> Optional[int]:
    """Return the first valid 1-based candidate number in a reply."""

    for match in re.finditer(r"\d+", text):
        value = int(match.group())
        if 1 <= value <= n_candidates:
            return value
    return None


@dataclass
class LLMConfig:
    model_path: str = os.environ.get(
        "TRUSTPATH_QWEN", r"D:\Anaconda_envs\models\Qwen2.5-1.5B-Instruct"
    )
    max_new_tokens: int = 96
    batch_size: int = 8
    use_few_shot: bool = True


class QwenPlanner:
    """Lazy-loading wrapper around a local instruction-tuned causal LM."""

    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig()
        self.model = None
        self.tokenizer = None

    def load(self) -> None:
        if self.model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        raw_messages = build_messages("who directed the film X")
        if not self.config.use_few_shot:
            raw_messages = [raw_messages[0], raw_messages[-1]]
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_path, local_files_only=True)
        self.tokenizer.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_path,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        ).to("cuda")
        self.model.eval()

    def generate_one(self, question: str) -> str:
        self.load()
        import torch

        messages = build_messages(question)
        if not self.config.use_few_shot:
            messages = [messages[0], messages[-1]]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    def choose_candidate(self, question: str, candidates: Sequence[Sequence[str]]) -> dict:
        """Ask the LLM to rerank a short list of executable skeletons.

        Returns the selected 1-based index, raw reply, and first-token
        probabilities over the candidate numbers.  The latter form the raw
        semantic confidence used by the calibration layer.
        """

        self.load()
        import torch

        messages = build_judge_messages(question, candidates)
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=8,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=self.tokenizer.eos_token_id,
                output_scores=True,
                return_dict_in_generate=True,
            )
        generated = out.sequences[0][inputs["input_ids"].shape[1] :]
        response = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        first_logits = out.scores[0][0].float()
        number_logits = []
        for i in range(1, len(candidates) + 1):
            variants = [str(i), " " + str(i)]
            ids = []
            for s in variants:
                toks = self.tokenizer.encode(s, add_special_tokens=False)
                if len(toks) == 1:
                    ids.append(toks[0])
            if not ids:
                number_logits.append(-1e9)
            else:
                number_logits.append(float(torch.max(first_logits[ids]).item()))
        probs_t = torch.softmax(torch.tensor(number_logits, device="cuda"), dim=0)
        choice = parse_choice(response, len(candidates))
        return {
            "index": choice,
            "response": response,
            "number_probs": [float(x) for x in probs_t.cpu()],
        }

    def generate_batch(self, questions: Sequence[str]) -> List[str]:
        """Batched greedy decoding; falls back to one-by-one on cancellation."""

        self.load()
        import torch

        responses: List[str] = []
        for start in range(0, len(questions), self.config.batch_size):
            batch = questions[start : start + self.config.batch_size]
            texts = []
            for question in batch:
                messages = build_messages(question)
                if not self.config.use_few_shot:
                    messages = [messages[0], messages[-1]]
                texts.append(
                    self.tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                )
            self.tokenizer.padding_side = "left"
            enc = self.tokenizer(texts, return_tensors="pt", padding=True).to(self.model.device)
            with torch.no_grad():
                out = self.model.generate(
                    **enc,
                    max_new_tokens=self.config.max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    pad_token_id=self.tokenizer.eos_token_id,
                    use_cache=True,
                )
            prompt_len = enc["input_ids"].shape[1]
            for row in out:
                responses.append(
                    self.tokenizer.decode(row[prompt_len:], skip_special_tokens=True).strip()
                )
        return responses
