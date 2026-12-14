"""``qwen3.fused_decode`` end to end (§6.12 level 3) on a real Qwen3 checkpoint: stock mlx-lm
against the fused decode step, in one process, interleaved, JSON out.

    python extensions/mlx/bench/models/qwen3/bench_qwen3_decode.py <mlx model folder>
        [--rounds 5] [--tokens 256] [--prompt-tokens 512] [--prompts 4] [--exact]
        [--out result.json]

The model loads once; each round runs every prompt with mlx-lm's own ``generate_step``
(greedy) on the stock layers and right after on the fused ones swapped in (the same arrays),
the order alternating from one prompt to the next, so drift (heat, other load) hits every side.
``--exact`` adds a third side, the fused layers with ``exact = true``'s bit-identical kernels.
Each run gives TTFT (the prompt and the first token) and decode tokens a second after it; the
result gives each side's medians over every run, and its ratios to stock: ``decode_paired``,
the median of each prompt's own ratio (the measure a burst of other load disturbs least),
``decode`` the ratio of the medians (higher is faster for both), and ``ttft`` the ratio of the
median TTFTs (lower is faster).
Every fused continuation is compared with the stock one token for token, and once more teacher-
forced: each side is fed the stock continuation, and the result counts the steps whose next
token agrees and the largest logit difference. A warm-up round is not counted.

    DecodeBench  ``run()``: the rounds, the medians, the ratios and the agreement
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):  # run as a script from a checkout: the two src folders
    _ROOT = Path(__file__).resolve().parents[5]
    for _src in (_ROOT / "extensions" / "kernels" / "src", _ROOT / "extensions" / "mlx" / "src"):
        sys.path.insert(0, str(_src))

#: Varied prompts, cut to ``--prompt-tokens`` tokens (repeated where short).
PROMPTS = (
    "Explain how memory bandwidth bounds the speed of token generation on a laptop, with "
    "numbers for a four billion parameter model quantised to four bits.",
    "Write a short story about a lighthouse keeper who discovers that the light has been "
    "signalling to ships that no longer exist.",
    "List the steps to make a sourdough starter from scratch, and what can go wrong at each.",
    "Summarise the causes and consequences of the printing press for European science, in "
    "the style of a patient teacher.",
)


class DecodeBench:
    def __init__(self, model_path: str, rounds: int, tokens: int, prompt_tokens: int,
                 prompts: int, exact: bool = False) -> None:
        import mlx.core as mx
        from mlx_lm import load

        self._mx = mx
        self.model, tokenizer = load(model_path)
        self.rounds, self.tokens = rounds, tokens
        self.prompts = []
        for text in PROMPTS[:prompts]:
            ids = tokenizer.encode(text)
            self.prompts.append((ids * (prompt_tokens // len(ids) + 1))[:prompt_tokens])
        self._swapped = {"fused": self._swaps({})}
        self._stock = [(name, module) for name, module in self.model.named_modules()
                       if name in dict(self._swapped["fused"])]
        if exact:
            from omnia_ext_mlx.models.qwen3.decode import Qwen3FusedDecode

            self._swapped["exact"] = self._swaps(dict(Qwen3FusedDecode.EXACT))

    def _swaps(self, override: dict[str, str]) -> list:
        from omnia_ext_mlx.models.qwen3.block import FusedDecoderBlock
        from omnia_ext_mlx.system.checks import SystemChecks
        from omnia_kernels.core.dispatch import Dispatcher
        from omnia_kernels.core.registry import OpRegistry

        report = SystemChecks().run()
        if not report.ok:
            raise SystemExit(f"the extension cannot run here: {report.reason}")
        dispatcher = Dispatcher(OpRegistry.default(), report.device, override=override)
        fused = [(name, block) for name, module in self.model.named_modules()
                 if (block := FusedDecoderBlock.wrap(module, dispatcher)) is not None]
        if not fused:
            raise SystemExit("no decoder layer can be fused: is this a 4-bit Qwen3?")
        return fused

    def run(self) -> dict[str, Any]:
        """Each round runs every prompt on every side back to back (a pair, or a triple with
        ``--exact``), the order alternating from one to the next, so a burst of other load
        hits one comparison rather than a whole side."""
        names = ("stock", *self._swapped)
        runs: dict[str, dict[str, list[float]]] = {
            side: {"ttft_ms": [], "decode_tps": []} for side in names}
        paired: dict[str, list[float]] = {side: [] for side in self._swapped}
        agree = {side: 0 for side in self._swapped}
        total = turn = 0
        last: dict[str, list[list[int]]] = {side: [] for side in names}
        for index in range(self.rounds + 1):
            outputs: dict[str, list[list[int]]] = {side: [] for side in names}
            for ids in self.prompts:
                measured = {}
                for side in names if turn % 2 == 0 else names[::-1]:
                    ttft, rate, tokens = self._side(side, ids)
                    measured[side] = rate
                    outputs[side].append(tokens)
                    if index:
                        runs[side]["ttft_ms"].append(round(ttft * 1e3, 2))
                        runs[side]["decode_tps"].append(round(rate, 2))
                turn += 1
                if index:
                    for side in self._swapped:
                        paired[side].append(measured[side] / measured["stock"])
            total += len(self.prompts)
            last = outputs
            for side in self._swapped:
                agree[side] += sum(ours == theirs for ours, theirs
                                   in zip(outputs[side], outputs["stock"], strict=True))
            if index:
                print(json.dumps({"round": index, **{
                    side: round(statistics.median(paired[side][-len(self.prompts):]), 3)
                    for side in self._swapped}}), file=sys.stderr)
        result = self._summary(runs, paired, agree, total)
        for side in self._swapped:
            result["ratios"][side]["teacher_forced"] = self._forced(side, last["stock"])
        return result

    def _forced(self, side: str, continuations: list[list[int]]) -> dict[str, Any]:
        """Each prompt and its stock continuation fed to stock and to ``side``: how many next
        tokens agree, and the largest absolute logit difference."""
        from mlx.utils import tree_unflatten
        from mlx_lm.models.cache import make_prompt_cache

        mx = self._mx
        same = steps = 0
        worst = 0.0
        for ids, tokens in zip(self.prompts, continuations, strict=True):
            logits = {}
            for name in ("stock", side):
                if name != "stock":
                    self.model.update_modules(tree_unflatten(self._swapped[name]))
                try:
                    cache = make_prompt_cache(self.model)
                    self.model(mx.array(ids)[None], cache=cache)
                    rows = [self.model(mx.array([[t]]), cache=cache)[0, -1] for t in tokens]
                    logits[name] = mx.stack(rows).astype(mx.float32)
                    mx.eval(logits[name])
                finally:
                    self.model.update_modules(tree_unflatten(self._stock))
            steps += len(tokens)
            same += int((mx.argmax(logits["stock"], -1) == mx.argmax(logits[side], -1)).sum())
            worst = max(worst, float(mx.abs(logits["stock"] - logits[side]).max()))
        return {"next_token_agreement": round(same / steps, 4), "max_logit_diff": round(worst, 3)}

    def _side(self, side: str, ids: list[int]) -> tuple[float, float, list[int]]:
        from mlx.utils import tree_unflatten

        if side != "stock":
            self.model.update_modules(tree_unflatten(self._swapped[side]))
        try:
            return self._generate(ids)
        finally:
            self.model.update_modules(tree_unflatten(self._stock))

    def _generate(self, ids: list[int]) -> tuple[float, float, list[int]]:
        from mlx_lm.generate import generate_step
        from mlx_lm.sample_utils import make_sampler

        mx = self._mx
        tokens = []
        start = time.perf_counter()
        first = start
        steps = generate_step(mx.array(ids), self.model, max_tokens=self.tokens,
                              sampler=make_sampler(0.0))
        for token, _ in steps:
            if not tokens:
                first = time.perf_counter()
            tokens.append(int(token))
        end = time.perf_counter()
        return first - start, (len(tokens) - 1) / (end - first), tokens

    def _summary(self, runs: dict, paired: dict[str, list[float]], agree: dict[str, int],
                 total: int) -> dict[str, Any]:
        medians = {side: {k: round(statistics.median(v), 2) for k, v in values.items()}
                   for side, values in runs.items()}
        stock = medians["stock"]
        ratios = {side: {"decode_paired": round(statistics.median(paired[side]), 3),
                         "decode": round(m["decode_tps"] / stock["decode_tps"], 3),
                         "ttft": round(m["ttft_ms"] / stock["ttft_ms"], 3),
                         "identical_continuations": f"{agree[side]}/{total}"}
                  for side, m in medians.items() if side != "stock"}
        return {"rounds": self.rounds, "tokens": self.tokens, "prompts": len(self.prompts),
                "layers_fused": len(self._stock), "runs": runs, "median": medians,
                "ratios": ratios}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="qwen3.fused_decode against stock mlx-lm")
    parser.add_argument("model", help="an MLX 4-bit Qwen3 folder")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--prompt-tokens", type=int, default=512)
    parser.add_argument("--prompts", type=int, default=4, choices=range(1, len(PROMPTS) + 1))
    parser.add_argument("--exact", action="store_true",
                        help="add the fused layers with the bit-identical kernels as a side")
    parser.add_argument("--out", help="write the JSON here as well")
    args = parser.parse_args(argv)
    result = DecodeBench(args.model, args.rounds, args.tokens, args.prompt_tokens,
                         args.prompts, args.exact).run()
    text = json.dumps(result, indent=1)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
