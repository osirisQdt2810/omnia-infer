"""``qwen3.fused_decode`` end to end (§6.12 level 3) on a real Qwen3 checkpoint: stock mlx-lm
against the fused decode step, in one process, interleaved, JSON out.

    python extensions/mlx/bench/models/qwen3/bench_qwen3_decode.py <mlx model folder>
        [--rounds 5] [--tokens 256] [--prompt-tokens 512] [--prompts 4] [--out result.json]

The model loads once; each round runs every prompt with mlx-lm's own ``generate_step``
(greedy) on the stock layers, then again with the fused layers swapped in (the same arrays),
then swaps them back, so drift (heat, other load) hits both sides. Per side and round: TTFT
(the prompt and the first token) and decode tokens a second after it, each the median over the
prompts; the result gives each side's median over the rounds and the ratios. Every fused
continuation is compared with the stock one token for token. A warm-up round is not counted.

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
    for _src in (_ROOT / "kernels" / "src", _ROOT / "extensions" / "mlx" / "src"):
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
                 prompts: int) -> None:
        import mlx.core as mx
        from mlx_lm import load

        self._mx = mx
        self.model, tokenizer = load(model_path)
        self.rounds, self.tokens = rounds, tokens
        self.prompts = []
        for text in PROMPTS[:prompts]:
            ids = tokenizer.encode(text)
            self.prompts.append((ids * (prompt_tokens // len(ids) + 1))[:prompt_tokens])
        self._stock, self._fused = self._swaps()

    def _swaps(self) -> tuple[list, list]:
        from omnia_ext_mlx.models.qwen3.block import FusedDecoderBlock
        from omnia_ext_mlx.system.checks import SystemChecks
        from omnia_kernels.core.dispatch import Dispatcher
        from omnia_kernels.core.registry import OpRegistry

        report = SystemChecks().run()
        if not report.ok:
            raise SystemExit(f"the extension cannot run here: {report.reason}")
        dispatcher = Dispatcher(OpRegistry.default(), report.device)
        stock, fused = [], []
        for name, module in self.model.named_modules():
            block = FusedDecoderBlock.wrap(module, dispatcher)
            if block is not None:
                stock.append((name, module))
                fused.append((name, block))
        if not fused:
            raise SystemExit("no decoder layer can be fused: is this a 4-bit Qwen3?")
        return stock, fused

    def run(self) -> dict[str, Any]:
        sides: dict[str, dict[str, list[float]]] = {
            side: {"ttft_ms": [], "decode_tps": []} for side in ("stock", "fused")}
        agree = total = 0
        for index in range(self.rounds + 1):
            outputs = {}
            for side in ("stock", "fused"):
                ttfts, rates, outputs[side] = self._side(side)
                if index:
                    sides[side]["ttft_ms"].append(statistics.median(ttfts) * 1e3)
                    sides[side]["decode_tps"].append(statistics.median(rates))
            for ours, theirs in zip(outputs["fused"], outputs["stock"], strict=True):
                total += 1
                agree += ours == theirs
            print(json.dumps({"round": index, **{s: {k: v[-1] if v and index else None
                                                    for k, v in sides[s].items()}
                                                 for s in sides}}), file=sys.stderr)
        return self._summary(sides, agree, total)

    def _side(self, side: str) -> tuple[list[float], list[float], list[list[int]]]:
        from mlx.utils import tree_unflatten

        if side == "fused":
            self.model.update_modules(tree_unflatten(self._fused))
        try:
            results = [self._generate(ids) for ids in self.prompts]
        finally:
            self.model.update_modules(tree_unflatten(self._stock))
        return ([r[0] for r in results], [r[1] for r in results], [r[2] for r in results])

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

    def _summary(self, sides: dict, agree: int, total: int) -> dict[str, Any]:
        medians = {side: {k: round(statistics.median(v), 2) for k, v in values.items()}
                   for side, values in sides.items()}
        stock, fused = medians["stock"], medians["fused"]
        return {"rounds": self.rounds, "tokens": self.tokens, "prompts": len(self.prompts),
                "layers_fused": len(self._fused), "runs": sides, "median": medians,
                "decode_ratio": round(fused["decode_tps"] / stock["decode_tps"], 3),
                "ttft_ratio": round(fused["ttft_ms"] / stock["ttft_ms"], 3),
                "identical_continuations": f"{agree}/{total}"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="qwen3.fused_decode against stock mlx-lm")
    parser.add_argument("model", help="an MLX 4-bit Qwen3 folder")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--prompt-tokens", type=int, default=512)
    parser.add_argument("--prompts", type=int, default=4, choices=range(1, len(PROMPTS) + 1))
    parser.add_argument("--out", help="write the JSON here as well")
    args = parser.parse_args(argv)
    result = DecodeBench(args.model, args.rounds, args.tokens, args.prompt_tokens,
                         args.prompts).run()
    text = json.dumps(result, indent=1)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
