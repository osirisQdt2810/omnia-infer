#!/usr/bin/env python3
"""Measure text-recognition engines on scanned book pages (1.6, D51): accuracy and seconds per
page, the evidence behind the OCR worker's readers.

    python -m scripts.bench.ocr_engines --engines apple_vision,rapidocr,tesseract,doctr \\
        --model-dir <folder with detector.onnx and recognizer.onnx> --runs 3 --out ocr.json

Run it with a Python that has the engines' packages: the ``rapidocr`` engine's own env
(``<home>/engines/rapidocr/...``, its lock), plus the ``apple_vision`` engine's lock for Apple's
Vision, ``onnxtr`` for docTR and the ``tesseract`` command for Tesseract, each skipped with a line
where it is missing. The pages are made here,
never taken from a book: public-domain text (Austen, Dickens) set in a serif font in one and two
columns under a heading, each also as a simulated scan (a tilt, blur, uneven light, noise,
~200 dpi JPEG) and a hard scan (more of each, ~150 dpi); ``--pages DIR`` writes them out.

Per engine and page: the character and word error rates of its plain text in reading order
(whitespace collapsed, so a wrong column order counts as errors), the paragraphs it found (a
blank line between them) against the page's own, and the median seconds of ``--runs`` warm
reads. The shipped readers go through the worker's own layout
(``omnia_infer.engines.ocr.worker.layout``); Tesseract keeps its own; docTR's words go through ours.
``--json`` re-renders the table from an earlier run's file.
"""

from __future__ import annotations

import abc
import argparse
import dataclasses
import importlib.util
import json
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

#: Public-domain paragraphs (Pride and Prejudice, 1813; A Tale of Two Cities, 1859), plus one of
#: our own with figures in it.
PARAGRAPHS = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, "
    "must be in want of a wife.",
    "However little known the feelings or views of such a man may be on his first entering a "
    "neighbourhood, this truth is so well fixed in the minds of the surrounding families, that "
    "he is considered the rightful property of some one or other of their daughters.",
    "My dear Mr. Bennet, said his lady to him one day, have you heard that Netherfield Park is "
    "let at last? Mr. Bennet replied that he had not.",
    "But it is, returned she; for Mrs. Long has just been here, and she told me all about it. "
    "Mr. Bennet made no answer. Do you not want to know who has taken it? cried his wife "
    "impatiently.",
    "You want to tell me, and I have no objection to hearing it. This was invitation enough. "
    "Why, my dear, you must know, Mrs. Long says that Netherfield is taken by a young man of "
    "large fortune from the north of England.",
    "It was the best of times, it was the worst of times, it was the age of wisdom, it was the "
    "age of foolishness, it was the epoch of belief, it was the epoch of incredulity, it was the "
    "season of Light, it was the season of Darkness.",
    "There were a king with a large jaw and a queen with a plain face, on the throne of England; "
    "there were a king with a large jaw and a queen with a fair face, on the throne of France.",
    "In 1775 the price of bread rose by 12 per cent, and the clerks at Tellson's Bank counted "
    "3,482 guineas before noon; nobody asked why.",
)
HEADING = "CHAPTER I"
FOLIO = "7"
#: Serif fonts tried in order (macOS, Linux, Windows); Pillow's own font when none is there.
SERIF_FONTS = ("/System/Library/Fonts/Supplemental/Times New Roman.ttf",
               "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
               "C:/Windows/Fonts/times.ttf")


@dataclasses.dataclass(frozen=True)
class Scan:
    """How a clean page is degraded into a scan: its tilt (degrees), blur, light falloff, noise
    and the scale and JPEG quality it is saved at."""

    tilt: float
    blur: float
    falloff: float
    noise: float
    scale: float
    quality: int


SCANS = {"scan": Scan(0.9, 1.1, 0.18, 14, 0.7, 55), "hard": Scan(1.6, 1.6, 0.3, 24, 0.5, 40)}


@dataclasses.dataclass(frozen=True)
class Page:
    """One bench page: its name, its image (PIL, RGB) and the text it holds in reading order."""

    name: str
    image: Any = dataclasses.field(repr=False)
    truth: str


class PageMaker:
    """Sets the paragraphs on a letter-size page (1700 x 2200 at 200 dpi) and scans it."""

    def __init__(self, font: str = "", size: tuple[int, int] = (1700, 2200)) -> None:
        self.font = font or next((f for f in SERIF_FONTS if Path(f).is_file()), "")
        self.size = size

    def pages(self) -> list[Page]:
        out = []
        for columns in (1, 2):
            clean, truth = self.render(columns)
            out.append(Page(f"{columns}col-clean", clean.convert("RGB"), truth))
            for name, scan in SCANS.items():
                out.append(Page(f"{columns}col-{name}", self.scanned(clean, scan, columns),
                                truth))
        return out

    def render(self, columns: int, margin: int = 150, gap: int = 80, points: int = 34):
        """The clean page (grey, 8-bit) with ``columns`` columns, and its text."""
        from PIL import Image, ImageDraw

        image = Image.new("L", self.size, 255)
        draw = ImageDraw.Draw(image)
        body, heading = self._font(points), self._font(52)
        width = self.size[0]
        draw.text(((width - draw.textlength(HEADING, font=heading)) / 2, margin), HEADING,
                  font=heading, fill=0)
        paragraphs = PARAGRAPHS if columns == 2 else PARAGRAPHS[:6]
        column_width = (width - 2 * margin - gap * (columns - 1)) // columns
        per_column = -(-len(paragraphs) // columns)
        for column in range(columns):
            x, y = margin + column * (column_width + gap), margin + 110
            for paragraph in paragraphs[column * per_column:(column + 1) * per_column]:
                for line in self._wrapped(draw, paragraph, body, column_width):
                    draw.text((x, y), line, font=body, fill=0)
                    y += int(points * 1.35)
                y += int(points * 0.6)
        draw.text(((width - draw.textlength(FOLIO, font=body)) / 2, self.size[1] - margin),
                  FOLIO, font=body, fill=0)
        return image, "\n".join((HEADING, *paragraphs, FOLIO))

    @staticmethod
    def scanned(image: Any, scan: Scan, seed: int) -> Any:
        """``image`` as a ``scan`` would see it, back from a JPEG (RGB)."""
        import io

        import numpy as np
        from PIL import Image, ImageFilter

        tilted = image.rotate(scan.tilt, resample=Image.BICUBIC, fillcolor=242)
        pixels = np.asarray(tilted.filter(ImageFilter.GaussianBlur(scan.blur)), np.float32)
        height, width = pixels.shape
        light = 1.0 - scan.falloff * (1.0 - np.arange(width, dtype=np.float32) / width)
        noise = np.random.default_rng(seed).normal(0.0, scan.noise, pixels.shape)
        out = Image.fromarray(np.clip(pixels * light * 0.85 + 25 + noise, 0, 255)
                              .astype(np.uint8))
        out = out.resize((int(width * scan.scale), int(height * scan.scale)), Image.BILINEAR)
        buffer = io.BytesIO()
        out.save(buffer, format="JPEG", quality=scan.quality)
        return Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")

    def _font(self, points: int) -> Any:
        from PIL import ImageFont

        return ImageFont.truetype(self.font, points) if self.font else ImageFont.load_default(
            points)

    @staticmethod
    def _wrapped(draw: Any, text: str, font: Any, width: int) -> list[str]:
        lines, current = [], ""
        for word in text.split():
            trial = f"{current} {word}".strip()
            if current and draw.textlength(trial, font=font) > width:
                lines.append(current)
                current = word
            else:
                current = trial
        return [*lines, current] if current else lines


class TextScore:
    """Character and word error rates, whitespace collapsed (reading order counts)."""

    @staticmethod
    def distance(heard: Sequence[Any], truth: Sequence[Any]) -> int:
        previous = list(range(len(truth) + 1))
        for i, h in enumerate(heard, 1):
            current = [i]
            for j, t in enumerate(truth, 1):
                current.append(min(previous[j] + 1, current[j - 1] + 1,
                                   previous[j - 1] + (h != t)))
            previous = current
        return previous[-1]

    @classmethod
    def cer(cls, heard: str, truth: str) -> float:
        heard, truth = " ".join(heard.split()), " ".join(truth.split())
        return cls.distance(heard, truth) / len(truth) if truth else float(bool(heard))

    @staticmethod
    def paragraphs(text: str) -> int:
        """The blank-line separated paragraphs of ``text``."""
        return sum(1 for part in text.split("\n\n") if part.strip())

    @classmethod
    def wer(cls, heard: str, truth: str) -> float:
        heard_words, truth_words = heard.split(), truth.split()
        return (cls.distance(heard_words, truth_words) / len(truth_words) if truth_words
                else float(bool(heard_words)))


class Candidate(abc.ABC):
    """One engine under test."""

    name: str = ""
    label: str = ""

    def available(self) -> str:
        """"" when it can run here; else why not."""
        return ""

    def load(self) -> None:  # noqa: B027 - most candidates have nothing to load
        """Load its model, once, before the timed reads."""

    @abc.abstractmethod
    def text(self, page: Page) -> str:
        """The page's plain text in reading order."""


class ShippedReader(Candidate):
    """One of the worker's own readers, through the worker's own layout."""

    reader: Any

    def load(self) -> None:
        self.reader.load()

    def text(self, page: Page) -> str:
        from omnia_infer.engines.ocr.worker.layout.page import PageLayout

        return PageLayout.of(self.reader.read(page.image, "en")).text


class AppleVision(ShippedReader):
    name, label = "apple_vision", "Apple Vision (accurate, language correction)"

    def __init__(self) -> None:
        from omnia_infer.engines.ocr.backends.apple_vision.worker.reader import AppleVisionReader

        self.reader = AppleVisionReader("", Path("."))

    def available(self) -> str:
        return "" if importlib.util.find_spec("Vision") else "not on this platform"


class PpOcr(ShippedReader):
    name, label = "rapidocr", "PP-OCRv6 small, ONNX Runtime CPU"

    def __init__(self, model_dir: Path) -> None:
        from omnia_infer.engines.ocr.backends.rapidocr.worker.reader import RapidOcrReader

        self.reader = RapidOcrReader("", model_dir)


class TesseractCli(Candidate):
    """The ``tesseract`` command (LSTM, automatic page segmentation), its own layout."""

    name, label = "tesseract", "Tesseract CLI (LSTM, --psm 3)"

    def available(self) -> str:
        return "" if shutil.which("tesseract") else "no tesseract command"

    def text(self, page: Page) -> str:
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "page.png"
            page.image.save(path)
            return subprocess.run(["tesseract", str(path), "-", "-l", "eng", "--psm", "3"],
                                  capture_output=True, text=True, check=True).stdout


class DoctrOnnx(Candidate):
    """docTR's FAST detector and CRNN recogniser on ONNX Runtime's CPU (OnnxTR), our layout."""

    name, label = "doctr", "docTR fast_base + crnn_vgg16_bn, OnnxTR CPU"

    def available(self) -> str:
        try:
            import onnxtr  # noqa: F401
        except ImportError:
            return "no onnxtr"
        return ""

    def load(self) -> None:
        from onnxtr.models import EngineConfig, ocr_predictor

        cpu = EngineConfig(providers=[("CPUExecutionProvider", {})])
        self.predictor = ocr_predictor(det_arch="fast_base", reco_arch="crnn_vgg16_bn",
                                       det_engine_cfg=cpu, reco_engine_cfg=cpu,
                                       clf_engine_cfg=cpu)

    def text(self, page: Page) -> str:
        import numpy as np

        from omnia_infer.engines.ocr.worker.layout.geometry import Box, TextLine, Word
        from omnia_infer.engines.ocr.worker.layout.page import PageLayout

        width, height = page.image.size
        lines = []
        for block in self.predictor([np.asarray(page.image)]).pages[0].blocks:
            for line in block.lines:
                words = tuple(Word(w.value, Box(w.geometry[0][0] * width, w.geometry[0][1] *
                                                height, w.geometry[1][0] * width,
                                                w.geometry[1][1] * height), w.confidence)
                              for w in line.words)
                lines.append(TextLine(words, Box.union(w.box for w in words), 1.0))
        return PageLayout.of(lines).text


@dataclasses.dataclass(frozen=True)
class Row:
    engine: str
    label: str
    page: str
    cer: float
    wer: float
    seconds: float
    #: Paragraphs found (blank-line separated) and the page's own (heading and folio included).
    paragraphs: int = 0
    expected: int = 0


class Bench:
    """Every candidate over every page: a warm-up read, then ``runs`` timed ones."""

    def __init__(self, candidates: Sequence[Candidate], pages: Sequence[Page],
                 runs: int = 3) -> None:
        self.candidates, self.pages, self.runs = candidates, pages, runs

    def run(self) -> list[Row]:
        rows = []
        for candidate in self.candidates:
            missing = candidate.available()
            if missing:
                print(f"skipped {candidate.name}: {missing}", file=sys.stderr)
                continue
            candidate.load()
            for page in self.pages:
                candidate.text(page)
                times, text = [], ""
                for _ in range(self.runs):
                    start = time.perf_counter()
                    text = candidate.text(page)
                    times.append(time.perf_counter() - start)
                rows.append(Row(candidate.name, candidate.label, page.name,
                                TextScore.cer(text, page.truth), TextScore.wer(text, page.truth),
                                statistics.median(times), TextScore.paragraphs(text),
                                len(page.truth.split("\n"))))
        return rows

    @staticmethod
    def table(rows: Sequence[Row]) -> str:
        """A Markdown table: one row per engine and page, and each engine's mean."""
        out = ["| Engine | Page | CER | WER | Paragraphs | s/page |",
               "|---|---|---:|---:|---:|---:|"]
        for row in rows:
            out.append(f"| {row.label} | {row.page} | {row.cer:.2%} | {row.wer:.2%} | "
                       f"{row.paragraphs}/{row.expected} | {row.seconds:.2f} |")
        for engine in dict.fromkeys(row.engine for row in rows):
            own = [row for row in rows if row.engine == engine]
            out.append(f"| **{own[0].label}** | mean | {statistics.mean(r.cer for r in own):.2%} "
                       f"| {statistics.mean(r.wer for r in own):.2%} | "
                       f"{sum(r.paragraphs for r in own)}/{sum(r.expected for r in own)} | "
                       f"{statistics.mean(r.seconds for r in own):.2f} |")
        return "\n".join(out)


def candidates(names: Sequence[str], model_dir: Path) -> list[Candidate]:
    known = {made.name: made for made in (TesseractCli, DoctrOnnx, AppleVision)}
    return [PpOcr(model_dir) if name == PpOcr.name else known[name]() for name in names]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--engines", default="apple_vision,rapidocr,tesseract,doctr")
    parser.add_argument("--model-dir", type=Path, default=Path("."),
                        help="the PP-OCRv6 files (detector.onnx, recognizer.onnx)")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--font", default="", help="a .ttf to set the pages in")
    parser.add_argument("--pages", type=Path, help="also write the pages and their text here")
    parser.add_argument("--out", type=Path, help="write the rows as JSON")
    parser.add_argument("--json", type=Path, help="render the table of an earlier --out")
    args = parser.parse_args(argv)
    if args.json:
        rows = [Row(**row) for row in json.loads(args.json.read_text(encoding="utf-8"))]
        print(Bench.table(rows))
        return 0
    pages = PageMaker(args.font).pages()
    if args.pages:
        args.pages.mkdir(parents=True, exist_ok=True)
        for page in pages:
            page.image.save(args.pages / f"{page.name}.png")
            (args.pages / f"{page.name}.txt").write_text(page.truth, encoding="utf-8")
    rows = Bench(candidates(args.engines.split(","), args.model_dir), pages, args.runs).run()
    if args.out:
        args.out.write_text(json.dumps([dataclasses.asdict(r) for r in rows], indent=1),
                            encoding="utf-8")
    print(Bench.table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
