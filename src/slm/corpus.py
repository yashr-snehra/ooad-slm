"""Step 1-2: data collection and cleaning.

Turns the textbook PDF into one clean plain-text corpus.

Cleaning rules (decided by inspecting the PDF's fonts and layout):
- Body text is set in Times; running headers, page numbers and the labels
  inside UML figures are set in Helvetica. Helvetica-dominated blocks are dropped.
- Front matter (cover, contents, preface pages before Chapter 1), the Index
  and the inside-cover diagram pages are dropped.
- Per-chapter "Bibliographic Notes" and "References" sections are dropped
  (they are citation lists, not prose). Exercises and Selected Answers are kept.
- Unicode is normalised (ligatures such as "ﬁ" -> "fi"), line-end hyphenation
  is joined, and whitespace is collapsed.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf


@dataclass
class CorpusConfig:
    first_page: int = 19          # PDF page index of Chapter 1 (book page 1)
    last_page: int = 486          # last page before the Index (inclusive)
    drop_sections: tuple = ("Bibliographic Notes", "References")
    keep_after_drop: tuple = ("Exercises",)   # a heading that ends a dropped section
    min_words_short_block: int = 4            # tiny non-sentence blocks are figure labels


@dataclass
class PdfExtractor:
    """Reads text blocks from the PDF and keeps only body-text blocks."""
    pdf_path: str | Path
    config: CorpusConfig = field(default_factory=CorpusConfig)

    @staticmethod
    def _font_family(span: dict) -> str:
        return re.sub(r"-OV-\w+$", "", span["font"])

    def _keep_block(self, block: dict) -> str | None:
        spans = [s for line in block.get("lines", []) for s in line["spans"]]
        if not spans:
            return None
        total = sum(len(s["text"]) for s in spans) or 1
        helv = sum(len(s["text"]) for s in spans
                   if self._font_family(s).startswith(("Helvetica", "ZapfDingbats")))
        if helv / total > 0.5:                      # headers, page numbers, figure labels
            return None
        # Headings are set in Bookman; a heading block can also carry its first paragraph.
        heading = " ".join(s["text"] for s in spans if self._font_family(s).startswith("Bookman")).strip()
        body = " ".join("".join(s["text"] for s in line["spans"]
                                if not self._font_family(s).startswith("Bookman"))
                        for line in block["lines"]).strip()
        if not heading and len(body.split()) < self.config.min_words_short_block \
                and not re.search(r"[.:;?!]$", body):
            return None                              # stray label inside a figure
        return (f"\n## {heading}\n\n" if heading else "") + body

    def blocks(self) -> list[str]:
        doc = pymupdf.open(str(self.pdf_path))
        out = []
        for i in range(self.config.first_page, self.config.last_page + 1):
            for block in doc[i].get_text("dict")["blocks"]:
                kept = self._keep_block(block)
                if kept:
                    out.append(kept)
        return out


class TextCleaner:
    """Normalises the extracted blocks into training text."""

    def __init__(self, config: CorpusConfig | None = None):
        self.config = config or CorpusConfig()

    def drop_citation_sections(self, blocks: list[str]) -> list[str]:
        kept, dropping = [], False
        for b in blocks:
            head = b.strip().lstrip("#").strip()
            title = re.sub(r"^[\d.]+\s*", "", head)
            if b.startswith("\n## "):
                if any(title.startswith(s) for s in self.config.drop_sections):
                    dropping = True
                    continue
                if dropping:
                    dropping = False                 # any next heading ends the section
            elif dropping and any(head.startswith(k) for k in self.config.keep_after_drop):
                dropping = False
            if not dropping:
                kept.append(b)
        return kept

    @staticmethod
    def normalise(text: str) -> str:
        text = unicodedata.normalize("NFKC", text)            # ﬁ -> fi, full-width -> ascii
        text = (text.replace("’", "'").replace("‘", "'")
                    .replace("“", '"').replace("”", '"')
                    .replace("–", "-").replace("—", " - ")
                    .replace("■", "-").replace("•", "-"))
        text = re.sub(r"(\w)-\s+([a-z])", r"\1\2", text)      # join "Addi- son" -> "Addison"
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r" ([.,;:?!)])", r"\1", text)            # "objects ." -> "objects."
        text = re.sub(r"\( ", "(", text)
        text = re.sub(r" *\n *", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip() + "\n"

    def clean(self, blocks: list[str]) -> str:
        blocks = self.drop_citation_sections(blocks)
        return self.normalise("\n\n".join(blocks))


def build_corpus(pdf_path: str | Path, out_path: str | Path) -> dict:
    """Run extraction + cleaning, write the corpus, return simple statistics."""
    extractor = PdfExtractor(pdf_path)
    text = TextCleaner(extractor.config).clean(extractor.blocks())
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(text, encoding="utf-8")
    return {"characters": len(text), "words": len(text.split()), "lines": text.count("\n")}
