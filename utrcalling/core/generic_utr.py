"""Classify generic GTF UTR features using the coding boundary of each transcript."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from utrcalling.core import inputs
from utrcalling.core.errors import InputError
from utrcalling.core.module_log import module_logger
from utrcalling.core.utr_reference import _GENE_ID, _GENE_NAME, _TRANSCRIPT_ID

_SPAN = tuple[int, int]
_TAG = re.compile(r'(?:^|;)\s*tag\s+"?(cds_start_NF|cds_end_NF|bicistronic)"?(?=;|\s|$)')


@dataclass(slots=True)
class _Transcript:
    """Coordinates increase towards the requested end, including on the minus strand."""

    coding: list[_SPAN] = field(default_factory=list)
    codon: set[_SPAN] = field(default_factory=set)
    incomplete: bool = False
    utrs: list[tuple[int, int, str, str]] = field(default_factory=list)

    def boundary(self, five_prime: bool) -> tuple[int, set[int]] | None:
        """Find the outer coding base, allowing codons split across exons.

        A start codon must be the first three coding bases. A stop codon
        can be inside the CDS or annotated separately as in GENCODE.
        """
        if self.incomplete or not self.coding or sum(b - a + 1 for a, b in self.codon) != 3:
            return None
        bases = {pos for a, b in self.codon for pos in range(a, b + 1)}
        if len(bases) != 3:
            return None
        end = max(b for _, b in self.coding)
        if not five_prime and min(bases) > end:
            return max(bases), bases
        # Compare actual terminal CDS bases, since the codon can span an intron.
        terminal = sorted({pos for a, b in self.coding for pos in range(max(a, b - 2), b + 1)})[-3:]
        if set(terminal) != bases:
            return None
        return end, bases


def _oriented(start: int, end: int, left: bool) -> _SPAN:
    return (-end, -start) if left else (start, end)


def classify(gtf: str, utr_end: str) -> tuple[pd.DataFrame, dict[str, int | str]]:
    """Return one end's UTR rows and import counts for the saved reference.

    Scan a plain or compressed GTF once. Keep only the necessary fields,
    regardless of feature order. Never infer a boundary from a different
    transcript, including another isoform of the same gene. A GTF without
    any UTR rows gives an empty table, which the caller explains.
    """
    if utr_end not in ("five_prime", "three_prime"):
        raise ValueError("Generic UTR rows require a five_prime or three_prime end.")
    five_prime = utr_end == "five_prime"
    codon = "start_codon" if five_prime else "stop_codon"
    partial = "cds_start_NF" if five_prime else "cds_end_NF"
    transcripts: defaultdict[tuple[str, str, str, str], _Transcript] = defaultdict(_Transcript)
    rejected: Counter[str] = Counter()
    utr_rows = 0
    with inputs.open_text(gtf, "GTF file") as source:
        for line in source:
            if line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t", 8)
            if len(cols) != 9 or cols[2].lower() not in ("utr", "cds", codon, "transcript"):
                continue
            chrom, _, kind, lo, hi, score, strand, _, attrs = cols
            kind = kind.lower()
            if kind == "utr":
                utr_rows += 1
            invalid = partial in attrs or "bicistronic" in attrs
            if kind == "transcript" and not invalid:
                continue
            gene, tx = _GENE_ID.search(attrs), _TRANSCRIPT_ID.search(attrs)
            if (
                strand not in ("+", "-")
                or not gene
                or not tx
                or gene[1] in ("", ".")
                or tx[1] in ("", ".")
            ):
                rejected["no strand, gene_id or transcript_id"] += 1
                continue
            model = transcripts[chrom, strand, gene[1], tx[1]]
            if invalid and any(tag in (partial, "bicistronic") for tag in _TAG.findall(attrs)):
                model.incomplete = True
            if not (lo.isdigit() and hi.isdigit()) or not 1 <= int(lo) <= int(hi):
                raise InputError(
                    f"{gtf} has a {cols[2]} row of transcript {tx[1]} at {chrom}:{lo}-{hi}: "
                    "GTF rows need whole-number start and end, with 1 <= start <= end."
                )
            start, end = int(lo), int(hi)
            coords = _oriented(start, end, (strand == "+") == five_prime)
            if kind == "cds":
                model.coding.append(coords)
            elif kind == codon:
                model.codon.add(coords)
            elif kind == "utr":
                name = _GENE_NAME.search(attrs)
                model.utrs.append((*coords, score, name[1] if name else gene[1]))
    if utr_rows == 0:
        return pd.DataFrame(), {}
    rows = []
    for (chrom, strand, gene_id, transcript_id), model in transcripts.items():
        if not model.utrs:
            continue
        boundary = model.boundary(five_prime)
        if boundary is None:
            # Do not report a 5' UTR as a lost 3' UTR (or conversely)
            # merely because an incomplete transcript lacks the other codon.
            outside = max((b for _, b in model.coding), default=None)
            uncertain = sum(outside is None or end > outside for _, end, _, _ in model.utrs)
            if uncertain:
                rejected["no clear end of the coding sequence"] += uncertain
            continue
        edge, bases = boundary
        for left, right, score, gene_name in model.utrs:
            if right <= edge:
                continue  # other end or a codon-only piece
            # A GENCODE UTR can include the stop codon. Never bridge a
            # coding interval or invent bases between two exons.
            if left <= edge and sum(left <= base for base in bases) != edge - left + 1:
                rejected["coding bases"] += 1
                continue
            start, end = _oriented(max(left, edge + 1), right, (strand == "+") == five_prime)
            rows.append((chrom, start, end, gene_id, score, strand, transcript_id, gene_name))
    if not rows:
        side, other_side = ("5'", "3'") if five_prime else ("3'", "5'")
        if rejected:
            why = "rows left out: " + "; ".join(
                f"{count} with {reason}" for reason, count in rejected.most_common()
            )
        else:
            why = f"all are on the {other_side} side of their coding sequences"
        raise InputError(
            f"No generic UTR row of {gtf} ({utr_rows} in all) could be told to be a {side} "
            f"UTR ({why}). That needs each transcript's CDS rows and complete "
            f"{codon.replace('_', ' ')}, with gene_id, transcript_id and a strand: give a "
            f"GTF that has them, as GENCODE's do, or {utr_end}_utr rows."
        )
    if rejected:
        module_logger().warning(
            "Left out %d rows of %s while telling the %s UTRs among its generic UTR rows: %s",
            sum(rejected.values()),
            gtf,
            "5'" if five_prime else "3'",
            "; ".join(f"{count} with {reason}" for reason, count in rejected.most_common()),
        )
    table = pd.DataFrame.from_records(
        rows,
        columns=[
            "seqname",
            "start",
            "end",
            "gene_id",
            "score",
            "strand",
            "transcript_id",
            "gene_name",
        ],
    )
    table["score"] = table["score"].mask(table["score"] == ".").astype(np.float32)
    return table, {
        "utr_end": utr_end,
        "utr_feature": "UTR",
        "classified_utr_rows": len(rows),
        "skipped_gtf_records": sum(rejected.values()),
    }
