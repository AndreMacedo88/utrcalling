"""Every protocol's outputs, compared with those of utrcalling 5.4.0.

For each protocol's test data, `utrcalling run` with its default settings (and
the UMI settings of the 5' bulk protocols) maps the reads, stores the read
mappings and writes the raw sizes, the peaks and the mapping summary. A
snapshot of all of it (the read mappings and their attrs, each matrix's X, obs,
var and uns, the tables) must equal the one that utrcalling 5.4.0 wrote, in
``test_data/outputs_5.4.0.json.gz``. The only difference allowed is the
version in the provenance record.

The snapshot was written by running this file with utrcalling 5.4.0 first on
the path (a checkout of its tag; the editable install comes after PYTHONPATH):

    git worktree add /tmp/utrcalling-5.4.0 v5.4.0
    PYTHONPATH=/tmp/utrcalling-5.4.0 python utrcalling/tests/test_unchanged_outputs.py \\
        utrcalling/tests/test_data/outputs_5.4.0.json.gz

Write it again only for a change that is meant to change outputs, and say so in
the changelog.
"""

from __future__ import annotations

import contextlib
import gzip
import io
import json
import math
import os
import shutil
import sys
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest import mock

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse

TESTS = Path(__file__).resolve().parent
TEST_DATA = TESTS / "test_data"
SNAPSHOT = TEST_DATA / "outputs_5.4.0.json.gz"

# The synthetic BAM files' UTRs (as in test_core/test_pipeline.py), for their GTF files.
REGIONS_3PRIME = [
    ("1", 3102600, 3102750, "+", "UTR1", "Gene1"),
    ("1", 172196728, 172196828, "-", "UTR2", "Gene2"),
    ("16", 91270659, 91271933, "+", "UTR3", "Gene3"),
]
REGIONS_5TENX = [
    ("1", 3102600, 3102750, "-", "UTR1", "Gene1"),
    ("1", 172196719, 172196828, "+", "UTR2", "Gene2"),
    ("16", 91270659, 91271933, "-", "UTR3", "Gene3"),
]
REGIONS_5SMARTSEQ = [
    ("1", 3102600, 3102750, "+", "UTR1", "Gene1"),
    ("1", 3340260, 3340670, "-", "UTR2", "Gene1"),
    ("1", 3154500, 3154600, "+", "UTR2", "Gene1"),
    ("1", 3536770, 3536840, "+", "UTR3", "Gene2"),
    ("1", 4846300, 4846300, "+", "UTR4", "Gene3"),
]
REGIONS_SMARTSEQ3 = [
    ("1", 14190, 14500, "+", "UTR1", "Gene1"),
    ("1", 16400, 16600, "-", "UTR1", "Gene1"),
    ("1", 184700, 184900, "-", "UTR2", "Gene1"),
    ("1", 628000, 630000, "+", "UTR3", "Gene2"),
    ("1", 1200000, 1200500, "-", "UTR4", "Gene3"),
]


def _write_gtf(path: Path, regions: list[tuple], feature: str) -> str:
    with path.open("w") as gtf:
        for chrom, start, end, strand, gene, name in regions:
            attributes = f'gene_id "{gene}"; transcript_id "{gene}_t"; gene_name "{name}";'
            gtf.write(f"{chrom}\ttest\t{feature}\t{start}\t{end}\t.\t{strand}\t.\t{attributes}\n")
    return path.name


def _synthetic_bams(module: str, names: list[str], workdir: Path, cls: str = "Bam") -> list[str]:
    """Write a synthetic BAM file of *module* under each of *names* in *workdir*."""
    from utrcalling.tests import test_data

    __import__(f"{test_data.__name__}.{module}")
    generator = getattr(getattr(test_data, module), cls)
    for name in names:
        data = generator()
        data.enter()
        try:
            shutil.copy(data.alignment, workdir / name)
            pysam_index(workdir / name)
        finally:
            data.__exit__(None, None, None)
    return names


def pysam_index(path: Path) -> None:
    import pysam

    pysam.index(str(path))


def _copy(name: str, workdir: Path, as_name: str | None = None) -> str:
    target = as_name or name
    shutil.copy(TEST_DATA / name, workdir / target)
    if (TEST_DATA / f"{name}.bai").exists():
        shutil.copy(TEST_DATA / f"{name}.bai", workdir / f"{target}.bai")
    return target


def _annotations(workdir: Path, table: pd.DataFrame) -> str:
    table.to_csv(workdir / "annotations.csv", index=False)
    return "annotations.csv"


def _smartseq3_annotations() -> pd.DataFrame:
    table = pd.read_csv(TEST_DATA / "smartseq3_anno.csv")
    return table.drop(columns="Sample_Barcode")


def _synthetic(
    module: str,
    regions: list[tuple],
    feature: str,
    platform: str,
    version: int,
    annotations: Callable[[list[str]], pd.DataFrame],
    samples: int = 1,
) -> Callable[[Path], list[str]]:
    def build(workdir: Path) -> list[str]:
        gtf = _write_gtf(workdir / "utrs.gtf", regions, feature)
        bams = _synthetic_bams(module, [f"S{i + 1}.bam" for i in range(samples)], workdir)
        table = _annotations(workdir, annotations(bams))
        return [gtf, "-a", *bams, "-A", table, "-f", feature, "-p", platform, "-v", str(version)]

    return build


def _no_barcodes(bams: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"sample": ["test"]})


def _sample_ids(bams: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"sample_id": [Path(bam).stem for bam in bams]})


def _smartseq3(workdir: Path) -> list[str]:
    gtf = _write_gtf(workdir / "utrs.gtf", REGIONS_SMARTSEQ3, "three_prime_utr")
    bam = _copy("smartseq3_test_sorted_AS-740066-LR-59119.bam", workdir)
    table = pd.read_csv(TEST_DATA / "smartseq3_anno.csv")
    table = table.query("Sample_ID=='AS-740066-LR-59119'").drop_duplicates("Sample_Barcode")
    return [gtf, "-a", bam, "-A", _annotations(workdir, table), "-p", "smartseq", "-v", "3"]


def _paper_10x(workdir: Path) -> list[str]:
    gtf = _copy("test_mus_musculus_GRCm38_102.gtf.gz", workdir)
    bams = [
        _copy("test_UTRoldNSCgenome_bwt2_102_sort.bam", workdir),
        _copy("test_UTRyoungNSCgenome_bwt2_102_sort.bam", workdir),
    ]
    table = _copy("vivo_anno.csv", workdir)
    return [gtf, "-a", *bams, "-A", table, "-p", "10x", "-v", "3"]


def _capphospho(platform: str, annotations: Callable[[list[str]], pd.DataFrame], *options: str):
    def build(workdir: Path) -> list[str]:
        gtf = _copy("test_mus_musculus_GRCm38_102_5prime.gtf.gz", workdir)
        bam = _copy("test_CapPhospho_genome_102_coordsort.bam", workdir, "S1.bam")
        table = _annotations(workdir, annotations([bam]))
        return [gtf, "-a", bam, "-A", table, "-f", "five_prime_utr", "-p", platform, *options]

    return build


CASES: dict[str, Callable[[Path], list[str]]] = {
    "10x_v3": _synthetic(
        "synthetic_data_3tenx", REGIONS_3PRIME, "three_prime_utr", "10x", 3, _no_barcodes
    ),
    "10x_v2": _synthetic(
        "synthetic_data_3tenx", REGIONS_3PRIME, "three_prime_utr", "10x", 2, _no_barcodes
    ),
    "10x_v3_paper_workflow": _paper_10x,
    "5prime10x": _synthetic(
        "synthetic_data_5tenx", REGIONS_5TENX, "five_prime_utr", "5prime10x", 1, _no_barcodes
    ),
    "smartseq": _smartseq3,
    "smart-seq_cap": _synthetic(
        "synthetic_data_5smartseq",
        REGIONS_5SMARTSEQ,
        "five_prime_utr",
        "smart-seq_cap",
        3,
        lambda bams: _smartseq3_annotations(),
    ),
    "smart-seq_cap-readname": _capphospho(
        "smart-seq_cap-readname", lambda bams: _smartseq3_annotations(), "-v", "3"
    ),
    "smart-seq_cap-readname_position_8nt": _capphospho(
        "smart-seq_cap-readname",
        lambda bams: _smartseq3_annotations(),
        "-v",
        "3",
        "--dedup-strategy",
        "position",
        "--umi-length",
        "8",
    ),
    "bulk_5prime": _capphospho("bulk_5prime", _sample_ids),
    "bulk_5prime_8nt": _capphospho("bulk_5prime", _sample_ids, "--umi-length", "8"),
    "standard_10x_v3": _synthetic(
        "synthetic_data_standard_3tenx",
        REGIONS_3PRIME,
        "three_prime_utr",
        "standard_10x",
        3,
        _no_barcodes,
    ),
    "standard_10x_v2": _synthetic(
        "synthetic_data_standard_3tenx",
        REGIONS_3PRIME,
        "three_prime_utr",
        "standard_10x",
        2,
        _no_barcodes,
    ),
    "standard_smartseq": _synthetic(
        "synthetic_data_standard_3smartseq",
        REGIONS_3PRIME,
        "three_prime_utr",
        "standard_smartseq",
        3,
        _sample_ids,
    ),
    "truseq": _synthetic(
        "synthetic_data_truseq",
        REGIONS_3PRIME,
        "three_prime_utr",
        "truseq",
        1,
        _sample_ids,
        samples=2,
    ),
    "bulk_pe": _synthetic(
        "synthetic_data_bulk_pe", REGIONS_3PRIME, "three_prime_utr", "bulk_pe", 1, _sample_ids
    ),
}


def plain(value: Any) -> Any:
    """*value* as JSON: numbers, text, lists and dicts, NaN and missing values as text."""
    if isinstance(value, pd.DataFrame):
        return {
            "columns": [str(column) for column in value.columns],
            "dtypes": [str(dtype) for dtype in value.dtypes],
            "index": plain(list(value.index)),
            "index_name": value.index.name,
            "index_dtype": str(value.index.dtype),
            "values": [plain(value[column].tolist()) for column in value.columns],
            "categories": {
                str(column): plain(list(value[column].cat.categories))
                for column in value.columns
                if isinstance(value[column].dtype, pd.CategoricalDtype)
            },
        }
    if isinstance(value, ad.AnnData):
        matrix = value.X
        if scipy.sparse.issparse(matrix):
            matrix = scipy.sparse.csr_matrix(matrix)
            x = {
                "kind": type(value.X).__name__,
                "dtype": str(matrix.dtype),
                "shape": list(matrix.shape),
                "data": plain(matrix.data.tolist()),
                "indices": matrix.indices.tolist(),
                "indptr": matrix.indptr.tolist(),
            }
        else:
            x = {"kind": "dense", "dtype": str(matrix.dtype), "values": plain(matrix.tolist())}
        uns = plain(dict(value.uns))
        uns.get("utrcalling", {}).pop("version", None)  # the one thing allowed to change
        return {"X": x, "obs": plain(value.obs), "var": plain(value.var), "uns": uns}
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return {"array": plain(value.tolist()), "dtype": str(value.dtype)}
    if isinstance(value, np.generic):
        return plain(value.item())
    if value is None or value is pd.NA or value is pd.NaT:
        return repr(value)
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    return value


def outputs(name: str) -> dict[str, Any]:
    """Run *name*'s case in a new directory: a snapshot of every file it writes."""
    from utrcalling import runtime

    workdir = Path(tempfile.mkdtemp())
    previous = Path.cwd()
    try:
        os.chdir(TESTS)  # the synthetic BAM generators write to ./test_data
        arguments = CASES[name](workdir)
        os.chdir(workdir)
        argv = ["utrcalling", "run", *arguments, "-o", "sites.h5ad", "--raw-sizes"]
        argv += ["--store-intermediate", "--no-log-file", "-l", "error", "--cores", "1"]
        with (
            mock.patch.object(sys, "argv", argv),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            runtime.main()
        snapshot: dict[str, Any] = {}
        for path in sorted(Path().rglob("*")):
            if path.suffix == ".h5ad":
                snapshot[str(path)] = plain(ad.read_h5ad(path))
            elif path.suffix == ".parquet":
                table = pd.read_parquet(path)
                snapshot[str(path)] = {"table": plain(table), "attrs": plain(table.attrs)}
            elif path.suffix == ".tsv":
                snapshot[str(path)] = path.read_text()
        return snapshot
    finally:
        os.chdir(previous)
        shutil.rmtree(workdir)


def first_difference(actual: Any, expected: Any, path: str = "") -> str | None:
    """Where two snapshots first differ, as a path into them, or None."""
    if isinstance(actual, dict) and isinstance(expected, dict):
        if list(actual) != list(expected):
            return f"{path}: keys {list(actual)} != {list(expected)}"
        for key in actual:
            found = first_difference(actual[key], expected[key], f"{path}/{key}")
            if found:
                return found
        return None
    if isinstance(actual, list) and isinstance(expected, list):
        if len(actual) != len(expected):
            return f"{path}: {len(actual)} items != {len(expected)}"
        for index, (a, e) in enumerate(zip(actual, expected, strict=True)):
            found = first_difference(a, e, f"{path}[{index}]")
            if found:
                return found
        return None
    if type(actual) is not type(expected) or actual != expected:
        return f"{path}: {actual!r} != {expected!r}"
    return None


class TestOutputsAsIn540(unittest.TestCase):
    """With its default settings, each protocol gives the outputs of utrcalling 5.4.0."""

    @classmethod
    def setUpClass(cls):
        with gzip.open(SNAPSHOT, "rt") as snapshot:
            cls.expected = json.load(snapshot)

    def test_every_case_has_a_snapshot(self):
        self.assertListEqual(sorted(self.expected), sorted(CASES))

    def test_outputs(self):
        for name in CASES:
            with self.subTest(case=name):
                actual = json.loads(json.dumps(outputs(name)))
                self.assertGreater(len(actual), 3)  # matrices, tables and read mappings
                self.assertIsNone(first_difference(actual, self.expected[name]))

    def test_the_comparison_sees_differences(self):
        snapshot = {"sites.h5ad": {"X": {"data": [1, 2]}, "uns": {"commands": ["a"]}}}
        changed = json.loads(json.dumps(snapshot))
        changed["sites.h5ad"]["X"]["data"][1] = 3
        self.assertEqual(first_difference(changed, snapshot), "/sites.h5ad/X/data[1]: 3 != 2")
        self.assertIsNone(first_difference(snapshot, json.loads(json.dumps(snapshot))))
        self.assertIn("keys", first_difference({"a": 1}, {"b": 1}))
        self.assertIn("1 items != 2", first_difference([1], [1, 2]))
        self.assertIn("1 != 1.0", first_difference(1, 1.0))
        self.assertEqual(plain(float("nan")), "nan")
        self.assertEqual(plain(None), "None")


if __name__ == "__main__":
    snapshots = {name: outputs(name) for name in CASES}
    with gzip.open(sys.argv[1], "wt") as out:
        json.dump(snapshots, out, sort_keys=False)
    print(f"Wrote {len(snapshots)} snapshots to {sys.argv[1]}")
