"""Opening the user's input files, with errors that name the file and what it should be.

Readers call these instead of opening files themselves, so that a missing file, a
directory, or a file of another format (a BAM given as the GTF, a gzipped
genome) gives an InputError that says so, rather than the traceback of whichever
library failed on it.
"""

from __future__ import annotations

import gzip
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

from utrcalling.core.errors import InputError, MissingFileError

if TYPE_CHECKING:
    import pysam

# The first bytes of binary files that users may give in place of another
# kind, after gzip or BGZF decompression.
_SIGNATURES = {
    b"BAM\x01": "a BAM file",
    b"CRAM": "a CRAM file",
    b"BCF\x02": "a BCF file",
    b"\x89HDF": "an HDF5 file, such as an .h5ad count matrix",
    b"PAR1": "a parquet file, such as stored read mappings",
}
_GZIP = b"\x1f\x8b"


def require_file(path: str | Path, what: str) -> Path:
    """*path* as a Path, if it is an existing file.

    Args:
        path: The path as the user gave it.
        what: What it should be, for the messages, as in "GTF file".

    Raises:
        MissingFileError: If nothing exists at *path*.
        InputError: If *path* is a directory.
    """
    file = Path(path)
    if file.is_dir():
        raise InputError(f"There is no {what} at {path}: it is a directory.")
    if not file.is_file():
        raise MissingFileError(f"There is no {what} at {path}.")
    return file


def file_kind(path: str | Path) -> str | None:
    """The kind of binary file at *path*, as in "a BAM file", if it is a known one."""
    with Path(path).open("rb") as raw:
        head = raw.read(4)
    if head[:2] == _GZIP:
        try:
            with gzip.open(path, "rb") as decompressed:
                head = decompressed.read(4)
        except (OSError, EOFError, zlib.error):
            return None
    return next((kind for start, kind in _SIGNATURES.items() if head.startswith(start)), None)


@contextmanager
def open_text(path: str | Path, what: str) -> Iterator[TextIO]:
    """Open a plain or gzipped text file, such as a GTF or BED file, to read its lines.

    Whether it is gzipped is read from its first bytes, not its name.

    Args:
        path: The path as the user gave it.
        what: What it should be, for the messages, as in "GTF file".

    Raises:
        MissingFileError: If nothing exists at *path*.
        InputError: If *path* is a directory, a binary file (such as a BAM
            file), or not text; also if reading it fails for those reasons.
    """
    file = require_file(path, what)
    kind = file_kind(file)
    if kind is not None:
        raise InputError(f"{path} is {kind}, not a {what}.")
    with file.open("rb") as raw:
        compressed = raw.read(2) == _GZIP
    try:
        with gzip.open(file, "rt") if compressed else file.open() as text:
            yield text
    except (UnicodeDecodeError, EOFError, zlib.error, gzip.BadGzipFile) as error:
        raise InputError(
            f"{path} is not a {what}: it is not plain or gzipped text ({error})."
        ) from error


@contextmanager
def open_fasta(path: str | Path) -> Iterator[pysam.FastaFile]:
    """Open a genome FASTA file with pysam, which indexes it (.fai) if needed.

    Raises:
        MissingFileError: If nothing exists at *path*.
        InputError: If pysam cannot read or index it: not FASTA, gzipped
            rather than bgzipped, or without an index in a directory that
            utrcalling cannot write to.
    """
    import pysam

    file = require_file(path, "genome FASTA file")
    verbosity = pysam.set_verbosity(0)  # htslib's own messages would repeat ours
    try:
        fasta = pysam.FastaFile(str(file))
    except (OSError, ValueError) as error:
        kind = file_kind(file)
        reason = f"it is {kind}" if kind else _fasta_problem(file)
        raise InputError(f"{path} could not be read as a genome FASTA file: {reason}.") from error
    finally:
        pysam.set_verbosity(verbosity)
    with fasta:
        yield fasta


def _fasta_problem(file: Path) -> str:
    """Why pysam could not open a FASTA file that is not of another known kind."""
    with file.open("rb") as raw:
        compressed = raw.read(2) == _GZIP
    if compressed and not Path(f"{file}.fai").exists():
        return (
            "pysam reads compressed genomes only if bgzip compressed them, and indexes "
            f"them itself: decompress it, or compress it with bgzip (gunzip -c {file.name} "
            "| bgzip > genome.fa.gz)"
        )
    if not Path(f"{file}.fai").exists():
        return (
            "it is not FASTA, or pysam could not write its index next to it; "
            f"check the file, or index it where it is with samtools faidx {file.name}"
        )
    return "it is not FASTA, or its index (.fai) does not fit it"
