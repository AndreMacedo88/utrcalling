"""
File containing protocols: objects and functions specific for each supported
sequencing platform, version, strategy, etc.

Each protocol should define functions and variables that are expected to be called during
the run.

Note:
1- These functions are defined as class extensions at the end of this file.
2- New protocols should, then, extend the necessary class in this file.

"""

from __future__ import annotations

import re

# built-in packages
from abc import ABC, ABCMeta, abstractmethod
from collections.abc import Mapping
from enum import Enum
from typing import TYPE_CHECKING, Any, ClassVar, cast

# data wrangling packages
import numpy as np
import pandas as pd
from bidict import bidict

# internal packages
from utrcalling.core import helpers, module_log, umi_correction
from utrcalling.core.errors import InputError, SettingsError, listed
from utrcalling.core.peak_calling import callers, settings
from utrcalling.core.registry import Registry

if TYPE_CHECKING:
    import numpy.typing as npt

    from utrcalling.core.utr_mapping import _IntervalData, _PySamAdapter


class MergeMethod(Enum):
    """Method for merging UTRs across samples."""

    UNION = "union"
    INTERSECTION = "intersection"

    @classmethod
    def from_str(cls, value: str | None) -> MergeMethod:
        """Create from string, defaulting to UNION if None."""
        if value is None:
            return cls.UNION
        try:
            return cls(value.lower())
        except ValueError:
            raise SettingsError(
                f"Unknown batch merge method {value!r}: expected one of "
                f"{', '.join(m.value for m in cls)}."
            ) from None


class PeakCallingMethod(Enum):
    """Algorithm for calling consensus peaks."""

    KDE = "kde"
    BYPASS = "bypass"

    @classmethod
    def from_str(cls, value: str) -> PeakCallingMethod:
        """Create from string."""
        try:
            return cls(value.lower())
        except ValueError:
            raise SettingsError(
                f"Unknown peak calling method {value!r}: expected one of "
                f"{', '.join(m.value for m in cls)}."
            ) from None


_VALID_STRANDEDNESS = ("reverse", "forward", "unstranded")
# The ways to remove duplicates of a molecule by its UMI (see Protocol.dedup_strategy).
UMI_DEDUP_STRATEGIES = ("keep_first", "keep_max", "position")
# A UMI: bases, with N for those the sequencer could not read.
_UMI = re.compile("[ACGTN]+")


def is_umi(umi: str, length: int | None = None) -> bool:
    """Whether *umi* is a UMI: A, C, G, T and N only, and *length* nt long if given."""
    return _UMI.fullmatch(umi) is not None and (length is None or len(umi) == length)


def umi_from_read_name(name: str, length: int | None = None) -> str | None:
    """The UMI at the end of a read name, ``<read id>_<UMI>``, as UMI-tools writes it.

    The UMI is the name's last field, so read IDs may hold ``_`` too. None when
    the name has no ``_``, or its last field is not a UMI of *length* nt (any
    length if None; see :func:`is_umi`).
    """
    _, separator, umi = name.rpartition("_")
    return umi if separator and is_umi(umi, length) else None


def _check_umi_length(value: int | None) -> int | None:
    """*value* if it is a UMI length: a whole number of nt, 1 or more, or None for any.

    Raises:
        ValueError: For other values.
    """
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
        raise SettingsError(
            f"UMI length {value!r}: give a whole number of nt, 1 or more (or None for any length)."
        )
    return value


def _validate_strandedness(value: str | None) -> str | None:
    """Normalize and validate a strandedness value.

    Returns the lowercased value, or None if not provided. Raises ValueError
    for any value outside ``reverse``/``forward``/``unstranded``.
    """
    if value is None:
        return None
    normalized = str(value).lower()
    if normalized not in _VALID_STRANDEDNESS:
        raise SettingsError(
            f"Unknown strandedness {value!r}: expected one of {', '.join(_VALID_STRANDEDNESS)}."
        )
    return normalized


def _strtobool(val: str | bool) -> bool:
    """Convert a string representation of truth to a bool.

    Replacement for the deprecated distutils.util.strtobool (removed in Python 3.12).
    """
    val = str(val).lower()
    if val in ("y", "yes", "t", "true", "on", "1"):
        return True
    elif val in ("n", "no", "f", "false", "off", "0"):
        return False
    else:
        raise SettingsError(f"-L/--label-batches {val!r}: expected true or false.")


class Meta(type):
    """
    Allows logging at the end of the protocol initialization.
    """

    def __call__(cls, *args: Any, **kwargs: Any) -> Protocol:
        instance = super().__call__(*args, **kwargs)
        instance.protocol_log()
        return instance


class CombinedMeta(Meta, ABCMeta):
    """
    Metaclass that inherits from the abstract class module metaclass and the user-defined
    Meta metaclass, that allows logging at the end of protocol initialization.

    This is necessary for use in abstract protocols that want to inherit behaviour from
    both those metaclasses.
    """


class Protocol(ABC, metaclass=CombinedMeta):
    """
    Sequencing protocol interface.

    Provides methods for peak calling and fetching read information and sample names.
    """

    # Default label_batches value — subclasses override this class attribute
    _default_label_batches: bool | None = None
    # Which end of the UTR the sizes count from: the start for 3' protocols,
    # whose sites are 3' ends; the end for 5' protocols (ProtocolFivePrime).
    utr_end: ClassVar[str] = "three_prime"
    # The template-switching oligo (TSO) of 5' protocols, or its 3' end: random
    # bases (a UMI) as N, riboguanosines as G. qc.priming_artefacts uses it.
    template_switching_oligo: str | None = None
    # Whether the protocol takes a UMI length (umi_length): those that read the
    # UMI from the read name or find it after a tag. The others read UMIs whose
    # length their read layout fixes, or that a BAM tag holds.
    takes_umi_length: ClassVar[bool] = False
    # How the protocol removes duplicates unless told otherwise (see dedup_strategy).
    default_dedup_strategy: ClassVar[str] = "keep_first"

    def __init__(
        self,
        annotations: str | pd.DataFrame | None = None,
        merge_method: str = "union",
        call_peaks: bool = True,
        call_peaks_method: str = "kde",
        label_batches: bool | str | None = None,
        alignments: str | list[str] | None = None,
        strandedness: str | None = None,
        kde_bandwidth: settings.Bandwidth = 12,
        kde_kernel: str = "gaussian",
        umi_length: int | None = None,
        dedup_strategy: str | None = None,
        umi_error_correction: bool = False,
    ) -> None:
        """Initialize the protocol with pipeline configuration.

        Args:
            annotations: Path to a CSV annotations file, or a pre-loaded DataFrame.
                Required; ``None`` raises a TypeError.
            merge_method: How to merge UTRs across samples ('union' or 'intersection').
            call_peaks: Whether to call consensus peaks on UTR size distributions.
            call_peaks_method: Peak calling algorithm ('kde' for kernel density estimator).
            label_batches: Whether to append batch indices to observation IDs.
                Accepts bool or string representations of bool.
            alignments: BAM file path(s) for sample name resolution.
            strandedness: Library strandedness ('reverse', 'forward', or
                'unstranded'). Only used by stranded bulk protocols (e.g. TruSeq);
                ignored by protocols that fix their own strand convention.
            kde_bandwidth: Bandwidth of the KDE used to collapse UTR sizes into
                consensus peaks: a number of nt, or a rule that sets one per UTR
                (see peak_calling.bandwidth_rules). The default of 12 is tuned for
                3'-end-enriched
                assays, where reads pile within a few bp of a true
                polyadenylation site. Random-fragmentation libraries have a far
                broader per-site spread and need a wider kernel, otherwise the
                smear is carved into many closely-spaced pseudo-peaks.
            kde_kernel: The KDE's kernel, one of peak_calling.settings.KERNELS.
            umi_length: The length of the UMIs, in nt, for the protocols that
                take one (takes_umi_length); reads with UMIs of other lengths
                are skipped. None: any length.
            dedup_strategy: How to remove duplicates by UMI, one of
                UMI_DEDUP_STRATEGIES (see dedup_strategy). None: the
                protocol's own.
            umi_error_correction: Whether to remove UMI errors, the UMIs that
                PCR or sequencing errors make one base away from real ones (see
                core.umi_correction). Off by default; only with UMIs of a fixed
                length and duplicates removed per position.

        Raises:
            ValueError: If *umi_length* is not a length, or is given to a protocol
                that takes none; if *dedup_strategy* is unknown, or is given to a
                protocol without UMIs; or if *umi_error_correction* is not a
                bool, or is on without what it needs (see
                :meth:`_check_umi_error_correction`).
        """
        self.logger = module_log.module_logger()

        self.strandedness = _validate_strandedness(strandedness)
        self.umi_length = _check_umi_length(umi_length)
        if self.umi_length is not None and not self.takes_umi_length:
            raise SettingsError(
                f"{type(self).__name__} reads UMIs of a fixed length, so it takes no "
                "--umi-length: only protocols that read the UMI from the read name or after "
                "a tag do."
            )
        if dedup_strategy is not None:
            if dedup_strategy not in UMI_DEDUP_STRATEGIES:
                raise SettingsError(
                    f"Unknown duplicate removal {dedup_strategy!r}: expected one of "
                    f"{', '.join(UMI_DEDUP_STRATEGIES)}."
                )
            if not self.has_umi:
                raise SettingsError(
                    f"{type(self).__name__} reads no UMIs, so it cannot remove duplicates "
                    f"by them ({dedup_strategy})."
                )
        self._dedup_strategy = dedup_strategy
        self.umi_error_correction = self._check_umi_error_correction(umi_error_correction)

        # set variables from the arguments
        if annotations is None:
            raise TypeError(
                "Protocol requires annotations: the path to a CSV annotation file "
                "or a pandas DataFrame."
            )
        self.annotations = helpers.check_if_path_and_open(
            annotations, "csv", "annotations file (.csv)"
        )
        self.annotations = self.annotations.dropna(axis=0, how="all")

        # Validate and store merge method
        self._merge_method_enum = MergeMethod.from_str(merge_method)
        self.merge_method = self._merge_method_enum.value

        if isinstance(label_batches, bool) or label_batches is None:
            self.label_batches = label_batches
        else:
            self.label_batches = _strtobool(label_batches)

        self.call_peaks = call_peaks

        self.kde_bandwidth = kde_bandwidth
        self.kde_kernel = settings.check_kernel(kde_kernel)
        self.peak_calling: callers.SizeTransform | None
        if self.call_peaks:
            self.peak_calling = callers.get_caller(
                call_peaks_method, bandwidth=kde_bandwidth, kernel=kde_kernel
            )
        else:
            self.peak_calling = None

        # set variables to be modified by the different protocols
        self.umis = False
        self.barcode_whitelist = None
        self.sample_names: bidict[str, str] | None = None
        self.sample_idx: dict[str, str | None] | None = None

        # set variables that are calculated from the inputs
        self.barcode_column_name = self._get_barcode_column()
        self.batch_column_name = self._get_batch_column()

        self.batches_list, self.batches_range = self._get_batch_information()

        # Apply subclass default if label_batches was not explicitly set.
        # Only apply when batch information is actually available, to avoid
        # raising errors when creating protocols without batch annotations.
        if self.label_batches is None:
            if self.batch_column_name is not None:
                self.label_batches = self._default_label_batches
            else:
                self.label_batches = False

        if self.barcode_column_name is not None:
            self.annotations = self._resolve_barcode_reuse_by_batch()
            self.barcode_whitelist = self._get_barcode_list()

    # log the protocol:

    def protocol_log(self) -> None:
        self.logger.info(
            "Protocol:\n"
            + f"║ Position counts merging method: {self.merge_method}\n"
            + f"║ Call peaks? {self.call_peaks}\n"
            + f"║ Peak calling method: {self.peak_calling}\n"
            + f"║ Add a number to batch names while merging batches? {self.label_batches}\n"
            + f"║ Duplicate removal: {self.deduplication}\n"
            + (f"║ UMI length: {self.umi_length or 'any'}\n" if self.takes_umi_length else "")
            + ("║ UMI error correction: on\n" if self.umi_error_correction else "")
        )

    def _check_umi_error_correction(self, value: bool) -> bool:
        """*value*, if the protocol's UMIs and duplicate removal let it remove UMI errors.

        The correction needs UMIs, duplicates removed per position (a UMI's
        neighbours are those of its 5' end) and UMIs of one fixed length, of at
        most umi_correction.MAX_UMI_LENGTH nt (UMIs are 2-bit integers, and the
        UMI model enumerates them all).

        Raises:
            ValueError: If *value* is not a bool, or is True without all of these:
                the message names each one missing.
        """
        if not isinstance(value, bool):
            raise SettingsError(f"UMI error correction {value!r}: give True or False.")
        if not value:
            return False
        name = type(self).__name__
        if not self.has_umi:
            raise SettingsError(f"UMI error correction needs UMIs, and {name} reads none.")
        missing = []
        if self.dedup_strategy != "position":
            missing.append(
                "duplicates removed per position (--dedup-strategy position; "
                f"{name} removes them by {self.dedup_strategy})"
            )
        if self.umi_length is None:
            missing.append(
                "a fixed UMI length (--umi-length N; "
                + (
                    f"{name} reads UMIs of any length)"
                    if self.takes_umi_length
                    else "only the protocols that read the UMI from the read name or after "
                    "a tag take one)"
                )
            )
        elif self.umi_length > umi_correction.MAX_UMI_LENGTH:
            missing.append(
                f"UMIs of at most {umi_correction.MAX_UMI_LENGTH} nt (they have {self.umi_length})"
            )
        if missing:
            raise SettingsError(f"UMI error correction needs {' and '.join(missing)}.")
        return True

    # set-up methods
    def get_sample_names(
        self, alignments: str | list[str]
    ) -> tuple[bidict[str, str], dict[str, str | None]]:
        sample_names_dict: bidict[str, str] = bidict()
        sample_idx_dict: dict[str, str | None] = {}
        if not isinstance(alignments, list):
            alignments = [alignments]

        sample_column_name = self._get_sample_column()
        sample_names = self.annotations.loc[:, sample_column_name]

        not_found_trigger = True
        for idx, sample in enumerate(sample_names):
            # Search the full path (filename *and* all parent directories) so
            # the sample ID is found whether it is embedded in the filename or
            # is the parent directory name (e.g. STAR output).  Token-boundary
            # delimiters (/, _, .) prevent prefix-collision false matches.
            sample_bam = [bam for bam in alignments if helpers.sample_in_path(sample, bam)]
            sample_bam_len = len(sample_bam)
            if sample_bam_len > 1:
                raise InputError(
                    f"The sample_id {sample} of the annotations file is in the paths of "
                    f"several BAM files ({listed(sample_bam)}): give each sample an ID that "
                    "only its own BAM file's name or folder holds."
                )
            elif sample_bam_len == 0:
                if not_found_trigger:
                    self.logger.warning(
                        "The path of no BAM file holds the sample_id %s (nor some others) of "
                        "the annotations file: these samples are left out. A sample's BAM "
                        "file needs its sample_id in its name or folder.",
                        sample,
                    )
                    not_found_trigger = False
            else:
                # str(): annotation files with bare-integer sample IDs come back
                # from pandas as int64, and observation IDs must be strings.
                if sample_bam[0] in sample_names_dict:
                    first = sample_names_dict[sample_bam[0]]
                    if first == str(sample):
                        raise InputError(
                            f"The annotations file lists the sample_id {sample} more than "
                            "once: list each sample once."
                        )
                    raise InputError(
                        f"{sample_bam[0]} holds several sample_ids of the annotations file "
                        f"({first} and {sample}): give each sample an ID that only its own "
                        "BAM file's name or folder holds."
                    )
                sample_names_dict[sample_bam[0]] = str(sample)
                # No batch column -> no batch index for this sample.
                sample_idx_dict[sample_bam[0]] = (
                    self.batches_range[idx] if self.batches_range is not None else None
                )

        return sample_names_dict, sample_idx_dict

    def _get_sample_column(self) -> str:
        """Return the annotation column whose name contains 'sample_id' (any case)."""
        columns = self.annotations.columns
        matches = columns[columns.str.contains("sample_id", case=False, regex=False)]
        if len(matches) == 0:
            raise InputError(
                f"The annotations file has no sample_id column, which {type(self).__name__} "
                "needs: add one, with each sample's ID as its BAM file's name or folder "
                f"holds it. Its columns are {listed(columns, shown=20)}."
            )
        if len(matches) > 1:
            raise InputError(
                f"The annotations file has several sample_id columns ({listed(matches)}): "
                "keep one, or rename the others."
            )
        return str(matches[0])

    def _get_batch_column(self) -> str | None:
        batch_column_name = (
            self.annotations.columns.str.extract(r"(.*batch.*)", flags=re.IGNORECASE)
            .dropna()
            .values
        )
        if len(batch_column_name) == 0:
            self.logger.warning(
                "The annotations file has no batch column, so cells and samples are not "
                "labelled with their batch: a barcode or sample ID in two libraries counts "
                "as one. Add a batch column if libraries share barcodes or sample IDs."
            )
            return None

        if len(batch_column_name) > 1:
            raise InputError(
                "The annotations file has several batch columns "
                f"({listed(name for (name,) in batch_column_name)}): keep one, or rename the others."
            )
        else:
            batch_column_name = batch_column_name[0][0]
        return batch_column_name

    def _get_barcode_column(self) -> str | None:
        barcode_column_name = (
            self.annotations.reset_index()
            .columns.str.extract(r"(.*barcode.*)", flags=re.IGNORECASE)
            .dropna()
            .values
        )
        if len(barcode_column_name) == 0:
            self.logger.warning(
                "The annotations file has no barcode column: if the reads carry cell "
                "barcodes, every barcode is counted, not only your cells'. Add a barcode "
                "column with your cells' barcodes; bulk protocols need none."
            )
            return None

        if len(barcode_column_name) > 1:
            raise InputError(
                "The annotations file has several barcode columns "
                f"({listed(name for (name,) in barcode_column_name)}): keep one, or rename the "
                "others."
            )
        else:
            barcode_column_name = barcode_column_name[0][0]
        return barcode_column_name

    def _get_batch_information(self) -> tuple[list[str] | None, pd.Series | None]:
        if self.batch_column_name is None:
            return (
                None,
                None,
            )  # will make the rest of the protocol behave without batches

        batches_series = self.annotations.loc[:, self.batch_column_name]
        batches_list = batches_series.to_list()
        # pandas' own check: np.issubdtype raises on extension dtypes, such as the
        # default string dtype of pandas 3 or nullable integers (Int64).
        if pd.api.types.is_integer_dtype(batches_series.dtype):
            batches_range = batches_series.astype(str)
        else:
            batches_range, _ = pd.factorize(batches_series, sort=False)
            batches_range = (batches_range + 1).astype(str)
        return batches_list, batches_range

    def _resolve_barcode_reuse_by_batch(self) -> pd.DataFrame:
        annotations = self.annotations.copy()
        if self.label_batches and (self.batches_range is not None):
            barcodes = annotations.loc[:, self.barcode_column_name]
            labelled = barcodes.str.contains(r"-\d+$")
            if self._reads_have_batch_suffix and barcodes.str.endswith("-1").all():
                # Independent single-well runs may each export the local -1.
                barcodes = barcodes.str.removesuffix("-1")
                labelled = barcodes.str.contains(r"-\d+$")
            suffixes = [f"-{val}" for val in self.batches_range]
            keys = barcodes.where(labelled, barcodes.astype(str) + suffixes)
            if keys.duplicated().any():
                raise InputError(
                    "The annotations file lists cells twice in the same batch "
                    f"({listed(keys[keys.duplicated()].unique())}): list each cell once."
                )
            annotations.loc[:, self.barcode_column_name] = keys
            return annotations
        elif self.label_batches:
            raise SettingsError(
                "-L true labels each barcode with its batch, and the annotations file has no "
                "batch column: add one, or give -L false."
            )
        else:
            return annotations

    def _get_barcode_list(self) -> npt.NDArray[np.str_]:
        barcodes_series = self.annotations.loc[:, self.barcode_column_name]
        barcodes_whitelist = barcodes_series.unique()
        return barcodes_whitelist

    # Observation identity
    def get_observation_id(self, barcode: str, batch_idx: str | None = None) -> str:
        """Return the final observation ID, applying batch suffix if needed.

        Args:
            barcode: The cell/sample barcode string.
            batch_idx: Optional batch index to append as a suffix.

        Returns:
            The observation ID, optionally suffixed with '-{batch_idx}'.
        """
        if self.label_batches and batch_idx is not None:
            # A single GEM well in each independently processed library is
            # named -1 by Cell Ranger. The sample sheet supplies its batch.
            if self._reads_have_batch_suffix:
                if "-" in barcode and not barcode.endswith("-1"):
                    raise InputError(
                        f"The cell barcode {barcode} has the GEM well suffix of a BAM file "
                        "that aggregates several wells, which -L true would replace with the "
                        "batch: give such a BAM file alone, with -L false, so that its own "
                        "suffixes tell the wells apart."
                    )
                barcode = barcode.removesuffix("-1")
            return f"{barcode}-{batch_idx}"
        return barcode

    # Protocol capability properties — defaults preserve existing behavior.
    # New protocol subclasses override these to alter pipeline behavior.

    @property
    def has_umi(self) -> bool:
        """Whether this protocol produces UMI information for deduplication."""
        return True

    @property
    def dedup_strategy(self) -> str:
        """Deduplication strategy: ``'keep_first'``, ``'keep_max'``, ``'position'`` or ``'fragment'``.

        ``'keep_first'`` keeps the first occurrence of each (barcode, UMI) pair
        in a UTR (the historical default). ``'keep_max'`` keeps the entry with
        the largest ``utr_size`` — appropriate for standard protocols where
        different fragments from the same molecule have different lengths.
        ``'position'`` keeps one read per (barcode, UMI, ``utr_size``), so
        molecules that share a UMI by chance but end at different positions
        count apart: right for bulk libraries, whose UTRs can hold more
        molecules than there are UMIs. ``'fragment'`` is for UMI-less
        paired-end protocols: it keeps one observation per *read name*, so the
        two mates of a fragment count once.

        The protocol's ``default_dedup_strategy``, unless ``dedup_strategy`` was
        given when it was made.
        """
        return self._dedup_strategy or self.default_dedup_strategy

    @property
    def deduplication(self) -> str:
        """How the read mapping removes duplicates: ``dedup_strategy``, or ``'none'``.

        ``'none'`` for protocols without UMIs, unless they collapse the mates of
        fragments (``'fragment'``).
        """
        strategy = self.dedup_strategy
        return strategy if self.has_umi or strategy == "fragment" else "none"

    @property
    def read_in_pair(self) -> str:
        """Which read in a pair to process: ``'first'``, ``'second'``, or ``'any'``.

        ``'first'``/``'second'`` require proper-pair flags and select the
        corresponding mate. ``'any'`` accepts all primary, non-duplicate
        alignments regardless of pair status.
        """
        return "first"

    @property
    def _reads_have_batch_suffix(self) -> bool:
        """Whether barcodes from reads already include a batch/GEM-well suffix.

        CB-tag protocols (5' 10x, standard 10x) return ``True`` because Cell
        Ranger writes barcodes like ``ATCGATCG-1``.  Sequence-based protocols
        return ``False`` (the default) — the suffix must be added by the
        pipeline via ``get_observation_id()``.
        """
        return False

    @property
    def uses_fragment_position(self) -> bool:
        """Whether to position a read pair by its *fragment*, not by one mate.

        ``False`` (default) makes the read loop call ``get_read_position``.
        ``True`` makes it call ``get_fragment_position`` instead, which also
        sees the mate coordinates — appropriate for paired-end bulk protocols
        where the fragment reaches further into the UTR than either mate.
        """
        return False

    @property
    def clamp_out_of_bounds(self) -> bool:
        """Whether a position past the UTR's distal end is clamped or dropped.

        ``False`` (default) drops such reads, the historical behaviour. Protocols
        that position by fragment set this to ``True``: a fragment can extend
        past the annotated 3' end, and dropping those would remove exactly the
        most distal fragments, biasing every UTR-size distribution proximally.
        """
        return False

    @staticmethod
    def get_fragment_position(
        ref_start: int,
        ref_end_minus1: int,
        is_reverse: bool,
        interval_strand: str,
        mate_ref_start: int,
        template_length: int,
        mate_is_usable: bool,
    ) -> int:
        """Return the position used for UTR size calculation, fragment-aware.

        The default implementation ignores the mate and delegates to
        ``get_read_position``, so protocols that do not set
        ``uses_fragment_position`` are unaffected.

        Args:
            ref_start: ``alignment.reference_start`` (0-based leftmost).
            ref_end_minus1: ``alignment.reference_end - 1`` (0-based rightmost).
            is_reverse: ``alignment.is_reverse``.
            interval_strand: Strand of the UTR interval ('+' or '-').
            mate_ref_start: ``alignment.next_reference_start``.
            template_length: ``alignment.template_length`` (signed TLEN).
            mate_is_usable: True when the pair is a proper pair whose mate is
                mapped to the same reference with a non-zero TLEN.

        Returns:
            A genomic position (int) to pass to ``get_utr_size_from_read``.
        """
        del mate_ref_start, template_length, mate_is_usable
        return Protocol.get_read_position(ref_start, ref_end_minus1, is_reverse, interval_strand)

    @staticmethod
    def get_read_position(
        ref_start: int, ref_end_minus1: int, is_reverse: bool, interval_strand: str
    ) -> int:
        """Return the read position used for UTR size calculation.

        Default implementation returns the directional start (5' end of the
        read in genome coordinates). Standard protocols override this to
        return the distal position (furthest toward the 3' end of the UTR).

        Args:
            ref_start: ``alignment.reference_start`` (0-based leftmost).
            ref_end_minus1: ``alignment.reference_end - 1`` (0-based rightmost).
            is_reverse: ``alignment.is_reverse``.
            interval_strand: Strand of the UTR interval ('+' or '-').

        Returns:
            A genomic position (int) to pass to ``get_utr_size_from_read``.
        """
        return ref_end_minus1 if is_reverse else ref_start

    # Methods to get read information from the read alignments
    @abstractmethod
    def get_reads_identity(
        self, alignment: _PySamAdapter, **kwargs: str
    ) -> tuple[str | None, str | None]:
        """Extract UMI and barcode from a read alignment.

        Implementations that need no settings of the protocol may be staticmethods.

        Args:
            alignment: A read alignment object (pysam adapter).
            **kwargs: Protocol-specific keyword arguments (e.g., bam_name).

        Returns:
            A (umi, barcode) tuple. Either value may be None if extraction fails.
        """

    @abstractmethod
    def check_strand_matches(self, read_strand: str, utr_strand: str) -> bool:
        """Check whether a read's strand matches the UTR interval strand.

        Args:
            read_strand: Strand of the read alignment ('+' or '-').
            utr_strand: Strand of the UTR interval ('+' or '-').

        Returns:
            True if the strand combination is valid for this protocol.
        """

    @staticmethod
    @abstractmethod
    def get_utr_size_from_read(read_start_position: int, interval: _IntervalData) -> int:
        """Compute the UTR size from a read's start position and the UTR interval.

        Args:
            read_start_position: Directional start position of the read.
            interval: An _IntervalData object for the UTR region.

        Returns:
            The computed UTR size in base pairs.
        """

    # Methods to process UTR sizes
    @abstractmethod
    def filter_utr_sizes(self, utr_sizes: pd.DataFrame, threshold: int = 1) -> pd.DataFrame:
        """Filter UTR size observations based on protocol-specific criteria.

        Args:
            utr_sizes: Flat DataFrame with columns (utr_name, observation_id, utr_size).
            threshold: Minimum UTR size to keep, for protocols that filter on it.

        Returns:
            Filtered DataFrame.
        """


class ProtocolThreePrime(Protocol):
    """Protocol base for 3' UTR sequencing platforms."""

    def filter_utr_sizes(self, utr_sizes: pd.DataFrame, threshold: int = 1) -> pd.DataFrame:
        self.logger.info("Filtering UTR sizes using threshold of %s counts.", threshold)
        return utr_sizes[utr_sizes["utr_size"] > threshold].copy()

    def check_strand_matches(self, read_strand: str, utr_strand: str) -> bool:
        return read_strand != utr_strand

    @staticmethod
    def get_utr_size_from_read(read_start_position: int, interval: _IntervalData) -> int:
        return abs(read_start_position - interval.start_d)


class ProtocolFivePrime(Protocol):
    """Protocol base for 5' UTR sequencing platforms."""

    utr_end = "five_prime"

    @staticmethod
    def check_strand_matches(read_strand: str, utr_strand: str) -> bool:
        return read_strand == utr_strand

    def filter_utr_sizes(self, utr_sizes: pd.DataFrame, threshold: int = 1) -> pd.DataFrame:
        logger = module_log.module_logger()
        logger.info(
            """
        For 5'UTR protocols, no UTR size filtering is performed because having transcripts
        with 5'UTR size 0 means these transcripts start at the ATG site.
        """
        )
        return utr_sizes

    @staticmethod
    def get_utr_size_from_read(read_start_position: int, interval: _IntervalData) -> int:
        return abs(read_start_position - interval.end_d)


class ProtocolTenx(ProtocolThreePrime):
    _default_label_batches = True


class ProtocolTenx3(ProtocolTenx):
    """10x Chromium v3 protocol (16 bp barcode + 12 bp UMI from read sequence)."""

    @staticmethod
    def get_reads_identity(alignment: _PySamAdapter, **_: str) -> tuple[str, str]:
        read_seq = alignment.read.seq
        read_barcode = helpers.to_string(read_seq[:16])
        read_umi = helpers.to_string(read_seq[16:28])  # 12 bp UMI
        return read_umi if len(read_seq) >= 28 else "", read_barcode


class ProtocolTenx2(ProtocolTenx):
    """10x Chromium v2 protocol (16 bp barcode + 10 bp UMI from read sequence)."""

    @staticmethod
    def get_reads_identity(alignment: _PySamAdapter, **_: str) -> tuple[str, str]:
        """Get read UMI and barcode from 10x version 2.

        Args:
            alignment: A read alignment object (pysam adapter).

        Returns:
            A (umi, barcode) tuple of strings.
        """
        read_seq = alignment.read.seq
        read_barcode = helpers.to_string(read_seq[:16])
        read_umi = helpers.to_string(read_seq[16:26])  # 10 bp UMI
        return read_umi if len(read_seq) >= 26 else "", read_barcode


def _sample_observation_id(protocol: Protocol, barcode: str, batch_idx: str | None) -> str:
    """Resolve the BAM-derived identity of a bulk protocol to its annotation ``sample_id``.

    ``get_reads_identity`` returns the BAM path as the barcode; here it is
    mapped to the friendly sample name from the annotation file when
    available, falling back to the path otherwise. A batch suffix is applied
    when ``label_batches`` is set.
    """
    name = barcode
    if protocol.sample_names is not None and barcode in protocol.sample_names:
        name = protocol.sample_names[barcode]
    if protocol.label_batches and batch_idx is not None:
        return f"{name}-{batch_idx}"
    return name


class ProtocolSmartseq(ProtocolThreePrime):
    _default_label_batches = False

    def __init__(
        self,
        merge_method: str = "union",
        call_peaks: bool = True,
        call_peaks_method: str = "kde",
        label_batches: bool | str | None = None,
        alignments: str | list[str] | None = None,
        annotations: str | pd.DataFrame | None = None,
        strandedness: str | None = None,
        kde_bandwidth: settings.Bandwidth = 12,
        kde_kernel: str = "gaussian",
        umi_length: int | None = None,
        dedup_strategy: str | None = None,
        umi_error_correction: bool = False,
    ) -> None:

        super().__init__(
            merge_method=merge_method,
            call_peaks=call_peaks,
            call_peaks_method=call_peaks_method,
            label_batches=label_batches,
            alignments=alignments,
            annotations=annotations,
            strandedness=strandedness,
            kde_bandwidth=kde_bandwidth,
            kde_kernel=kde_kernel,
            umi_length=umi_length,
            dedup_strategy=dedup_strategy,
            umi_error_correction=umi_error_correction,
        )

        if alignments is not None:
            self.sample_names, self.sample_idx = self.get_sample_names(alignments=alignments)


class ProtocolSmartseq3(ProtocolSmartseq):
    """Smart-seq3 protocol (6 bp barcode + 8 bp UMI from read sequence)."""

    @staticmethod
    def get_reads_identity(alignment: _PySamAdapter, **_: str) -> tuple[str, str]:
        read_seq = alignment.read.seq
        read_barcode = helpers.to_string(read_seq[:6])
        read_umi = helpers.to_string(read_seq[6:14])  # 8 bp UMI
        return read_umi if len(read_seq) >= 14 else "", read_barcode


class ProtocolStandardSmartseq3(ProtocolSmartseq):
    """Standard SmartSeq3 protocol — internal reads, no UMI.

    Each BAM file is one cell/sample. Internal reads from random priming can
    map to either strand, so both strands are accepted. The read position
    furthest toward the 3' end of the UTR is used for size estimation.
    No UMI deduplication is performed.
    """

    def get_observation_id(self, barcode: str, batch_idx: str | None = None) -> str:
        """Use the sample sheet identity when available."""
        return _sample_observation_id(self, barcode, batch_idx)

    @property
    def has_umi(self) -> bool:
        return False

    @property
    def read_in_pair(self) -> str:
        return "any"

    @staticmethod
    def check_strand_matches(read_strand: str, utr_strand: str) -> bool:
        return True  # accept reads from both strands

    @staticmethod
    def get_read_position(
        ref_start: int, ref_end_minus1: int, is_reverse: bool, interval_strand: str
    ) -> int:
        """Return the position furthest toward the 3' end of the UTR.

        For + strand UTRs the rightmost position is closest to the polyA.
        For - strand UTRs the leftmost position is closest to the polyA.
        """
        if interval_strand == "+":
            return ref_end_minus1
        return ref_start

    @staticmethod
    def get_reads_identity(alignment: _PySamAdapter, **kwargs: str) -> tuple[None, str]:
        read_batch_id = kwargs.get("bam_name", "S")
        return None, read_batch_id


class ProtocolTruseq(ProtocolSmartseq):
    """Standard stranded bulk RNA-seq (e.g. Illumina TruSeq Stranded mRNA).

    One BAM file per sample, no cell barcodes and no UMIs (so no
    deduplication). Reads come from randomly fragmented cDNA, so every read is
    effectively "internal": the read position furthest toward the 3' end of the
    UTR is taken as a per-read estimate of how far the molecule extends, and the
    distribution is summarized downstream by peak calling (or ``--raw_sizes``).

    The protocol is strand-aware. ``strandedness`` defaults to ``'reverse'``
    (correct for TruSeq Stranded mRNA / dUTP, where the read is antisense to the
    transcript). ``'forward'`` (sense) and ``'unstranded'`` (accept both) are
    also supported.

    For paired reads, R2 has the opposite strand convention from R1.
    Both mates can supply aligned evidence. Use the distal eligible base
    once per fragment and omit ambiguous assignments.
    """

    @property
    def has_umi(self) -> bool:
        return False

    @property
    def read_in_pair(self) -> str:
        # Single-end reads have no proper-pair flags, so accept any primary,
        # non-duplicate alignment. The mapper groups both mates by fragment.
        return "any"

    def check_strand_matches(self, read_strand: str, utr_strand: str) -> bool:
        mode = self.strandedness or "reverse"
        if mode == "reverse":
            return read_strand != utr_strand  # read antisense to the transcript
        if mode == "forward":
            return read_strand == utr_strand  # read sense to the transcript
        return True  # unstranded: accept reads from both strands

    @staticmethod
    def get_read_position(
        ref_start: int, ref_end_minus1: int, is_reverse: bool, interval_strand: str
    ) -> int:
        """Return the read position furthest toward the 3' end of the UTR.

        For + strand UTRs the rightmost base is closest to the polyA; for -
        strand UTRs the leftmost base is. Driven by the UTR strand rather than
        the read's ``is_reverse`` flag, so it is correct for reverse, forward,
        and unstranded modes alike.
        """
        return ref_end_minus1 if interval_strand == "+" else ref_start

    @staticmethod
    def get_reads_identity(alignment: _PySamAdapter, **kwargs: str) -> tuple[None, str]:
        read_batch_id = kwargs.get("bam_name", "S")
        return None, read_batch_id

    def get_observation_id(self, barcode: str, batch_idx: str | None = None) -> str:
        """The annotation's sample ID of the BAM file (see :func:`_sample_observation_id`)."""
        return _sample_observation_id(self, barcode, batch_idx)


class ProtocolBulkPe(ProtocolTruseq):
    """Unstranded, paired-end, full-length bulk RNA-seq (e.g. TruSeq RNA v2).

    Differs from :class:`ProtocolTruseq` in the two ways that matter for an
    unstranded paired-end library:

    * **one observation per fragment, not per mate.** Under an unstranded strand
      filter both mates of a fragment pass, and each one reports a *different*
      UTR size (they sit at opposite ends of the fragment). That doubles the
      counts and injects a spurious bimodality into every UTR-size distribution.
      ``dedup_strategy == 'fragment'`` collapses the mates by read name.
    * **the fragment's distal base is used, not the mate's.** A 50 bp mate reaches
      at most 50 bp into the UTR from where it starts; the fragment it belongs to
      is typically ~200 bp, and its distal end is the better estimate of how far
      the molecule extends. Mate coordinates give this for free.

    ``read_in_pair`` stays ``'any'`` deliberately. Restricting to read 1 would
    also count each fragment once, but reads are fetched per UTR interval, so a
    fragment is only seen when the fetched mate overlaps the interval. For
    fragments straddling the UTR's proximal boundary, read 1 lies outside the
    interval about half the time (the library is unstranded, so which mate is
    proximal is random), which would systematically deplete the proximal end of
    every UTR. Accepting either mate and de-duplicating by name is unbiased.

    Because a fragment can extend past the annotated 3' end,
    ``clamp_out_of_bounds`` is ``True``: such fragments are placed at the UTR's
    distal boundary rather than dropped, which would otherwise remove exactly the
    most distal fragments.

    Single-end or improperly paired alignments degrade gracefully — the fragment
    position falls back to the single-read position, i.e. to ``ProtocolTruseq``
    behaviour.
    """

    _default_strandedness = "unstranded"
    default_dedup_strategy = "fragment"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if kwargs.get("strandedness") is None:
            kwargs["strandedness"] = self._default_strandedness
        super().__init__(*args, **kwargs)

    @property
    def uses_fragment_position(self) -> bool:
        return True

    @property
    def clamp_out_of_bounds(self) -> bool:
        return True

    @staticmethod
    def get_fragment_position(
        ref_start: int,
        ref_end_minus1: int,
        is_reverse: bool,
        interval_strand: str,
        mate_ref_start: int,
        template_length: int,
        mate_is_usable: bool,
    ) -> int:
        """Return the polyA-distal base of the whole fragment.

        ``TLEN`` is defined as (rightmost mate end - leftmost mate start), so the
        fragment spans ``[min(ref_start, mate_ref_start),
        min(...) + abs(template_length))``. For a ``+`` strand UTR the distal
        base is the fragment's rightmost base, for a ``-`` strand UTR its
        leftmost.

        When the pair is unusable (single-end read, mate unmapped or on another
        reference, ``TLEN == 0``) this falls back to the single-read distal base,
        which is exactly what :meth:`ProtocolTruseq.get_read_position` returns.
        Both mates of a usable pair return the same value, which is what makes
        fragment-level de-duplication well defined.
        """
        if not mate_is_usable:
            return ProtocolTruseq.get_read_position(
                ref_start, ref_end_minus1, is_reverse, interval_strand
            )
        frag_start = ref_start if ref_start < mate_ref_start else mate_ref_start
        if interval_strand == "+":
            return frag_start + abs(template_length) - 1
        return frag_start


class ProtocolCapseq(ProtocolFivePrime):
    _default_label_batches = False
    # Smart-seq3's TSO: a tag, an 8 nt UMI and three riboguanosines.
    template_switching_oligo: str | None = "AGAGACAGATTGCGCAATGNNNNNNNNGGG"

    def __init__(
        self,
        merge_method: str = "union",
        call_peaks: bool = True,
        call_peaks_method: str = "kde",
        label_batches: bool | str | None = None,
        alignments: str | list[str] | None = None,
        annotations: str | pd.DataFrame | None = None,
        strandedness: str | None = None,
        kde_bandwidth: settings.Bandwidth = 12,
        kde_kernel: str = "gaussian",
        umi_length: int | None = 8,
        dedup_strategy: str | None = None,
        umi_error_correction: bool = False,
    ) -> None:

        super().__init__(
            merge_method=merge_method,
            call_peaks=call_peaks,
            call_peaks_method=call_peaks_method,
            label_batches=label_batches,
            alignments=alignments,
            annotations=annotations,
            strandedness=strandedness,
            kde_bandwidth=kde_bandwidth,
            kde_kernel=kde_kernel,
            umi_length=umi_length,
            dedup_strategy=dedup_strategy,
            umi_error_correction=umi_error_correction,
        )

        if alignments is not None:
            self.sample_names, self.sample_idx = self.get_sample_names(alignments=alignments)


class ProtocolCapseqSmartseq3(ProtocolCapseq):
    """CapSeq + Smart-seq3 protocol (regex UMI extraction, BAM path as identity).

    The UMI is the ``umi_length`` nt (8 by default) after the tag ``umi_tag`` in
    read 1's sequence; reads without them have no UMI.
    """

    takes_umi_length = True
    # What read 1 holds just before the UMI: the 3' end of the TSO's tag.
    umi_tag = "ATTGCGCAATG"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Take the settings of :class:`ProtocolCapseq`.

        Raises:
            ValueError: If the UMI length is None: the UMI is found by its tag
                and its length, which the read does not mark.
        """
        super().__init__(*args, **kwargs)
        if self.umi_length is None:
            raise SettingsError(
                "smart-seq_cap finds the UMI after its tag in the read sequence, so it "
                "needs the UMI's length: give --umi-length N."
            )
        self._umi_pattern = re.compile(f"{self.umi_tag}([ACGTN]{{{self.umi_length}}})")

    def get_observation_id(self, barcode: str, batch_idx: str | None = None) -> str:
        """Use the sample sheet identity when available."""
        return _sample_observation_id(self, barcode, batch_idx)

    def get_reads_identity(self, alignment: _PySamAdapter, **kwargs: str) -> tuple[str | None, str]:
        read_batch_id = kwargs.get("bam_name", "S")
        umi_match = self._umi_pattern.search(helpers.to_string(alignment.read.seq))
        return (umi_match.group(1) if umi_match else None), read_batch_id


class ProtocolCapseqSmartseq3ReadName(ProtocolCapseq):
    """CapSeq + Smart-seq3 protocol (UMI from read name, BAM path as identity).

    The UMI is the read name's last field, ``<read id>_<UMI>`` (see
    :func:`umi_from_read_name`), of ``umi_length`` nt (8 by default; None for
    any length); reads without one have no UMI.
    """

    takes_umi_length = True

    def get_observation_id(self, barcode: str, batch_idx: str | None = None) -> str:
        """Use the sample sheet identity when available."""
        return _sample_observation_id(self, barcode, batch_idx)

    def get_reads_identity(self, alignment: _PySamAdapter, **kwargs: str) -> tuple[str | None, str]:
        read_batch_id = kwargs.get("bam_name", "S")
        name = helpers.to_string(alignment.read.name)
        return umi_from_read_name(name, self.umi_length), read_batch_id


class ProtocolBulkFivePrime(ProtocolCapseqSmartseq3ReadName):
    """Bulk 5' libraries with the UMI in the read name (``<read id>_<UMI>``).

    One BAM file per sample, paired-end, with read 1 starting at the RNA's 5'
    end: its tags, UMI and spacer trimmed, and the UMI moved to the read name,
    as ``umi_tools extract`` does. A sample's UTR can hold more molecules than
    there are UMIs (4^8 = 65,536 for 8 nt), so duplicates are removed per 5'
    end: one read per sample, UMI and position (``'position'``). UMIs of any
    length by default; observations are the annotation's sample IDs. It knows
    no template-switching oligo: give ``qc priming`` the library's own.
    """

    default_dedup_strategy = "position"
    template_switching_oligo = None

    def __init__(self, *, umi_length: int | None = None, **kwargs: Any) -> None:
        super().__init__(umi_length=umi_length, **kwargs)

    def get_observation_id(self, barcode: str, batch_idx: str | None = None) -> str:
        """The annotation's sample ID of the BAM file (see :func:`_sample_observation_id`)."""
        return _sample_observation_id(self, barcode, batch_idx)


class ProtocolFiveTenx(ProtocolFivePrime):
    _default_label_batches = True
    # The 3' end of the gel bead oligo: what read 1 holds between the UMI and the cDNA.
    template_switching_oligo = "TTTCTTATATGGG"

    @property
    def _reads_have_batch_suffix(self) -> bool:
        """CB tag from 5' 10x BAMs includes the GEM well suffix (e.g. ``-1``)."""
        return True

    @staticmethod
    def get_reads_identity(alignment: _PySamAdapter, **_: str) -> tuple[str | None, str | None]:
        """Get read UMI and barcode from 5' 10x version 1.1 via BAM tags.

        Args:
            alignment: A read alignment object (pysam adapter) with CB/UB tags.

        Returns:
            A (umi, barcode) tuple. Either value is None if the BAM tag is missing.
        """
        # The cell barcode CB tag includes a suffix with a dash separator followed by
        # a number. This number denotes the GEM well, and is used to virtualize
        # barcodes in order to achieve a higher effective barcode diversity when
        # combining samples generated from separate GEM well channel runs. Normally,
        # this number will be "1" across all barcodes when analyzing a sample generated
        # from a single GEM well channel. It can either be left in place and treated as
        # part of a unique barcode identifier, or explicitly parsed out to leave only
        # the barcode sequence itself.
        try:
            read_barcode = cast(
                "str", alignment.optional_field("CB")
            )  # 16bp + "-<GEM well number>"
        except KeyError:
            read_barcode = None

        try:
            read_umi = cast("str", alignment.optional_field("UB"))  # 10bp
        except KeyError:
            read_umi = None
        return read_umi, read_barcode


class ProtocolStandardTenx3(ProtocolTenx):
    """Standard 10x Chromium v3 protocol — Cell Ranger BAM input.

    Reads barcode from the ``CB`` BAM tag and UMI from the ``UB`` tag.
    Uses Read 2 position for UTR size estimation. Deduplicates by keeping
    the **maximum** ``utr_size`` per (barcode, UMI) pair, since different
    tagmentation events on PCR copies of the same cDNA molecule produce
    fragments with the same UMI but different lengths.

    .. note::
        This protocol only supports BAM files produced by Cell Ranger.
    """

    default_dedup_strategy = "keep_max"

    @property
    def _reads_have_batch_suffix(self) -> bool:
        """CB tag from Cell Ranger BAMs includes the GEM well suffix (e.g. ``-1``)."""
        return True

    @property
    def read_in_pair(self) -> str:
        # Cell Ranger writes R2 alignments as single-end (flag=0/16) — R1 is
        # never aligned, it only carries barcode+UMI. Requiring proper-pair +
        # second-in-pair bits would reject every read.
        return "any"

    @staticmethod
    def check_strand_matches(read_strand: str, utr_strand: str) -> bool:
        # 10x Chromium 3' v3 R2 aligns in the SENSE direction relative to the
        # gene (verified empirically against Cell Ranger output: 98%+ of R2
        # reads at + strand genes like GAPDH/B2M map to the + strand). This
        # overrides ProtocolThreePrime's antisense default, which is correct
        # only for the custom (non-standard) 10x library chemistries.
        return read_strand == utr_strand

    @staticmethod
    def get_read_position(
        ref_start: int, ref_end_minus1: int, is_reverse: bool, interval_strand: str
    ) -> int:
        # For sense-oriented R2 reads, the polyA-distal end of the read (the
        # base furthest toward the gene's 3' end) is what we want as the read
        # position — so utr_size reflects how deep into the 3' UTR the
        # fragment extends. This is driven by the UTR's strand, not the
        # read's ``is_reverse`` flag.
        if interval_strand == "+":
            return ref_end_minus1
        return ref_start

    @staticmethod
    def get_reads_identity(alignment: _PySamAdapter, **_: str) -> tuple[str | None, str | None]:
        try:
            read_barcode = cast("str", alignment.optional_field("CB"))
        except KeyError:
            read_barcode = None
        try:
            read_umi = cast("str", alignment.optional_field("UB"))
        except KeyError:
            read_umi = None
        return read_umi, read_barcode


class ProtocolStandardTenx2(ProtocolStandardTenx3):
    """Standard 10x Chromium v2 protocol — Cell Ranger BAM input.

    Identical to v3 for the standard protocol since Cell Ranger already
    handles UMI length differences and writes corrected ``CB``/``UB`` tags.
    """


class UnknownProtocolError(SettingsError, NotImplementedError):
    """A protocol platform, or a version of one, that utrcalling has not."""


def create(platform: str, version: int, **kwargs: Any) -> Protocol:
    """Create a Protocol instance for the given sequencing platform and version.

    Args:
        platform: Sequencing platform identifier (e.g., '10x', 'smartseq').
        version: Protocol version number.
        **kwargs: Passed to the Protocol constructor (annotations, merge_method, etc.).

    Returns:
        A Protocol subclass instance configured for the specified platform.

    Raises:
        UnknownProtocolError: If the platform/version combination is not supported.
    """
    return protocol_class(platform, version)(**kwargs)


def protocol_class(platform: str, version: int) -> type[Protocol]:
    """The Protocol subclass for a sequencing platform and version (see :func:`create`).

    Raises:
        UnknownProtocolError: If the platform/version combination is not supported.
    """
    if platform not in PROTOCOLS:
        raise UnknownProtocolError(
            f"Unknown protocol platform {platform!r}: expected one of "
            f"{', '.join(platform_names())}."
        )
    protocols = PROTOCOLS.get(platform)
    if isinstance(protocols, type):  # any version
        return protocols
    if version not in protocols:
        versions = " or ".join(map(str, sorted(protocols)))
        raise UnknownProtocolError(
            f"{platform} has no protocol version {version}: give -v/--protocol-version {versions}."
        )
    return protocols[version]


def platform_names() -> list[str]:
    """The names of the protocol platforms, without their other spellings."""
    spellings = {name for names in _PLATFORMS.values() for name in names}
    plugins = [name for name in PROTOCOLS.names() if name not in spellings]
    return [names[0] for names in _PLATFORMS.values()] + plugins


# The protocols of each platform (--protocol-platform): a Protocol subclass for
# platforms without versions, such as bulk RNA-seq, or one per version. Plugins
# add theirs, by an entry point of the group utrcalling.protocols (see
# core.registry and docs/extending.md).
TENX = {2: ProtocolTenx2, 3: ProtocolTenx3}
SMARTSEQ = {3: ProtocolSmartseq3}
SMARTSEQ_CAP = {3: ProtocolCapseqSmartseq3}
SMARTSEQ_CAP_READNAME = {3: ProtocolCapseqSmartseq3ReadName}
FIVE_PRIME_TENX = {1: ProtocolFiveTenx}
STANDARD_TENX = {2: ProtocolStandardTenx2, 3: ProtocolStandardTenx3}
STANDARD_SMARTSEQ = {3: ProtocolStandardSmartseq3}
_PLATFORMS = {
    "TENX": ("10x", "10_x", "tenx", "ten_x"),
    "SMARTSEQ": ("smartseq", "smart-seq"),
    "SMARTSEQ_CAP": ("smart-seq_cap", "smartseq_cap"),
    "SMARTSEQ_CAP_READNAME": ("smart-seq_cap-readname", "smartseq_cap-readname"),
    "FIVE_PRIME_TENX": ("5prime10x", "5'10x", "5'10_x", "5'tenx"),
    "STANDARD_TENX": ("standard_10x", "standard_10_x", "standard_tenx"),
    "STANDARD_SMARTSEQ": ("standard_smartseq", "standard_smart-seq"),
    "ProtocolTruseq": ("truseq", "truseq_stranded", "standard_truseq", "standard_bulk"),
    "ProtocolBulkPe": ("bulk_pe", "bulk-pe", "standard_bulk_pe", "unstranded_bulk_pe"),
    "ProtocolBulkFivePrime": ("bulk_5prime", "bulk-5prime"),
}
PROTOCOLS: Registry[type[Protocol] | Mapping[int, type[Protocol]]] = Registry(
    "protocol platform",
    "utrcalling.protocols",
    {name: f"{__name__}:{attribute}" for attribute, names in _PLATFORMS.items() for name in names},
)
