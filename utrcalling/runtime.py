"""The utrcalling command line: `utrcalling COMMAND`, or `utrcalling GROUP COMMAND`."""

import sys
from collections.abc import Callable
from types import TracebackType

from cyclopts import App, Group, Parameter

from utrcalling._metadata import __version__ as version
from utrcalling.commands import call_peaks, count, map_reads, run
from utrcalling.commands.process import (
    concatenate,
    filter_sites,
    filter_utrs,
    keep_multi_site,
    pseudobulk,
    rename_sites,
)
from utrcalling.commands.qc import (
    batches,
    cells,
    known_sites,
    pas_distance,
    peaks,
    priming,
    report,
    score_bandwidths,
)
from utrcalling.commands.stats import site_usage
from utrcalling.commands.tools import length_index, mean_sizes, site_sequences, to_fractions
from utrcalling.core.errors import UtrcallingError

# Where users report bugs: unexpected errors end with it.
ISSUES = "https://github.com/AndreMacedo88/utrcalling/issues"
# The exit status of errors that users can fix, as of command lines that cannot be read.
USER_ERROR = 2

PIPELINE = Group("Pipeline", sort_key=0)
COMMAND_GROUPS = Group("Command groups", sort_key=1)

app = App(
    name="utrcalling",
    help="Count the molecules at each UTR site, per cell or sample, from RNA-seq reads.",
    version=f"Software version: {version}",
    version_flags=["--version", "-V"],
    # Flags only switch things on: no --no-raw-sizes and the like.
    default_parameter=Parameter(negative=()),
    # Return to main() instead of exiting, so that tests can run commands in-process.
    result_action="return_value",
)
app["--help"].group = "Help"
app["--version"].group = "Help"

# `run` does what `map-reads` and then `count` do; `call-peaks` continues `run -r`.
app.command(run.run, name="run", group=PIPELINE, sort_key=0)
app.command(map_reads.map_reads, name="map-reads", group=PIPELINE, sort_key=1)
app.command(count.count, name="count", group=PIPELINE, sort_key=2)
app.command(call_peaks.call_peaks, name="call-peaks", group=PIPELINE, sort_key=3)

# The groups come in the order of an analysis, like scanpy's pp and tl: process
# the count matrix, compute the measures to analyse from it, then test them.
process = App(
    name="process",
    help=(
        "Prepare the site count matrix: filter sites and UTRs, keep multi-site UTRs, "
        "join experiments, sum cells into units per sample."
    ),
    group=COMMAND_GROUPS,
    sort_key=0,
)
process.command(filter_sites.filter_sites, name="filter-sites", sort_key=0)
process.command(filter_utrs.filter_utrs, name="filter-utrs", sort_key=1)
process.command(keep_multi_site.keep_multi_site, name="keep-multi-site", sort_key=2)
process.command(rename_sites.rename_sites, name="rename-sites", sort_key=3)
process.command(concatenate.concatenate, name="concatenate", sort_key=4)
process.command(pseudobulk.pseudobulk, name="pseudobulk", sort_key=5)
app.command(process)

tools = App(
    name="tools",
    help=(
        "Compute the measures to analyse from site counts: site usage, mean UTR sizes, "
        "length indices, and the sequences around sites."
    ),
    group=COMMAND_GROUPS,
    sort_key=1,
)
tools.command(to_fractions.to_fractions, name="to-fractions", sort_key=0)
tools.command(mean_sizes.mean_sizes, name="mean-sizes", sort_key=1)
tools.command(length_index.length_index, name="length-index", sort_key=2)
tools.command(site_sequences.site_sequences, name="site-sequences", sort_key=3)
app.command(tools)

stats = App(
    name="stats",
    help=(
        "Test which UTRs change the use of their sites: between conditions, along "
        "trajectories, between groups, with effect sizes."
    ),
    group=COMMAND_GROUPS,
    sort_key=2,
)
stats.command(site_usage.site_usage, name="site-usage", sort_key=0)
app.command(stats)

qc = App(
    name="qc",
    help="Quality control: tables that describe sites, cells and samples, at any step.",
    group=COMMAND_GROUPS,
    sort_key=3,
)
# From the whole picture to the details: the matrices, cells, groups of cells,
# and sites, then the choice of bandwidth.
qc.command(report.report, name="report", sort_key=0)
qc.command(cells.cells, name="cells", sort_key=1)
qc.command(batches.batches, name="batches", sort_key=2)
qc.command(known_sites.known_sites, name="known-sites", sort_key=3)
qc.command(pas_distance.pas_distance, name="pas-distance", sort_key=4)
qc.command(priming.priming, name="priming", sort_key=5)
qc.command(peaks.peaks, name="peaks", sort_key=6)
qc.command(score_bandwidths.score_bandwidths, name="score-bandwidths", sort_key=7)
app.command(qc)

# The commands' names before version 4.0.0, which the paper's workflows use. They
# keep working, but the help lists only the names above. (`call-peaks` with -c,
# now `count`, is rewritten by update_old_command_lines.)
OLD_NAMES: dict[str, Callable[..., None]] = {
    "prepare-reference-and-map-reads": map_reads.map_reads,
    "call-peaks-different-bandwidths": call_peaks.call_peaks,
    "remove-peaks-below-threshold": filter_sites.filter_sites,
    "select-alternative-transcription-events": keep_multi_site.keep_multi_site,
    "generate-names": rename_sites.rename_sites,
    "concatenate-experiments": concatenate.concatenate,
    "counts-to-percentages": to_fractions.to_fractions,
    "compute-mean-utr-sizes": mean_sizes.mean_sizes,
    "check-distance-to-pas": pas_distance.pas_distance,
    "estimate-best-bandwidth": score_bandwidths.score_bandwidths,
}
for old_name, command in OLD_NAMES.items():
    app.command(command, name=old_name, show=False)


def hyphenate_long_options(tokens: list[str]) -> list[str]:
    """Spell long options with hyphens: `--kde_bandwidth` becomes `--kde-bandwidth`.

    Before version 4.0.0 they were spelled with underscores, as in the paper's
    workflows. Tokens after `--` are values, and stay as they are.
    """
    hyphenated: list[str] = []
    for position, token in enumerate(tokens):
        if token == "--":
            return hyphenated + tokens[position:]
        if token.startswith("--"):
            option, equals, value = token.partition("=")
            token = option.replace("_", "-") + equals + value
        hyphenated.append(token)
    return hyphenated


def update_old_command_lines(tokens: list[str]) -> list[str]:
    """Rewrite a command line written for an earlier version as today's.

    Long options get hyphens (see hyphenate_long_options). Before version 5.0.0,
    `call-peaks` counted the sites from the read mappings that `-c` gives: that
    is `count` now, and `call-peaks` takes a raw-sizes count matrix.
    """
    tokens = hyphenate_long_options(tokens)
    old_call_peaks = tokens[:1] == ["call-peaks"] and any(
        token == "-c" or token.partition("=")[0] == "--utr-sizes-counts" for token in tokens
    )
    if old_call_peaks:
        tokens = ["count", *tokens[1:]]
    return tokens


def show_error(message: str) -> None:
    """Show *message* in a red panel on standard error, as literal text."""
    from rich.console import Console
    from rich.panel import Panel
    from rich.text import Text

    # Text: brackets in a message, as in a list of names, are not markup.
    Console(stderr=True).print(
        Panel(Text(message), title="Error", title_align="left", border_style="red")
    )


def log_to_files(error: BaseException, message: str) -> None:
    """Record *message*, and *error*'s traceback, in the log file of a command that writes one.

    The console has already shown the error: only the file handlers get it.
    """
    import logging

    logger = logging.getLogger("utrcalling")
    record = logger.makeRecord(
        logger.name,
        logging.ERROR,
        __file__,
        0,
        message,
        (),
        (type(error), error, error.__traceback__),
    )
    for handler in logger.handlers:
        if isinstance(handler, logging.FileHandler):
            handler.handle(record)


def user_error_message(error: UtrcallingError | MemoryError | OSError) -> str:
    """The message to show for an error that users can fix.

    Errors of the input files, the settings or the installed tools come as
    UtrcallingError. A file that cannot be read or written (a full disk, a
    folder without permission) and memory that runs out are the machine's,
    not utrcalling's.
    """
    if isinstance(error, UtrcallingError):
        return str(error)
    if isinstance(error, MemoryError):
        return (
            "utrcalling ran out of memory: run it with more memory (such as a larger "
            "cluster job), or with fewer --cores where the command has them, since each "
            "worker process holds its own share of the data."
        )
    reason = error.strerror or str(error)
    place = f" ({error.filename})" if error.filename else ""
    return f"A file could not be read or written{place}: {reason}."


def report_bug(
    kind: type[BaseException], error: BaseException, traceback: TracebackType | None
) -> None:
    """Show an unexpected error's traceback, and where to report it (sys.excepthook)."""
    sys.__excepthook__(kind, error, traceback)
    if isinstance(error, Exception):  # not Ctrl-C
        log_to_files(error, f"Unexpected error: {error!r}")
        print(
            f"\nutrcalling {version} stopped on an unexpected error, a bug: please report it "
            f"at {ISSUES}, with the command line and the message above.",
            file=sys.stderr,
        )


def main() -> None:
    """Run `utrcalling` with the command line's arguments.

    Errors that users can fix (see user_error_message) end the run with their
    message in a red panel and exit status 2. Other errors are bugs: they keep
    their traceback, followed by where to report them (report_bug).
    """
    from utrcalling import show_logo

    show_logo()
    sys.excepthook = report_bug
    try:
        app(update_old_command_lines(sys.argv[1:]))
    except (UtrcallingError, MemoryError, OSError) as error:
        message = user_error_message(error)
        show_error(message)
        log_to_files(error, message)
        sys.exit(USER_ERROR)


if __name__ == "__main__":
    main()
