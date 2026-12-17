"""The errors that users can fix, in their settings, input files or installed tools.

The command line (`runtime.main`) shows their message in a red panel, without a
traceback, and exits with status 2. Any other error is a bug in utrcalling: it
keeps its traceback, followed by where to report it.

Each kind also derives from the built-in error that code catching such errors
expects, such as ValueError, so that a library user's `except ValueError` keeps
working.

The messages follow one style: what is wrong, naming the file or the option as
the user gave it; then, after a colon, what to do. Whole sentences, ending with
a period.
"""

from collections.abc import Iterable, Sequence


class UtrcallingError(Exception):
    """Something for the user to fix, not a bug in utrcalling."""


class SettingsError(UtrcallingError, ValueError):
    """Settings (options) that do not fit each other, the protocol or the data."""


class InputError(UtrcallingError, ValueError):
    """An input file that is missing or unreadable, or lacks what the step needs."""


class MissingFileError(InputError, FileNotFoundError):
    """An input file that does not exist."""


class ToolError(UtrcallingError, RuntimeError):
    """An external program, such as R with DRIMSeq, that is missing or failed."""


def listed(names: Iterable[object], shown: int = 3) -> str:
    """The first *shown* of *names*, for a message, as in "1, 2, 3 and 19 more"."""
    texts = [str(name) for name in names]
    if not texts:
        return "none"
    rest = len(texts) - shown
    return ", ".join(texts[:shown]) + (f" and {rest} more" if rest > 0 else "")


def missing_columns(missing: Sequence[object], columns: Iterable[object]) -> InputError:
    """The error for columns that a matrix's cell annotations lack, naming those they have."""
    plural = "s" if len(missing) > 1 else ""
    return InputError(
        f"The cell annotations (.obs) of the matrix have no column{plural} "
        f"{', '.join(map(str, missing))}: they have {listed(columns, shown=20)}."
    )


def counted(number: int, noun: str, plural: str | None = None) -> str:
    """*number* with its noun, as in "1 batch" or "2 batches"."""
    return f"{number} {noun if number == 1 else plural or noun + 's'}"
