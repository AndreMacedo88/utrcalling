"""CLI tests: subcommands parse, --help works, and the tool entry points behave."""

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse

from utrcalling.commands.qc.report import MULTIQC_HEADER

os.chdir(str(Path(__file__).resolve().parents[0]))


def _run_cli(*args, timeout=30):
    """Run utrcalling CLI with the given args and return CompletedProcess."""
    return subprocess.run(
        [sys.executable, "-m", "utrcalling.runtime", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _parse(*tokens):
    """The function and the arguments, defaults included, that `utrcalling <tokens>` runs."""
    from utrcalling import runtime

    command, bound, _ = runtime.app.parse_args(
        runtime.hyphenate_long_options(list(tokens)), exit_on_error=False, print_error=False
    )
    bound.apply_defaults()
    return command, bound.arguments


def _help(*command):
    """The help page of `utrcalling <command>`."""
    from rich.console import Console

    from utrcalling import runtime

    console = Console(file=io.StringIO(), width=100)
    runtime.app([*command, "--help"], console=console)
    return console.file.getvalue()


def _cli_error(*args):
    """Run `utrcalling <args>` in this process, expecting a clean error: its exit code and message."""
    from utrcalling import runtime

    stderr = io.StringIO()
    with (
        mock.patch.object(sys, "argv", ["utrcalling", *map(str, args)]),
        contextlib.redirect_stderr(stderr),
    ):
        try:
            runtime.main()
        except SystemExit as stop:
            return stop.code, " ".join(stderr.getvalue().replace("│", " ").split())
    raise AssertionError(f"utrcalling {' '.join(map(str, args))} did not stop")


RUN = ["run", "annotation.gtf", "-a", "sample.bam", "-A", "anno.csv"]

COUNT = ["count", "utr_reference.parquet", "-c", "mappings.parquet"]
MAP_READS = ["map-reads", "annotation.gtf", "-a", "sample.bam", "-A", "anno.csv"]

# The commands outside the pipeline, by group, and the arguments they need.
GROUPED_COMMANDS = {
    ("process", "filter-sites"): ["in.h5ad", "out.h5ad"],
    ("process", "filter-utrs"): ["in.h5ad", "out.h5ad", "-m", "500"],
    ("process", "keep-multi-site"): ["in.h5ad", "out.h5ad"],
    ("process", "rename-sites"): ["in.h5ad", "out.h5ad"],
    ("process", "concatenate"): ["-i", "a.h5ad", "b.h5ad", "-o", "out.h5ad"],
    ("process", "pseudobulk"): ["in.h5ad", "out.h5ad", "--by", "sample"],
    ("tools", "to-fractions"): ["in.h5ad", "out.h5ad"],
    ("tools", "mean-sizes"): ["in.h5ad", "out.h5ad"],
    ("tools", "length-index"): ["in.h5ad", "out.h5ad"],
    ("tools", "site-sequences"): ["in.h5ad", "genome.fa", "out.tsv"],
    ("stats", "site-usage"): ["in.h5ad", "out.tsv", "--full", "~ condition"],
    ("qc", "report"): ["a.h5ad", "b.h5ad", "-o", "report.tsv"],
    ("qc", "cells"): ["in.h5ad", "out.tsv"],
    ("qc", "batches"): ["in.h5ad", "out", "-g", "batch"],
    ("qc", "known-sites"): ["in.h5ad", "known.bed", "out.tsv"],
    ("qc", "pas-distance"): ["in.h5ad", "out.tsv", "genome.fa"],
    ("qc", "priming"): ["in.h5ad", "genome.fa", "out.tsv"],
    ("qc", "peaks"): ["in.h5ad", "out.tsv"],
    ("qc", "score-bandwidths"): ["in.h5ad", "out.tsv", "genome.fa"],
}
# Every command, with the arguments it needs.
COMMANDS = {
    ("run",): RUN[1:],
    ("map-reads",): MAP_READS[1:],
    ("count",): COUNT[1:],
    ("call-peaks",): ["in.h5ad", "out"],
    **GROUPED_COMMANDS,
}
# The names before version 4.0.0, which the paper's workflows use.
OLD_NAMES = {
    ("map-reads",): "prepare-reference-and-map-reads",
    ("call-peaks",): "call-peaks-different-bandwidths",
    ("process", "filter-sites"): "remove-peaks-below-threshold",
    ("process", "keep-multi-site"): "select-alternative-transcription-events",
    ("process", "rename-sites"): "generate-names",
    ("process", "concatenate"): "concatenate-experiments",
    ("tools", "to-fractions"): "counts-to-percentages",
    ("tools", "mean-sizes"): "compute-mean-utr-sizes",
    ("qc", "pas-distance"): "check-distance-to-pas",
    ("qc", "score-bandwidths"): "estimate-best-bandwidth",
}


class TestCLIHelp(unittest.TestCase):
    """`--help` describes every command, grouped by purpose."""

    def test_main_help(self):
        result = _run_cli("--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("Count the molecules at each UTR site", result.stdout)

    def test_version(self):
        result = _run_cli("--version")
        self.assertEqual(result.returncode, 0)
        self.assertIn("Software version:", result.stdout)

    def test_main_help_lists_the_pipeline_and_the_command_groups(self):
        page = _help()
        for panel in ("Pipeline", "Command groups"):
            self.assertIn(panel, page)
        for command in ("run", "map-reads", "count", "call-peaks"):
            self.assertIn(command, page)
        for group in ("process", "tools", "stats", "qc"):
            self.assertIn(group, page)

    def test_group_help_lists_its_commands(self):
        for group, command in GROUPED_COMMANDS:
            with self.subTest(group=group, command=command):
                self.assertIn(command, _help(group))

    def test_old_names_are_not_listed(self):
        page = _help()
        for old_name in OLD_NAMES.values():
            with self.subTest(old_name=old_name):
                self.assertNotIn(old_name, page)

    def test_every_command_has_a_help_page(self):
        for command in COMMANDS:
            with self.subTest(command=command):
                self.assertIn(f"Usage: utrcalling {' '.join(command)}", _help(*command))

    def test_pipeline_options_are_grouped_into_panels(self):
        page = _help("run")
        for panel in ("Inputs", "Protocol and samples", "Peak calling", "Output and resources"):
            self.assertIn(panel, page)

    def test_bandwidth_defaults_are_shown_as_typed(self):
        self.assertIn("[default: 12]", _help("call-peaks"))
        # The help's words, without the line breaks and borders of its box.
        page = " ".join(_help("qc", "score-bandwidths").replace("│", " ").split())
        self.assertIn("for 3' data 4 6 8 10 12 15 20;", page)
        self.assertIn("for 5' data 1 2 3 5 8 12 scott:0.25 scott:0.5 scott silverman:0.5", page)


class TestOldCommandNames(unittest.TestCase):
    """The names before version 4.0.0, which the paper's workflows use, still work."""

    def test_old_and_new_names_run_the_same_command(self):
        for new_name, old_name in OLD_NAMES.items():
            arguments = COMMANDS[new_name]
            with self.subTest(old_name=old_name):
                self.assertEqual(_parse(old_name, *arguments), _parse(*new_name, *arguments))

    def test_call_peaks_with_read_mappings_is_count(self):
        # Before 5.0.0, call-peaks counted the sites of the read mappings given
        # with -c; call-peaks now calls the peaks of a raw-sizes count matrix.
        from utrcalling.runtime import update_old_command_lines

        for flag in (["-c", "mappings.parquet"], ["--utr_sizes_counts", "mappings.parquet"]):
            old = ["call-peaks", "utr_reference.parquet", *flag, "-r"]
            with self.subTest(flag=flag[0]):
                self.assertEqual(_parse(*update_old_command_lines(old)), _parse(*COUNT, "-r"))
        self.assertListEqual(
            update_old_command_lines(["call-peaks", "--utr-sizes-counts=m.parquet", "u.parquet"]),
            ["count", "--utr-sizes-counts=m.parquet", "u.parquet"],
        )
        new = ["call-peaks", "raw.h5ad", "peaks", "-b", "12"]
        self.assertListEqual(update_old_command_lines(new), new)


class TestOptionSpellings(unittest.TestCase):
    """Long options are spelled with hyphens, and with underscores as before 4.0.0."""

    def test_underscores_and_hyphens_give_the_same_options(self):
        options = ["--protocol_version", "2", "--kde_bandwidth", "30", "--no_log_file"]
        self.assertEqual(
            _parse(*RUN, *options), _parse(*RUN, *[o.replace("_", "-") for o in options])
        )
        _, arguments = _parse(*RUN, *options)
        self.assertEqual(arguments["protocol_version"], 2)
        self.assertEqual(arguments["kde_bandwidth"], 30)
        self.assertIs(arguments["no_log_file"], True)

    def test_only_the_option_name_changes(self):
        from utrcalling.runtime import hyphenate_long_options

        tokens = ["--out_path=my_out.h5ad", "-o", "my_out.h5ad", "--", "--not_an_option"]
        self.assertListEqual(
            hyphenate_long_options(tokens),
            ["--out-path=my_out.h5ad", "-o", "my_out.h5ad", "--", "--not_an_option"],
        )

    def test_several_alignments_follow_one_flag(self):
        _, arguments = _parse("run", "g.gtf", "-a", "x.bam", "y.bam", "-A", "a.csv", "-L", "True")
        self.assertListEqual(arguments["alignments"], ["x.bam", "y.bam"])
        self.assertIs(arguments["label_batches"], True)


class TestCLIInvalidArgs(unittest.TestCase):
    """Test that invalid arguments produce appropriate errors."""

    def assertRefused(self, *tokens, message):
        from cyclopts import CycloptsError

        with self.assertRaisesRegex(CycloptsError, message):
            _parse(*tokens)

    def test_run_no_args_fails(self):
        result = _run_cli("run")
        self.assertEqual(result.returncode, 2)
        self.assertIn("requires an argument", result.stdout + result.stderr)

    def test_call_peaks_no_args_fails(self):
        result = _run_cli("call-peaks")
        self.assertEqual(result.returncode, 2)

    def test_summarization_level_is_utr_or_gene_in_any_case(self):
        self.assertEqual(_parse(*RUN, "-s", "UTR")[1]["summarization_level"], "utr")
        self.assertEqual(_parse(*RUN, "-s", "Gene")[1]["summarization_level"], "gene")
        self.assertEqual(_parse(*RUN)[1]["summarization_level"], "utr")
        self.assertRefused(*RUN, "-s", "transcript", message="expected one of utr, gene")

    def test_label_batches_takes_true_or_false(self):
        cases = {"True": True, "yes": True, "1": True, "False": False, "no": False, "0": False}
        for text, expected in cases.items():
            with self.subTest(label_batches=text):
                self.assertIs(_parse(*RUN, "-L", text)[1]["label_batches"], expected)
        self.assertIs(_parse(*RUN, "-L", "-i")[1]["label_batches"], True)
        self.assertIsNone(_parse(*RUN)[1]["label_batches"])
        self.assertRefused(*RUN, "-L", "maybe", message="expected true or false, got 'maybe'")

    def test_choices_are_checked(self):
        self.assertRefused(*RUN, "--strandedness", "sideways", message="sideways")
        self.assertRefused(*RUN, "-m", "both", message="both")

    def test_bandwidths_are_numbers_of_nt_or_rules(self):
        for option in ("-b", "--kde-bandwidth", "--kde_bandwidth"):
            for command in (RUN, COUNT):
                with self.subTest(option=option, command=command[0]):
                    self.assertEqual(_parse(*command)[1]["kde_bandwidth"], 12)
                    self.assertEqual(_parse(*command, option, "7.5")[1]["kde_bandwidth"], 7.5)
                    arguments = _parse(*command, option, "Scott:0.50")[1]
                    self.assertEqual(arguments["kde_bandwidth"], "scott:0.5")
        _, arguments = _parse("call-peaks", "in.h5ad", "out", "-b", "12", "silverman", "0")
        self.assertEqual(arguments["bandwidths"], (12, "silverman", 0))
        _, arguments = _parse("qc", "peaks", "in.h5ad", "out.tsv", "-b", "scott:0.5")
        self.assertEqual(arguments["bandwidth"], "scott:0.5")
        _, arguments = _parse("qc", "score-bandwidths", "in.h5ad", "o.tsv", "g.fa", "-b", "scott")
        self.assertEqual(arguments["bandwidths"], ("scott",))

    def test_optimize(self):
        for command in (RUN, COUNT):
            with self.subTest(command=command[0]):
                _, arguments = _parse(*command, "-b", "Optimize", "--candidates", "2", "scott:0.5")
                self.assertEqual(arguments["kde_bandwidth"], "optimize")
                self.assertEqual(arguments["candidates"], (2, "scott:0.5"))
                self.assertIsNone(_parse(*command)[1]["genome"])
        _, arguments = _parse("call-peaks", "in.h5ad", "out", "-b", "optimize", "--genome", "g.fa")
        self.assertEqual((arguments["bandwidths"], arguments["genome"]), (("optimize",), "g.fa"))
        self.assertRefused(
            "call-peaks", "in.h5ad", "out", "-b", "optimize", "12", message="give it alone"
        )
        self.assertRefused(*RUN, "--candidates", "optimize", message="expected a number of nt")

    def test_filter_sites_groups(self):
        _, arguments = _parse("process", "filter-sites", "in.h5ad", "out.h5ad", "-g", "Treatment")
        self.assertEqual(arguments["groupby"], "Treatment")
        old = ["remove-peaks-below-threshold", "in.h5ad", "out.h5ad", "-t", "0.05", "-m", "10"]
        _, arguments = _parse(*old)
        self.assertEqual((arguments["threshold"], arguments["minimum_counts"]), (0.05, 10))
        self.assertIsNone(arguments["groupby"])

    def test_pseudobulk_units_and_bins(self):
        tokens = ["process", "pseudobulk", "in.h5ad", "out.h5ad", "--by", "sample", "cell_type"]
        _, arguments = _parse(*tokens, "--bins", "pseudotime:3", "dpt:time:2")
        self.assertEqual(arguments["by"], ["sample", "cell_type"])
        self.assertEqual(arguments["bins"], ("pseudotime:3", "dpt:time:2"))
        self.assertEqual(arguments["min_cells"], 10)
        _, arguments = _parse(*tokens)
        self.assertIsNone(arguments["bins"])
        for wrong in ("pseudotime", "pseudotime:three", ":3"):
            self.assertRefused(*tokens, "--bins", wrong, message="expected COLUMN:N")
        self.assertRefused("process", "pseudobulk", "in.h5ad", "out.h5ad", message="requires")

    def test_site_usage_options(self):
        tokens = ["stats", "site-usage", "in.h5ad", "out.tsv", "--full", "~ C(batch) + condition"]
        _, arguments = _parse(*tokens)
        self.assertEqual(arguments["reduced"], "~ 1")
        self.assertEqual(arguments["engine"], "dirmult")
        self.assertEqual(arguments["permutations"], (49, 199, 999))
        self.assertEqual(arguments["effect_range"], (10, 90))
        self.assertFalse(arguments["permute"])
        self.assertIsNone(arguments["contrast"])
        options = ["--engine", "DRIMSeq", "--contrast", "treated", "control", "--permute"]
        options += ["--permutations", "99", "999", "--effect-range", "5", "95"]
        options += ["--precision-moderation", "Common", "--replicates", "sample"]
        _, arguments = _parse(*tokens, *options)
        self.assertEqual(arguments["engine"], "drimseq")
        self.assertEqual(arguments["contrast"], ("treated", "control"))
        self.assertEqual(arguments["permutations"], (99, 999))
        self.assertEqual(arguments["effect_range"], (5.0, 95.0))
        self.assertEqual(arguments["precision_moderation"], "common")
        self.assertTrue(arguments["permute"])
        self.assertRefused(
            *tokens, "--engine", "deseq2", message="expected one of dirmult, drimseq"
        )
        self.assertRefused("stats", "site-usage", "in.h5ad", "out.tsv", message="requires")

    def test_filter_utrs_needs_its_minimum(self):
        _, arguments = _parse("process", "filter-utrs", "in.h5ad", "out.h5ad", "-m", "500")
        self.assertEqual(arguments["minimum_molecules"], 500)
        self.assertRefused("process", "filter-utrs", "in.h5ad", "out.h5ad", message="requires")

    def test_bandwidths_are_checked(self):
        self.assertRefused(
            *RUN, "-b", "wide", message="expected a number of nt or a rule .scott, silverman."
        )
        self.assertRefused(*RUN, "-b", "0", message="must be above 0")
        self.assertRefused(
            *COUNT, "-b", "scott:-1", message="factor of scott must be a number above 0"
        )
        self.assertRefused(*RUN, "--candidates", "4", "0", message="must be above 0")
        self.assertRefused("qc", "peaks", "in.h5ad", "out.tsv", "-b", "0", message="above 0")
        self.assertRefused("call-peaks", "in.h5ad", "out", "-b", "12", "-3", message="above 0")

    def test_the_kde_kernel_is_one_of_scikit_learns_in_any_case(self):
        _, arguments = _parse("qc", "peaks", *GROUPED_COMMANDS["qc", "peaks"])
        self.assertEqual(arguments["kde_kernel"], "gaussian")
        _, arguments = _parse("qc", "peaks", "in.h5ad", "o.tsv", "--kde-kernel", "Linear")
        self.assertEqual(arguments["kde_kernel"], "linear")
        self.assertRefused(
            "qc", "peaks", "in.h5ad", "o.tsv", "--kde-kernel", "box", message="expected one of"
        )
        # The others take several, to compare them.
        commands = [RUN, COUNT, ["call-peaks", "in.h5ad", "out"]]
        commands.append(["qc", "score-bandwidths", *GROUPED_COMMANDS["qc", "score-bandwidths"]])
        for command in commands:
            with self.subTest(command=command[:2]):
                self.assertEqual(_parse(*command)[1]["kde_kernel"], ("gaussian",))
                arguments = _parse(*command, "--kde-kernel", "Linear", "gaussian", "linear")[1]
                self.assertEqual(arguments["kde_kernel"], ("linear", "gaussian"))
                self.assertRefused(
                    *command, "--kde-kernel", "box", message="expected one of gaussian"
                )

    def test_scores_and_peak_callers_are_named_in_any_case(self):
        commands = [RUN, COUNT, ["call-peaks", "in.h5ad", "out"]]
        commands.append(["qc", "score-bandwidths", *GROUPED_COMMANDS["qc", "score-bandwidths"]])
        for command in commands:
            with self.subTest(command=command[:2]):
                arguments = _parse(*command)[1]
                self.assertEqual((arguments["scores"], arguments["peak_caller"]), (None, "kde"))
                arguments = _parse(
                    *command, "--score", "Known-Sites", "PAS", "--peak-caller", "KDE"
                )[1]
                self.assertEqual(arguments["scores"], ("known-sites", "pas"))
                self.assertEqual(arguments["peak_caller"], "kde")
                self.assertRefused(*command, "--score", "best", message="Unknown score 'best'")
                self.assertRefused(
                    *command, "--peak-caller", "gmm", message="Unknown peak caller 'gmm'"
                )
        _, arguments = _parse("qc", "peaks", "in.h5ad", "o.tsv", "--peak-caller", "kde")
        self.assertEqual(arguments["peak_caller"], "kde")

    def test_site_sequences_read_to_the_utrs_end(self):
        command = ["tools", "site-sequences", "in.h5ad", "g.fa", "out.fa"]
        _, arguments = _parse(*command, "--upstream", "UTR", "--downstream", "0")
        self.assertEqual((arguments["upstream"], arguments["downstream"]), ("utr", 0))
        _, arguments = _parse(*command)
        self.assertEqual((arguments["upstream"], arguments["downstream"]), (50, 50))
        self.assertRefused(*command, "--upstream", "long", message="a number of nt or utr")

    def test_known_sites(self):
        _, arguments = _parse(*RUN, "-b", "optimize", "--known-sites", "refTSS.bed.gz")
        self.assertEqual(arguments["known_sites"], "refTSS.bed.gz")
        score = ["qc", "score-bandwidths", "in.h5ad", "o.tsv"]  # no genome: known sites
        _, arguments = _parse(*score, "--score", "known-sites", "--known-sites", "k.bed", "-w", "5")
        self.assertEqual((arguments["known_sites"], arguments["window"]), ("k.bed", 5))
        self.assertIsNone(arguments["genome_path"])

    def test_the_bootstrap(self):
        peaks = ["qc", "peaks", "in.h5ad", "o.tsv"]
        self.assertEqual((_parse(*peaks)[1]["bootstrap"], _parse(*peaks)[1]["seed"]), (0, 0))
        _, arguments = _parse(*peaks, "--bootstrap", "100", "--seed", "7")
        self.assertEqual((arguments["bootstrap"], arguments["seed"]), (100, 7))

    def test_a_flag_without_its_values_is_refused(self):
        self.assertRefused("run", "g.gtf", "-a", "-A", "a.csv", message="at least 1")

    def test_nonexistent_subcommand(self):
        result = _run_cli("nonexistent-command")
        self.assertNotEqual(result.returncode, 0)
        self.assertRefused("process", "nonexistent-command", message="Unknown command")

    def test_no_args_prints_usage(self):
        result = _run_cli()
        self.assertEqual(result.returncode, 0)
        self.assertIn("Usage: utrcalling COMMAND", result.stdout)


class TestProtocolVersionDefault(unittest.TestCase):
    """Without -v, the commands and their tool functions default to version 3.

    Version 2 used to be the command default, although only 10x and standard_10x
    implement it, so e.g. `-p smartseq` failed unless the user passed `-v 3`.
    """

    def test_commands_default_to_version_3(self):
        for argv in (RUN, MAP_READS, COUNT):
            name = argv[0]
            with self.subTest(command=name):
                self.assertEqual(_parse(*argv)[1]["protocol_version"], 3)

    def test_tool_functions_default_to_version_3(self):
        import inspect

        from utrcalling.commands.count import count
        from utrcalling.commands.map_reads import map_reads
        from utrcalling.commands.run import run

        for tool in (run, map_reads, count):
            with self.subTest(tool=tool.__name__):
                default = inspect.signature(tool).parameters["protocol_version"].default
                self.assertEqual(default, 3)


class _StopAfterProtocol(Exception):
    """Raised by the patched protocol factory to end the tool run early."""


class TestToolsForwardKdeBandwidth(unittest.TestCase):
    """`--kde_bandwidth` and `--kde-kernel` must reach the protocol, which builds the peak caller.

    Without it, the standard (non --raw_sizes) path silently uses the default
    bandwidth of 12 whatever the user passes.
    """

    def _protocol_kwargs(self, tool, *args, **kwargs):
        with (
            mock.patch("utrcalling.core.protocol.create", side_effect=_StopAfterProtocol) as create,
            self.assertRaises(_StopAfterProtocol),
        ):
            tool(
                *args,
                kde_bandwidth=150,
                kde_kernel=("linear",),
                log_level="error",
                no_log_file=True,
                **kwargs,
            )
        return create.call_args.kwargs

    def test_run_forwards_kde_bandwidth(self):
        from utrcalling.commands.run import run

        kwargs = self._protocol_kwargs(
            run, "annotation.gtf", alignments=["sample.bam"], annotations_file="anno.csv"
        )
        self.assertEqual(kwargs["kde_bandwidth"], 150)
        self.assertEqual(kwargs["kde_kernel"], "linear")
        self.assertEqual(kwargs["call_peaks_method"], "kde")

    def test_count_forwards_kde_bandwidth(self):
        from utrcalling.commands.count import count

        kwargs = self._protocol_kwargs(
            count, "utr_reference.parquet", utr_sizes_counts=["mappings.parquet"]
        )
        self.assertEqual(kwargs["kde_bandwidth"], 150)
        self.assertEqual(kwargs["kde_kernel"], "linear")


class TestUmiOptions(unittest.TestCase):
    """`--umi-length` and `--dedup-strategy` reach the protocol of `run` and `map-reads`."""

    def _protocol_kwargs(self, tool, **kwargs):
        with (
            mock.patch("utrcalling.core.protocol.create", side_effect=_StopAfterProtocol) as create,
            self.assertRaises(_StopAfterProtocol),
        ):
            tool(
                "annotation.gtf",
                alignments=["sample.bam"],
                annotations_file="anno.csv",
                log_level="error",
                no_log_file=True,
                **kwargs,
            )
        return create.call_args.kwargs

    def test_both_commands_parse_them(self):
        for argv in (RUN, MAP_READS):
            with self.subTest(command=argv[0]):
                arguments = _parse(*argv, "--umi-length", "7", "--dedup-strategy", "position")[1]
                self.assertEqual(arguments["umi_length"], 7)
                self.assertEqual(arguments["dedup_strategy"], "position")
                self.assertEqual(_parse(*argv, "--umi-length", "Any")[1]["umi_length"], "any")
                defaults = _parse(*argv)[1]
                self.assertIsNone(defaults["umi_length"])
                self.assertIsNone(defaults["dedup_strategy"])

    def test_wrong_values_are_refused(self):
        from cyclopts import CycloptsError

        for value in ("0", "-7", "seven", "7.5"):
            with (
                self.subTest(umi_length=value),
                self.assertRaisesRegex(CycloptsError, "expected a number of nt"),
            ):
                _parse(*RUN, "--umi-length", value)
        with self.assertRaises(CycloptsError):
            _parse(*RUN, "--dedup-strategy", "fragment")

    def test_given_settings_reach_the_protocol(self):
        from utrcalling.commands.map_reads import map_reads
        from utrcalling.commands.run import run

        for tool in (run, map_reads):
            with self.subTest(tool=tool.__name__):
                kwargs = self._protocol_kwargs(tool, umi_length=7, dedup_strategy="position")
                self.assertEqual(kwargs["umi_length"], 7)
                self.assertEqual(kwargs["dedup_strategy"], "position")
                # any: None, any length
                self.assertIsNone(self._protocol_kwargs(tool, umi_length="any")["umi_length"])
                # Not given: the protocol's own defaults (8 nt for smart-seq_cap).
                kwargs = self._protocol_kwargs(tool)
                self.assertNotIn("umi_length", kwargs)
                self.assertNotIn("dedup_strategy", kwargs)

    def test_help_lists_them(self):
        page = _help("run")
        self.assertIn("--umi-length", page)
        self.assertIn("--dedup-strategy", page)
        self.assertIn("bulk_5prime", page)
        self.assertIn("--umi-error-correction", page)
        self.assertNotIn("--no-umi-error-correction", page)

    def test_umi_error_correction_is_an_opt_in_flag(self):
        from cyclopts import CycloptsError

        for argv in (RUN, MAP_READS):
            with self.subTest(command=argv[0]):
                self.assertFalse(_parse(*argv)[1]["umi_error_correction"])
                self.assertTrue(_parse(*argv, "--umi-error-correction")[1]["umi_error_correction"])
                with self.assertRaises(CycloptsError):
                    _parse(*argv, "--no-umi-error-correction")

    def test_umi_error_correction_reaches_the_protocol_only_when_given(self):
        from utrcalling.commands.map_reads import map_reads
        from utrcalling.commands.run import run

        for tool in (run, map_reads):
            with self.subTest(tool=tool.__name__):
                kwargs = self._protocol_kwargs(tool, umi_length=8, umi_error_correction=True)
                self.assertIs(kwargs["umi_error_correction"], True)
                self.assertNotIn("umi_error_correction", self._protocol_kwargs(tool))

    def _refusal(self, *options):
        """Run `run` with *options*: its exit code and its error, on one line."""
        from utrcalling import runtime

        argv = ["utrcalling", *RUN, *options, "--no-log-file", "-l", "error"]
        stderr = io.StringIO()
        with (
            mock.patch.object(sys, "argv", argv),
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit) as stop,
        ):
            runtime.main()
        return stop.exception.code, " ".join(stderr.getvalue().replace("│", " ").split())

    def test_refused_umi_error_corrections_are_clean_errors(self):
        for options, message in [
            (
                ["-p", "bulk_5prime"],
                "needs a fixed UMI length (--umi-length N; ProtocolBulkFivePrime reads UMIs of "
                "any length).",
            ),
            (["-p", "bulk_5prime", "--umi-length", "any"], "needs a fixed UMI length"),
            (
                ["-p", "bulk_5prime", "--umi-length", "8", "--dedup-strategy", "keep_max"],
                "needs duplicates removed per position (--dedup-strategy position; "
                "ProtocolBulkFivePrime removes them by keep_max).",
            ),
            (["-p", "smart-seq_cap-readname"], "removes them by keep_first"),
            (["-p", "truseq"], "needs UMIs, and ProtocolTruseq reads none."),
        ]:
            with self.subTest(options=options):
                code, error = self._refusal(*options, "--umi-error-correction")
                self.assertEqual(code, 2)
                self.assertIn("Error", error)
                self.assertIn(message, error)
                self.assertNotIn("Traceback", error)

    def test_refused_protocol_settings_are_clean_errors(self):
        code, error = self._refusal("-p", "truseq", "--dedup-strategy", "position")
        self.assertEqual(code, 2)
        self.assertIn("ProtocolTruseq reads no UMIs, so it cannot remove duplicates", error)

    def test_create_protocol_turns_refusals_into_settings_errors(self):
        from utrcalling.commands.options import SettingsError, create_protocol

        with self.assertRaisesRegex(SettingsError, "reads no UMIs") as refusal:
            create_protocol(
                "truseq",
                1,
                annotations=pd.DataFrame({"sample_id": ["S1"]}),
                dedup_strategy="position",
            )
        self.assertIsInstance(refusal.exception, ValueError)
        # Other refusals of the settings, as by the kernel's check, become SettingsError too.
        with self.assertRaisesRegex(SettingsError, "Unknown kernel 'boxy'") as refusal:
            create_protocol(
                "truseq", 1, annotations=pd.DataFrame({"sample_id": ["S1"]}), kde_kernel="boxy"
            )
        self.assertIs(type(refusal.exception.__cause__), ValueError)


class _StopAfterMapping(Exception):
    """Raised by the patched read mapping to end the tool run early."""


class TestToolsForwardCores(unittest.TestCase):
    """`--cores` must reach the read mapping, the longest step, in `run` and `map-reads`.

    `map-reads` had no `--cores` before 5.2.0: inside a workflow it used all cores
    but one, whatever the rule's threads.
    """

    def _mapping_n_jobs(self, tool, **kwargs):
        with (
            mock.patch("utrcalling.core.protocol.create"),
            mock.patch("utrcalling.core.utr_mapping.check_alignments"),
            mock.patch("utrcalling.core.core.prepare_utr_reference_regions"),
            mock.patch(
                "utrcalling.core.core.map_aligned_reads", side_effect=_StopAfterMapping
            ) as mapping,
            self.assertRaises(_StopAfterMapping),
        ):
            tool(
                "annotation.gtf",
                alignments=["sample.bam"],
                annotations_file="anno.csv",
                log_level="error",
                no_log_file=True,
                **kwargs,
            )
        return mapping.call_args.kwargs["n_jobs"]

    def test_run_and_map_reads_forward_cores(self):
        from utrcalling.commands.map_reads import map_reads
        from utrcalling.commands.run import run

        for tool in (run, map_reads):
            with self.subTest(tool=tool.__name__):
                self.assertEqual(self._mapping_n_jobs(tool, cores=3), 3)
                # Without --cores, joblib's default of all cores but one
                self.assertIsNone(self._mapping_n_jobs(tool))

    def test_map_reads_parses_cores(self):
        self.assertEqual(_parse(*MAP_READS, "--cores", "4")[1]["cores"], 4)
        self.assertIsNone(_parse(*MAP_READS)[1]["cores"])
        # the name of the paper's workflows too
        old = ["prepare-reference-and-map-reads", *MAP_READS[1:], "--cores", "2"]
        self.assertEqual(_parse(*old)[1]["cores"], 2)


class TestOptimizeNeedsTheGenome(unittest.TestCase):
    """`-b optimize` refuses to start without what it needs, before mapping any read."""

    def _refused(self, tool, *args, message, **kwargs):
        with (
            mock.patch("utrcalling.core.protocol.create") as create,
            self.assertRaisesRegex((ValueError, FileNotFoundError), message),
        ):
            tool(*args, kde_bandwidth="optimize", log_level="error", no_log_file=True, **kwargs)
        create.assert_not_called()

    def test_run_and_count(self):
        from utrcalling.commands.count import count
        from utrcalling.commands.run import run

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        (tmp / "genome.fa").write_text(">1\nACGT\n")
        tools = {
            "run": (run, ["g.gtf"], {"alignments": ["x.bam"], "annotations_file": "a.csv"}),
            "count": (count, ["ref.parquet"], {"utr_sizes_counts": ["m.parquet"]}),
        }
        for name, (tool, args, kwargs) in tools.items():
            with self.subTest(tool=name):
                self._refused(
                    tool,
                    *args,
                    **kwargs,
                    message="The pas score needs the genome sequence .FASTA. of the annotation: "
                    "give it with --genome",
                )
                # 5' protocols score by the initiator.
                self._refused(
                    tool,
                    *args,
                    **kwargs,
                    protocol_platform="5prime10x",
                    protocol_version=1,
                    message="The initiator score needs the genome",
                )
                self._refused(
                    tool,
                    *args,
                    **kwargs,
                    scores=("known-sites",),
                    message="The known-sites score needs a BED file of known sites: give it "
                    "with --known-sites",
                )
                self._refused(
                    tool,
                    *args,
                    **kwargs,
                    genome="missing.fa",
                    message="no file at missing.fa, which --genome gives",
                )
                self._refused(
                    tool,
                    *args,
                    **kwargs,
                    genome=str(tmp / "genome.fa"),
                    summarization_level="gene",
                    message="use -s utr",
                )

    def test_several_kernels_need_optimize(self):
        from utrcalling.commands.count import count
        from utrcalling.commands.run import run

        tools = {
            "run": (run, ["g.gtf"], {"alignments": ["x.bam"], "annotations_file": "a.csv"}),
            "count": (count, ["ref.parquet"], {"utr_sizes_counts": ["m.parquet"]}),
        }
        for name, (tool, args, kwargs) in tools.items():
            with (
                self.subTest(tool=name),
                mock.patch("utrcalling.core.protocol.create") as create,
                self.assertRaisesRegex(
                    ValueError, "--kde-kernel gaussian linear: give one kernel, or several with"
                ),
            ):
                tool(*args, **kwargs, kde_kernel=("gaussian", "linear"), no_log_file=True)
            create.assert_not_called()


class TestCountRecordsTheUtrEnd(unittest.TestCase):
    """5' protocols count UTR sizes from the UTR's 3' end, and their matrices say so.

    The matrices also record how the reads were deduplicated, which stored read
    mappings carry from `map-reads` to `count`.
    """

    def _count(self, platform, **protocol_settings):
        """Map the 5' test reads with *platform*, store them, and count them: the record."""
        from utrcalling import runtime
        from utrcalling.core import protocol, provenance, utr_mapping

        test_data = Path(__file__).resolve().parent / "test_data"
        tmpdir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmpdir)
        reference = pd.read_parquet(test_data / "test_UTR_reference_5prime.parquet")
        reference.to_parquet(tmpdir / "reference.parquet")
        bam = str(test_data / "test_CapPhospho_genome_102_coordsort.bam")
        protocol_ = protocol.create(
            platform=platform,
            version=3,
            alignments=bam,
            annotations=str(test_data / "smartseq3_anno.csv"),
            **protocol_settings,
        )
        intervals = utr_mapping.generate_utr_intervals(reference)
        utr_mapping.map_reads_to_utr(bam, intervals, protocol_).to_parquet(
            tmpdir / "mappings.parquet"
        )
        # CapSeq names each sample after its BAM file, not after a barcode.
        annotations = pd.read_csv(test_data / "smartseq3_anno.csv")
        annotations.drop(columns="Sample_Barcode").to_csv(tmpdir / "anno.csv", index=False)

        argv = ["utrcalling", "count", str(tmpdir / "reference.parquet")]
        argv += ["-c", str(tmpdir / "mappings.parquet"), "-p", platform]
        argv += ["-A", str(tmpdir / "anno.csv"), "-o", str(tmpdir / "sites.h5ad")]
        argv += ["--no-log-file", "-l", "warning", "--cores", "1"]
        with mock.patch.object(sys, "argv", argv):
            runtime.main()
        info = provenance.recorded(ad.read_h5ad(tmpdir / "sites.h5ad"))
        self.assertListEqual(info["commands"], [" ".join(argv)])
        return info

    def test_five_prime_capseq_mappings(self):
        info = self._count("smart-seq_cap-readname")
        self.assertEqual(info["utr_end"], "five_prime")
        self.assertEqual(info["matrix"], "peaks")
        self.assertEqual(info["protocol_platform"], "smart-seq_cap-readname")
        self.assertEqual(info["dedup_strategy"], "keep_first")
        self.assertEqual(info["umi_length"], 8)

    def test_bulk_five_prime_mappings(self):
        info = self._count("bulk_5prime", umi_length=8)
        self.assertEqual(info["utr_end"], "five_prime")
        self.assertEqual(info["dedup_strategy"], "position")
        self.assertEqual(info["umi_length"], 8)
        self.assertEqual(self._count("bulk_5prime")["umi_length"], "any")
        self.assertNotIn("umi_error_correction", info)
        self.assertNotIn("umi_error_model", info)

    def test_umi_error_correction(self):
        info = self._count("bulk_5prime", umi_length=8, umi_error_correction=True)
        self.assertIs(info["umi_error_correction"], True)
        self.assertEqual(info["umi_error_algorithm"], "cap_phospho_ranked_v1")
        models = info["umi_error_model"]
        self.assertListEqual(
            list(models.columns),
            [
                "error_rate_per_base",
                "default_error_rate_used",
                "effective_umi_space_share",
                "umis_removed",
            ],
        )
        self.assertEqual(models.index.name, "input")
        self.assertEqual(len(models), 1)
        self.assertTrue(models.index[0].endswith("mappings.parquet"))
        # The test BAM file is small: too few UMIs to measure the error rate.
        self.assertTrue(models["default_error_rate_used"].iloc[0])
        # The molecules of the mapping summary are those left after the correction
        # (none removed here: the test reads have no UMI errors).
        off = self._count("bulk_5prime", umi_length=8)["mapping_summary"]
        removed = off.loc["total", "molecules"] - info["mapping_summary"].loc["total", "molecules"]
        self.assertEqual(removed, models["umis_removed"].iloc[0])


class TestConcatenateRecord(unittest.TestCase):
    """A joined matrix has a mapping summary only if every experiment has one."""

    def test_an_experiment_without_a_summary_leaves_none(self):
        from utrcalling import runtime
        from utrcalling.core import provenance, qc

        tmpdir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmpdir)
        var = pd.DataFrame({"utr_name": ["A"], "utr_size": [10]}, index=["A_1-10"])
        for name in ("with", "without"):
            adata = ad.AnnData(
                X=np.ones((2, 1), dtype=np.int32),
                obs=pd.DataFrame(index=[f"{name}_1", f"{name}_2"]),
                var=var,
            )
            provenance.record(adata, matrix="raw_sizes")
            if name == "with":
                summary = qc.mapping_summary(["a.bam"], [{"molecules": 2}], {})
                with mock.patch.object(sys, "argv", ["utrcalling", "run"]):
                    provenance.record(adata, matrix="raw_sizes", mapping_summary=summary)
            adata.write_h5ad(tmpdir / f"{name}.h5ad")
        argv = ["utrcalling", "process", "concatenate", "-o", str(tmpdir / "both.h5ad")]
        argv += ["-i", str(tmpdir / "with.h5ad"), str(tmpdir / "without.h5ad")]
        with mock.patch.object(sys, "argv", argv):
            runtime.main()
        info = provenance.recorded(ad.read_h5ad(tmpdir / "both.h5ad"))
        self.assertEqual(info["matrix"], "raw_sizes")
        self.assertNotIn("mapping_summary", info)

    def _umi_error_models(self, *with_models):
        """Join a matrix per entry, with UMI error models if True: the joined record."""
        from utrcalling import runtime
        from utrcalling.core import provenance, qc

        tmpdir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmpdir)
        var = pd.DataFrame({"utr_name": ["A"], "utr_size": [10]}, index=["A_1-10"])
        paths = []
        for number, with_model in enumerate(with_models):
            adata = ad.AnnData(
                X=np.ones((1, 1), dtype=np.int32), obs=pd.DataFrame(index=[f"S{number}"]), var=var
            )
            model = {
                "error_rate_per_base": 0.001 * (number + 1),
                "default_error_rate_used": False,
                "effective_umi_space_share": 0.75,
                "umis_removed": number,
            }
            models = qc.umi_error_models([f"S{number}.bam"], [model]) if with_model else None
            with mock.patch.object(sys, "argv", ["utrcalling", "run"]):
                provenance.record(adata, matrix="raw_sizes", umi_error_model=models)
            paths.append(str(tmpdir / f"S{number}.h5ad"))
            adata.write_h5ad(paths[-1])
        argv = ["utrcalling", "process", "concatenate", "-o", str(tmpdir / "all.h5ad"), "-i"]
        with mock.patch.object(sys, "argv", argv + paths):
            runtime.main()
        return provenance.recorded(ad.read_h5ad(tmpdir / "all.h5ad"))

    def test_umi_error_models_of_every_experiment(self):
        models = self._umi_error_models(True, True)["umi_error_model"]
        self.assertListEqual(models.index.tolist(), ["S0.bam", "S1.bam"])
        self.assertListEqual(models["umis_removed"].tolist(), [0, 1])
        self.assertListEqual(models["error_rate_per_base"].tolist(), [0.001, 0.002])

    def test_an_experiment_without_umi_error_models_leaves_none(self):
        self.assertNotIn("umi_error_model", self._umi_error_models(True, False))
        self.assertNotIn("umi_error_model", self._umi_error_models(False, True))


class TestScoreBandwidthsCommand(unittest.TestCase):
    """`utrcalling qc score-bandwidths` writes the scorer's table, given the genome."""

    def test_genome_reaches_the_scorer_and_the_table_is_written(self):
        from utrcalling.commands.qc.score_bandwidths import score_bandwidths

        tmpdir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmpdir)
        genome_path = tmpdir / "genome.fa"
        genome_path.write_text(">chr1\nACGT\n")
        out_path = tmpdir / "scores.tsv"
        scores = pd.DataFrame(
            {"initiator": [0.25, 0.5], "sites": [9, 4], "sites_per_utr": [3.0, 4 / 3]},
            index=pd.MultiIndex.from_tuples(
                [("linear", 7), ("linear", 12)], names=["kernel", "bandwidth"]
            ),
        )

        with (
            mock.patch("utrcalling.core.helpers.check_if_path_and_open"),
            mock.patch(
                "utrcalling.core.peak_calling_anndata.score_bandwidths", return_value=scores
            ) as scorer,
        ):
            score_bandwidths(
                input_path="experiment.h5ad",
                out_path=str(out_path),
                genome_path=str(genome_path),
                bandwidths=(7, 12),
                hamming=0,
                kde_kernel=("linear",),
                utr_end="five_prime",
                scores=("initiator",),
                known_sites="known.bed",
                window=3,
            )

        kwargs = scorer.call_args.kwargs
        self.assertEqual(kwargs["genome"], str(genome_path))
        self.assertEqual(kwargs["bandwidths"], (7, 12))
        self.assertEqual(kwargs["hamming"], 0)
        self.assertEqual(kwargs["kernel"], ("linear",))
        self.assertEqual(kwargs["utr_end"], "five_prime")
        self.assertEqual(kwargs["scores"], ("initiator",))
        self.assertEqual((kwargs["known_sites"], kwargs["window"]), ("known.bed", 3))
        self.assertEqual(kwargs["method"], "kde")
        written = pd.read_csv(out_path, sep="\t", index_col=[0, 1])
        pd.testing.assert_frame_equal(written, scores)


class TestPasDistanceCommand(unittest.TestCase):
    """`utrcalling qc pas-distance`: each site's distance to the nearest PAS hexamer."""

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmpdir)
        self._write_sites("+")

    def _write_sites(self, strand):
        # One UTR on chr1:100-200 (1-based) with molecules ending at UTR sizes
        # 40, 41 and 42: 5, 20 and 8 molecules over the four cells.
        var = pd.DataFrame(
            {
                "utr_name": ["UTR0"] * 3,
                "utr_size": [40, 41, 42],
                "gene_name": ["Gene0"] * 3,
                "chrom": ["chr1"] * 3,
                "start": [100] * 3,
                "end": [200] * 3,
                "strand": [strand] * 3,
            },
            index=["Gene0_1-40", "Gene0_2-41", "Gene0_3-42"],
        )
        counts = np.array([[2, 5, 2], [1, 6, 1], [2, 4, 3], [0, 5, 2]], dtype=np.int32)
        obs = pd.DataFrame(index=[f"cell_{i}" for i in range(4)])
        ad.AnnData(X=counts, obs=obs, var=var).write_h5ad(self.tmpdir / "sites.h5ad")

    def _table(self, chr1):
        (self.tmpdir / "genome.fa").write_text(f">chr1\n{chr1}\n")
        argv = ["utrcalling", "qc", "pas-distance", str(self.tmpdir / "sites.h5ad")]
        argv += [str(self.tmpdir / "distances.tsv"), str(self.tmpdir / "genome.fa")]
        argv += ["-H", "0", "--cores", "1"]
        from utrcalling import runtime

        with mock.patch.object(sys, "argv", argv):
            runtime.main()
        return pd.read_csv(self.tmpdir / "distances.tsv", sep="\t", index_col="site")

    def test_distance_is_counted_from_the_end_of_the_hexamer(self):
        # The UTR sequence starts at 0-based genome position 99, so an AATAAA at
        # 119 ends 26 nt into the UTR: sites 40, 41 and 42 are 14, 15 and 16 nt
        # downstream of it.
        table = self._table("C" * 119 + "AATAAA" + "C" * 175)
        self.assertListEqual(list(table.index), ["Gene0_1-40", "Gene0_2-41", "Gene0_3-42"])
        self.assertListEqual(table.pas_distance.tolist(), [14, 15, 16])
        self.assertListEqual(table.molecules.tolist(), [5, 20, 8])
        self.assertListEqual(table.pas_hexamer.tolist(), ["AATAAA"] * 3)
        # Distances are whole numbers in the file too.
        first_row = (self.tmpdir / "distances.tsv").read_text().splitlines()[1]
        self.assertEqual(first_row, "Gene0_1-40\tGene0\tUTR0\t40\t5\tAATAAA\t14")
        self.assertListEqual(table.utr_size.tolist(), [40, 41, 42])
        self.assertListEqual(table.gene_name.tolist(), ["Gene0"] * 3)

    def test_minus_strand_utrs_give_the_same_distances(self):
        # UTR sizes count from the UTR's 5' end in transcript orientation, which
        # on the - strand is genome position 200. TTTATT at 0-based 174-179 is
        # an AATAAA ending 26 nt into the UTR on that strand, as above.
        self._write_sites("-")
        table = self._table("C" * 174 + "TTTATT" + "C" * 120)
        self.assertListEqual(table.pas_distance.tolist(), [14, 15, 16])

    def test_utrs_without_a_hexamer_have_no_distance(self):
        # Used to crash: numpy cannot concatenate an empty list of arrays.
        table = self._table("C" * 300)
        self.assertTrue(table.pas_distance.isna().all())
        self.assertTrue(table.pas_hexamer.isna().all())
        self.assertListEqual(table.molecules.tolist(), [5, 20, 8])


class TestQcCommands(unittest.TestCase):
    """The qc commands write their tables where they are told, and refuse wrong matrices."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        var = pd.DataFrame(
            {"utr_name": ["A", "A", "B"], "utr_size": [100, 200, 50], "gene_name": ["G", "G", "H"]},
            index=["G_1-100", "G_2-200", "H_1-50"],
        )
        obs = pd.DataFrame({"batch": ["x", "x", "y"]}, index=["c1", "c2", "c3"])
        counts = np.array([[4, 1, 3], [2, 2, 0], [1, 5, 6]], dtype=np.int32)
        ad.AnnData(X=counts, obs=obs, var=var).write_h5ad(self.tmp / "sites.h5ad")

    def _run(self, *args):
        from utrcalling import runtime

        with mock.patch.object(sys, "argv", ["utrcalling", "qc", *map(str, args)]):
            runtime.main()

    def test_report_with_and_without_the_multiqc_header(self):
        self._run("report", self.tmp / "sites.h5ad", "-o", self.tmp / "plain.tsv")
        self._run("report", self.tmp / "sites.h5ad", "-o", self.tmp / "r_mqc.tsv", "--multiqc")
        plain = (self.tmp / "plain.tsv").read_text()
        multiqc = (self.tmp / "r_mqc.tsv").read_text()
        self.assertTrue(plain.startswith("file\tmatrix"))
        self.assertTrue(multiqc.startswith("# id: 'utrcalling'\n"))
        self.assertEqual(multiqc.removeprefix(MULTIQC_HEADER), plain)
        table = pd.read_csv(self.tmp / "r_mqc.tsv", sep="\t", comment="#", index_col="file")
        self.assertListEqual(list(table.index), ["sites.h5ad"])
        self.assertEqual(table.loc["sites.h5ad", "molecules"], 24)

    def test_cells(self):
        self._run("cells", self.tmp / "sites.h5ad", self.tmp / "cells.tsv", "-m", "3")
        cells = pd.read_csv(self.tmp / "cells.tsv", sep="\t", index_col="cell")
        self.assertListEqual(cells.molecules.tolist(), [8, 4, 12])
        self.assertListEqual(cells.utrs_measured.tolist(), [2, 1, 2])

    def test_batches_writes_two_tables_after_the_prefix(self):
        self._run("batches", self.tmp / "sites.h5ad", self.tmp / "b.tsv", "-g", "batch", "-m", "1")
        groups = pd.read_csv(self.tmp / "b_groups.tsv", sep="\t", index_col="group")
        pairs = pd.read_csv(self.tmp / "b_pairs.tsv", sep="\t", index_col=["group_1", "group_2"])
        self.assertListEqual(groups.cells.tolist(), [2, 1])
        self.assertListEqual(list(pairs.index), [("x", "y")])
        self.assertEqual(pairs.utrs.iloc[0], 1)  # only UTR A has two sites

    def test_known_sites(self):
        sites = ad.read_h5ad(self.tmp / "sites.h5ad")
        sites.var["chrom"], sites.var["strand"] = "1", "+"
        sites.var["start"], sites.var["end"] = 1001, 1500
        sites.write_h5ad(self.tmp / "placed.h5ad")
        (self.tmp / "known.bed").write_text("chr1\t1099\t1100\tpA\t0\t+\n")
        self._run(
            "known-sites",
            self.tmp / "placed.h5ad",
            self.tmp / "known.bed",
            self.tmp / "known.tsv",
            "--utr-end",
            "three_prime",
            "-w",
            "60",
        )
        known = pd.read_csv(self.tmp / "known.tsv", sep="\t", index_col="site")
        # The sites lie at 1101, 1201 and 1051: 1, 101 and 49 nt from 1100.
        self.assertListEqual(known.known_site_distance.tolist(), [1, 101, 49])
        self.assertListEqual(known.near_known_site.tolist(), [True, False, True])

    def _place(self, chrom="1"):
        """The sites on chromosome *chrom* at 1101, 1201 and 1051 (3') or 1401, 1301 and 1451 (5')."""
        sites = ad.read_h5ad(self.tmp / "sites.h5ad")
        sites.var["chrom"], sites.var["strand"] = chrom, "+"
        sites.var["start"], sites.var["end"] = 1001, 1500
        sites.write_h5ad(self.tmp / "placed.h5ad")

    def test_priming_three_prime(self):
        self._place()
        genome = list("C" * 1600)
        genome[1101:1107] = "AAAAAA"  # after the site at 1101
        genome[1061:1068] = "AAAAAAA"  # 10 nt after the site at 1051
        (self.tmp / "genome.fa").write_text(f">chr1\n{''.join(genome)}\n")
        args = [self.tmp / "placed.h5ad", self.tmp / "genome.fa", self.tmp / "priming.tsv"]
        with self.assertLogs("utrcalling", level="INFO") as logs:
            self._run("priming", *args, "--utr-end", "three_prime", "-w", "10")
        table = pd.read_csv(self.tmp / "priming.tsv", sep="\t", index_col="site")
        self.assertListEqual(table.internal_priming.tolist(), [True, False, False])
        self.assertListEqual(table.downstream.tolist(), ["AAAAAACCCC", "C" * 10, "C" * 10])
        # 1 of the 3 sites, 7 of the 24 molecules.
        self.assertIn("Flagged for internal priming: 33.3% of the sites, 29.2% of", logs.output[-1])

    def test_priming_five_prime_with_a_tso_and_sites_off_the_genome(self):
        self._place(chrom="2")
        sites = ad.read_h5ad(self.tmp / "placed.h5ad")
        sites.var["chrom"] = ["1", "1", "2"]
        sites.write_h5ad(self.tmp / "placed.h5ad")
        genome = list("A" * 1600)
        genome[1391:1400] = "TTATATGGG"  # before the site at 1401
        genome[1291:1300] = "TTATACGGG"  # 1 substitution, before the site at 1301
        (self.tmp / "genome.fa").write_text(f">1\n{''.join(genome)}\n")
        args = [self.tmp / "placed.h5ad", self.tmp / "genome.fa", self.tmp / "priming.tsv"]
        options = ["--utr-end", "five_prime", "--tso", "TTTCTTATATGGG", "-e", "0"]
        with self.assertLogs("utrcalling", level="INFO") as logs:
            self._run("priming", *args, *options)
        table = pd.read_csv(self.tmp / "priming.tsv", sep="\t", index_col="site")
        self.assertListEqual(table.tso_edit_distance.tolist()[:2], [0, 1])
        self.assertListEqual(table.strand_invasion.tolist()[:2], [True, False])
        self.assertTrue(pd.isna(table.strand_invasion.iloc[2]))  # chromosome 2: not checked
        # 1 of the 2 sites checked, 7 of their 15 molecules.
        self.assertIn("Flagged for strand invasion: 50.0% of the sites, 46.7% of", logs.output[-2])
        self.assertIn("Not checked: 1 sites on chromosomes that the genome lacks", logs.output[-1])

    def test_peaks_needs_raw_sizes(self):
        from utrcalling.commands.qc.peaks import peaks
        from utrcalling.core import provenance

        sites = ad.read_h5ad(self.tmp / "sites.h5ad")
        with mock.patch.object(sys, "argv", ["utrcalling", "run"]):
            provenance.record(sites, matrix="peaks")
        sites.write_h5ad(self.tmp / "peaks.h5ad")
        with self.assertRaisesRegex(
            ValueError, "holds peaks: give the raw sizes that run -r writes"
        ):
            peaks(str(self.tmp / "peaks.h5ad"), str(self.tmp / "out.tsv"))
        # Matrices without a record are taken for raw sizes.
        peaks(str(self.tmp / "sites.h5ad"), str(self.tmp / "out.tsv"), bandwidth=12, cores=1)
        table = pd.read_csv(self.tmp / "out.tsv", sep="\t", index_col="site")
        self.assertEqual(table.molecules.sum(), 24)


class TestSiteSequencesCommand(unittest.TestCase):
    """`tools site-sequences` writes a table or FASTA, by the output's ending."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        # Two 5' sites of UTR A on chromosome 1 (1001-1500, + strand), at 1401
        # and 1301, and one of UTR B on chromosome 2, which the genome lacks.
        var = pd.DataFrame(
            {
                "utr_name": ["A", "A", "B"],
                "utr_size": [100, 200, 50],
                "gene_name": ["G", "G", "H"],
                "chrom": ["1", "1", "2"],
                "start": 1001,
                "end": 1500,
                "strand": "+",
            },
            index=["G_1-100", "G_2-200", "H_1-50"],
        )
        counts = np.array([[4, 1, 3], [2, 2, 0]], dtype=np.int32)
        ad.AnnData(X=counts, var=var).write_h5ad(self.tmp / "sites.h5ad")
        genome = list("A" * 1600)
        genome[1398:1402] = "GCAA"  # 1399-1402: C at -1 and A at +1 of the site at 1401
        genome[1298:1302] = "TTTG"  # 1299-1302: T at -1 and +1 of the site at 1301
        self.genome = "".join(genome)
        (self.tmp / "genome.fa").write_text(f">chr1\n{self.genome}\n")

    def _run(self, out, *options):
        from utrcalling import runtime

        args = [self.tmp / "sites.h5ad", self.tmp / "genome.fa", self.tmp / out]
        argv = ["utrcalling", "tools", "site-sequences", *map(str, args), *options]
        with (
            mock.patch.object(sys, "argv", argv),
            self.assertLogs("utrcalling", level="INFO") as logs,
        ):
            runtime.main()
        return logs.output

    def test_a_table(self):
        logs = self._run(
            "tss.tsv", "--utr-end", "five_prime", "--upstream", "2", "--downstream", "2"
        )
        table = pd.read_csv(self.tmp / "tss.tsv", sep="\t", index_col="site")
        self.assertListEqual(table.position.tolist(), [1401, 1301, 1451])
        self.assertListEqual(table.upstream.tolist()[:2], ["GC", "TT"])
        self.assertListEqual(table.downstream.tolist()[:2], ["AA", "TG"])
        self.assertTrue(pd.isna(table.upstream.iloc[2]))
        self.assertIn("Wrote the sequences around 2 sites", logs[-2])
        self.assertIn("No sequence for 1 sites on chromosomes that the genome lacks", logs[-1])

    def test_fasta_for_motif_tools(self):
        self._run("tss.fa", "--utr-end", "five_prime", "--upstream", "2", "--downstream", "2")
        self.assertEqual(
            (self.tmp / "tss.fa").read_text(),
            ">G_1-100 1:1401(+) upstream=2 downstream=2\nGCAA\n"
            ">G_2-200 1:1301(+) upstream=2 downstream=2\nTTTG\n",
        )

    def test_the_utr_each_site_makes(self):
        # From each start site to the UTR's end, 1500.
        self._run("utrs.fa", "--utr-end", "five_prime", "--upstream", "0", "--downstream", "utr")
        self.assertEqual(
            (self.tmp / "utrs.fa").read_text(),
            f">G_1-100 1:1401(+) upstream=0 downstream=100\n{self.genome[1400:1500]}\n"
            f">G_2-200 1:1301(+) upstream=0 downstream=200\n{self.genome[1300:1500]}\n",
        )
        self.assertTrue(self.genome[1300:1500].startswith("TGAAA"))

    def test_sites_without_a_sequence_are_left_out_of_fasta(self):
        sites = ad.read_h5ad(self.tmp / "sites.h5ad")
        sites.var["utr_size"] = [100, 0, 50]  # G_2 at 1501, just past the UTR's end
        sites.write_h5ad(self.tmp / "sites.h5ad")
        logs = self._run(
            "utrs.fa", "--utr-end", "five_prime", "--upstream", "0", "--downstream", "utr"
        )
        self.assertEqual(
            (self.tmp / "utrs.fa").read_text(),
            f">G_1-100 1:1401(+) upstream=0 downstream=100\n{self.genome[1400:1500]}\n",
        )
        self.assertIn("Left out 1 sites with no sequence: at the end of their UTR", logs[0])
        self.assertIn("Wrote the sequences around 1 sites", logs[1])


class TestFilterUtrsCommand(unittest.TestCase):
    def test_refuses_matrices_without_counts(self):
        from utrcalling.commands.process.filter_utrs import filter_utrs
        from utrcalling.core import provenance

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        var = pd.DataFrame({"utr_name": ["A"], "utr_size": [10]}, index=["A_1-10"])
        fractions = ad.AnnData(X=np.ones((2, 1)), var=var)
        with mock.patch.object(sys, "argv", ["utrcalling", "tools"]):
            provenance.record(fractions, matrix="fractions")
        fractions.write_h5ad(tmp / "fractions.h5ad")
        with self.assertRaisesRegex(ValueError, "holds fractions"):
            filter_utrs(str(tmp / "fractions.h5ad"), str(tmp / "out.h5ad"), minimum_molecules=1)


class TestSiteUsageCommands(unittest.TestCase):
    """`process pseudobulk`, `tools length-index` and `stats site-usage`, from the command line."""

    @classmethod
    def setUpClass(cls):
        from utrcalling.tests.test_stats import simulate

        cls.tmp = Path(tempfile.mkdtemp())
        cells = simulate.site_counts(n_units=240, n_utrs=4, changing=1, strength=3)
        order = np.argsort(cells.obs["pseudotime"].to_numpy())
        graph = np.zeros((240, 240))
        graph[order[:-1], order[1:]] = graph[order[1:], order[:-1]] = 1
        cells.obsp["connectivities"] = scipy.sparse.csr_matrix(graph)
        with mock.patch.object(sys, "argv", ["utrcalling", "call-peaks"]):
            from utrcalling.core import provenance

            provenance.record(cells, matrix="peaks")
        cells.write_h5ad(cls.tmp / "cells.h5ad")
        cls.cells = cells

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def utrcalling(self, *args):
        from utrcalling import runtime

        with mock.patch.object(sys, "argv", ["utrcalling", *map(str, args)]):
            runtime.main()

    def test_pseudobulk(self):
        from utrcalling.core import provenance

        out = self.tmp / "units.h5ad"
        self.utrcalling(
            "process",
            "pseudobulk",
            self.tmp / "cells.h5ad",
            out,
            "--by",
            "sample",
            "--bins",
            "pseudotime:2",
            "--min-cells",
            "5",
        )
        units = ad.read_h5ad(out)
        self.assertEqual(units.n_obs, 8)
        self.assertEqual(int(units.obs["n_cells"].sum()), 240)
        self.assertEqual(int(units.X.sum()), int(self.cells.X.sum()))
        record = provenance.recorded(units)
        self.assertEqual(record["matrix"], "peaks")
        self.assertEqual(list(record["pseudobulk_by"]), ["sample"])
        self.assertEqual(list(record["pseudobulk_bins"]), ["pseudotime:2"])
        self.assertEqual(record["pseudobulk_min_cells"], 5)
        self.assertIn("process pseudobulk", record["commands"][-1])
        self.utrcalling(
            "process",
            "pseudobulk",
            self.tmp / "cells.h5ad",
            self.tmp / "samples.h5ad",
            "--by",
            "sample",
        )
        self.assertNotIn(
            "pseudobulk_bins", provenance.recorded(ad.read_h5ad(self.tmp / "samples.h5ad"))
        )

    def test_length_index(self):
        from utrcalling.core import provenance

        self.utrcalling("tools", "length-index", self.tmp / "cells.h5ad", self.tmp / "index.h5ad")
        index = ad.read_h5ad(self.tmp / "index.h5ad")
        self.assertEqual(index.shape, (240, 4))
        self.assertIn("entropy", index.layers)
        record = provenance.recorded(index)
        self.assertEqual(record["matrix"], "length_index")
        self.assertNotIn("smoothing", record)
        self.utrcalling(
            "tools",
            "length-index",
            self.tmp / "cells.h5ad",
            self.tmp / "smooth.h5ad",
            "--smooth-graph",
            "connectivities",
            "--smooth-rounds",
            "3",
        )
        smooth = ad.read_h5ad(self.tmp / "smooth.h5ad")
        self.assertEqual(provenance.recorded(smooth)["smoothing"], "connectivities x 3")
        # Averaging over neighbours narrows the spread of single cells' indices.
        self.assertLess(float(np.nanvar(smooth.X)), float(np.nanvar(index.X)))
        code, message = _cli_error(
            "tools", "length-index", self.tmp / "index.h5ad", self.tmp / "again.h5ad"
        )
        self.assertEqual(code, 2)
        self.assertIn("This matrix holds length index: give a count matrix", message)
        self.assertNotIn("Traceback", message)

    def test_site_usage_writes_the_utrs_the_sites_and_the_settings(self):
        out = self.tmp / "pseudotime.tsv"
        self.utrcalling(
            "stats",
            "site-usage",
            self.tmp / "cells.h5ad",
            out,
            "--full",
            "~ C(batch) + bs(pseudotime, df=3)",
            "--reduced",
            "~ C(batch)",
            "--replicates",
            "sample",
            "--permute",
            "--permutations",
            "9",
            "19",
            "--cores",
            "1",
        )
        genes = pd.read_csv(out, sep="\t", index_col=0)
        self.assertListEqual(list(genes.index), ["UTR0", "UTR1", "UTR2", "UTR3"])
        self.assertLess(genes.loc["UTR0", "p_value"], 1e-6)
        self.assertAlmostEqual(genes.loc["UTR0", "permutation_p_value"], 1 / 20)
        sites = pd.read_csv(self.tmp / "pseudotime_sites.tsv", sep="\t", index_col=0)
        self.assertEqual(len(sites), self.cells.n_vars)
        settings = json.loads((self.tmp / "pseudotime_settings.json").read_text())
        self.assertEqual(settings["input"], str(self.tmp / "cells.h5ad"))
        self.assertIn("stats site-usage", settings["command"])
        self.assertEqual(settings["permutation"]["stages"], [9, 19])


class TestPytestFailsOnUtrcallingDeprecations(unittest.TestCase):
    """The pytest config turns deprecations raised from utrcalling code into failures.

    They flag behaviour that changes in upcoming dependency releases (e.g. pandas 3).
    pandas and anndata attribute these warnings to the calling module, so warnings
    from inside other packages must not fail the run.
    """

    PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"

    def _pytest_exit_code(self, module):
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "test_probe.py"
            probe.write_text(
                "import warnings\n\n\n"
                "def test_probe():\n"
                f"    warnings.warn_explicit('deprecated', FutureWarning, 'caller.py', 1, module={module!r})\n"
            )
            command = [sys.executable, "-m", "pytest", "-c", str(self.PYPROJECT)]
            command += ["--rootdir", tmp, "-p", "no:cacheprovider", "-q", str(probe)]
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=120,
            )
        return result.returncode

    def test_deprecation_in_utrcalling_code_fails(self):
        self.assertEqual(self._pytest_exit_code("utrcalling.core.caller"), 1)

    def test_deprecation_in_other_packages_does_not_fail(self):
        self.assertEqual(self._pytest_exit_code("anndata._core.caller"), 0)


if __name__ == "__main__":
    unittest.main(exit=False, verbosity=2)
