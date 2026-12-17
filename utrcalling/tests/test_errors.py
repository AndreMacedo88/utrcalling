"""The kinds of errors that users can fix, and the helpers that write their messages alike."""

import pickle
import unittest

from utrcalling.core import errors

KINDS = {
    errors.SettingsError: ValueError,
    errors.InputError: ValueError,
    errors.MissingFileError: FileNotFoundError,
    errors.ToolError: RuntimeError,
}


class TestKinds(unittest.TestCase):
    def test_each_kind_is_a_user_error_and_the_builtin_error_callers_catch(self):
        for kind, builtin in KINDS.items():
            with self.subTest(kind=kind.__name__):
                error = kind("what is wrong: what to do.")
                self.assertIsInstance(error, errors.UtrcallingError)
                self.assertIsInstance(error, builtin)
                self.assertEqual(str(error), "what is wrong: what to do.")
        self.assertIsInstance(errors.MissingFileError("x"), errors.InputError)

    def test_they_come_back_whole_from_worker_processes(self):
        # joblib's workers pickle the errors they raise for the main process.
        for kind in KINDS:
            with self.subTest(kind=kind.__name__):
                copy = pickle.loads(pickle.dumps(kind("what is wrong.")))
                self.assertIs(type(copy), kind)
                self.assertEqual(str(copy), "what is wrong.")


class TestListed(unittest.TestCase):
    def test_short_lists_are_whole(self):
        self.assertEqual(errors.listed(["1", "2", "3"]), "1, 2, 3")
        self.assertEqual(errors.listed([1]), "1")

    def test_long_lists_say_how_many_more(self):
        self.assertEqual(errors.listed(map(str, range(1, 23))), "1, 2, 3 and 19 more")
        self.assertEqual(errors.listed("abcde", shown=4), "a, b, c, d and 1 more")

    def test_an_empty_list_is_none(self):
        self.assertEqual(errors.listed([]), "none")


class TestMissingColumns(unittest.TestCase):
    def test_names_the_missing_columns_and_those_there_are(self):
        error = errors.missing_columns(["donor"], ["sample", "batch"])
        self.assertIsInstance(error, errors.InputError)
        self.assertEqual(
            str(error),
            "The cell annotations (.obs) of the matrix have no column donor: they have "
            "sample, batch.",
        )

    def test_several_columns_and_long_lists(self):
        error = errors.missing_columns(["a", "b"], [f"c{i}" for i in range(25)])
        self.assertEqual(
            str(error),
            "The cell annotations (.obs) of the matrix have no columns a, b: they have "
            + ", ".join(f"c{i}" for i in range(20))
            + " and 5 more.",
        )


class TestCounted(unittest.TestCase):
    def test_singular_and_plural(self):
        self.assertEqual(errors.counted(1, "BAM file"), "1 BAM file")
        self.assertEqual(errors.counted(0, "BAM file"), "0 BAM files")
        self.assertEqual(errors.counted(2, "batch", "batches"), "2 batches")
        self.assertEqual(errors.counted(1, "batch", "batches"), "1 batch")


if __name__ == "__main__":
    unittest.main()
