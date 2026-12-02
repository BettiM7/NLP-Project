import unittest
from types import SimpleNamespace
from unittest.mock import patch

from mtq.architecture_hash import architecture_sha256


class ArchitectureHashTests(unittest.TestCase):
    def test_hash_tracks_source_content(self):
        strategy = SimpleNamespace(name="elephant_tools")
        first = architecture_sha256(strategy)
        self.assertEqual(len(first), 64)
        self.assertEqual(first, architecture_sha256(strategy))
        with patch("pathlib.Path.read_bytes", return_value=b"changed source"):
            self.assertNotEqual(first, architecture_sha256(strategy))

    def test_unknown_or_unavailable_source(self):
        self.assertIsNone(architecture_sha256(SimpleNamespace(name="unknown")))
        with patch("pathlib.Path.read_bytes", side_effect=OSError("unavailable")):
            self.assertIsNone(architecture_sha256(SimpleNamespace(name="single_call")))
