import copy
from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts import hangar as h


class HangarTests(unittest.TestCase):
    def setUp(self):
        self.profile = h.load_profile("qwen4-3090")
        self.suite = h.load_suite("baseline")
        self.rows = [
            dict(n_prompt=p, n_gen=g, n_depth=0, samples_ts=[11, 12, 16, 10, 20],
                 model_filename="/private/dir/foo.gguf", build_commit="example")
            for p, g in [(512, 0), (4096, 0), (0, 128)]
        ]

    def test_share_inference_settings(self):
        server = h.command(self.profile, "example model.gguf")
        bench = h.command(self.profile, "example model.gguf", self.suite)
        self.assertEqual(server[1:server.index("--host")], bench[1:bench.index("-p")])
        self.assertEqual(server[server.index("--host") + 1], "127.0.0.1")
        self.assertEqual(bench[2], "example model.gguf")
        self.assertNotIn("-c", bench)
        self.assertIn("512,4096", bench)

    def test_context_grid(self):
        suite = h.load_suite("context")
        rows = [dict(row, n_depth=d) for d in suite["depths"]
                for row in self.rows if row["n_prompt"] != 4096]
        h.validate_rows(rows, suite)
        with self.assertRaises(ValueError):
            h.validate_rows(rows[:-1], suite)

    def test_invalid_runs(self):
        for rows in ([], self.rows + self.rows, self.rows[:-1]):
            with self.assertRaises(ValueError):
                h.validate_rows(rows, self.suite)
        for samples in ([1], [1, 2, 0, 4, 5], [float("nan")] * 5):
            rows = copy.deepcopy(self.rows)
            rows[0]["samples_ts"] = samples
            with self.assertRaises(ValueError):
                h.validate_rows(rows, self.suite)

    def test_missing_weights(self):
        with patch.dict(h.os.environ, {}, clear=True), redirect_stderr(io.StringIO()), \
                patch("sys.argv", ["hangar", "serve", "qwen4-3090"]), \
                self.assertRaises(SystemExit) as exc:
            h.main()
        self.assertEqual(exc.exception.code, 2)

    def test_run_and_report(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(h, "ROOT", Path(tmp)), \
                patch.object(h, "RUNS", Path(tmp) / "runs"), \
                patch.object(subprocess, "run") as run, redirect_stderr(io.StringIO()), \
                redirect_stdout(io.StringIO()) as output:
            weights = Path("/private/dir/foo.gguf")
            args = h.command(self.profile, weights, self.suite)
            run.return_value.stdout = json.dumps(self.rows)
            h.benchmark(self.profile, weights, "baseline", self.suite, args)
            run.assert_called_once_with(args, check=True, stdout=subprocess.PIPE, text=True)
            saved, = h.RUNS.glob("*.json")
            self.assertNotIn("/private/dir", saved.read_text())
            record = json.loads(saved.read_text())
            self.assertEqual(record["profile"], self.profile)
            self.assertIn("12.00 | 10.00–20.00", output.getvalue())
            with redirect_stdout(io.StringIO()) as replay:
                h.report([record])
            self.assertEqual(output.getvalue(), replay.getvalue())

    def test_bad_profile_id(self):
        with self.assertRaises(ValueError):
            h.load_profile("../other")


if __name__ == "__main__":
    unittest.main()
