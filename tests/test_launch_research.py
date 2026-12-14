"""Offline launch-contract checks: no SSH connection or model updates."""
import contextlib
import io
import shlex
import sys
import unittest
from unittest.mock import patch

from scripts import launch_research as launcher


class LaunchTests(unittest.TestCase):
    def test_upload_failure_cannot_trigger_ssh(self):
        with patch.object(launcher.subprocess, "run") as run:
            run.return_value.returncode = 255
            with self.assertRaisesRegex(SystemExit, "KS_UPLOAD_FAILED"):
                launcher.launch("a" * 40, b"archive")
            run.assert_called_once()
            self.assertEqual(run.call_args.args[0][0], "scp")

    def test_ssh_failure_does_not_print_remote_command(self):
        with patch.object(launcher.subprocess, "run") as run:
            run.side_effect = [launcher.subprocess.CompletedProcess([], n) for n in (0, 255)]
            with self.assertRaises(SystemExit) as exc:
                launcher.launch("a" * 40, b"archive")
            self.assertIn("KS_NOT_VERIFIED", str(exc.exception))
            self.assertNotIn("KS_RUNNING", str(exc.exception))
            for call in run.call_args_list:
                self.assertNotIn("input", call.kwargs)
                self.assertNotIn("stdin", call.kwargs)
                self.assertNotIn("SSH_ASKPASS", call.kwargs["env"])
                self.assertEqual(call.kwargs["env"]["SSH_ASKPASS_REQUIRE"], "never")

    def verify(self, log, alive=True):
        command = launcher.remote_command("a" * 40, "/tmp/frozen.tar")
        script = shlex.split(command.split("/opt/conda/bin/python -u -c ", 1)[1])[0]
        output = io.StringIO()
        with (patch.object(sys, "argv", ["-c", "123"]), patch("time.sleep"),
              patch("pathlib.Path.is_file", return_value=True),
              patch("pathlib.Path.read_text", return_value=log),
              patch("os.kill", side_effect=None if alive else ProcessLookupError),
              contextlib.redirect_stdout(output), self.assertRaises(SystemExit) as exc):
            exec(script, {})
        return exc.exception.code, output.getvalue()

    def test_only_probe_and_progress_confirm_training(self):
        self.assertEqual(self.verify("Submitted PID $!")[0], 2)
        self.assertEqual(self.verify("step 1000/1280000 loss=0.08")[0], 2)
        progress = "probe: 0.342 ms/update\nstep 1000/1280000 loss=0.08"
        code, text = self.verify(progress)
        self.assertEqual(code, 0)
        self.assertIn("KS_RUNNING: PID=123 step=1000/1280000", text)
        self.assertEqual(self.verify(progress, alive=False)[0], 1)
        self.assertEqual(self.verify("First wave complete", alive=False)[0], 0)
