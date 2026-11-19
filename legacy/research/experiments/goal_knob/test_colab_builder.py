"""Regression check: kernel revisions must resolve in the Hub's kernel namespace."""
import ast
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import build_colab

try:
    from huggingface_hub import HfApi
except ImportError:
    HfApi = None


@unittest.skipUnless(HfApi is not None and hasattr(HfApi, "kernel_info"), "Requires the notebook's modern Hub client")
class KernelLookupTests(unittest.TestCase):
    def test_settings_dispatches_to_kernel_repository(self):
        node = next(n for n in ast.walk(ast.parse(build_colab.SETTINGS))
                    if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "kernel_rev" for t in n.targets))
        namespace = {"HfApi": HfApi}
        with patch.object(HfApi, "kernel_info", return_value=SimpleNamespace(sha="kernel-commit")) as call, \
             patch.object(HfApi, "model_info", side_effect=AssertionError("Kernel lookup used model namespace")):
            exec(compile(ast.Module(body=[node], type_ignores=[]), "kernel-settings", "exec"), namespace)
        self.assertEqual(namespace["kernel_rev"], "kernel-commit")
        self.assertEqual(call.call_args.args[0], "kernels-community/flash-attn2")
        self.assertEqual(call.call_args.kwargs["revision"], "v3")


if __name__ == "__main__":
    unittest.main()
