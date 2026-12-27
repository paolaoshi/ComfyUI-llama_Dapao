"""Offline GGUF routing checks. No inference or downloaded weights required."""
import importlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

root = Path(__file__).resolve().parents[1]
pkg = types.ModuleType("qwen4_checks")
pkg.__path__ = [str(root)]
sys.modules[pkg.__name__] = pkg
sys.modules.setdefault("folder_paths", types.ModuleType("folder_paths"))
q = importlib.import_module("qwen4_checks.qwen4")


class Qwen4Tests(unittest.TestCase):
    def test_single_file_and_split_choices(self):
        names = ["a/old-llm.gguf", "b/qwen4-00001-of-00002.gguf",
                 "b/qwen4-00002-of-00002.gguf", "b/mmproj-qwen4.gguf",
                 "b/mtp-qwen4.gguf", "b/ple-qwen4.gguf", "b/imatrix.gguf"]
        models, projections = q.model_choices(names, "无")
        self.assertEqual(models, names[:2])
        self.assertEqual(projections, ["无", names[3], q.AUTO])

    def test_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = [str(Path(tmp) / f"Qwen4-{i:05d}-of-00002.gguf") for i in (1, 2)]
            Path(files[0]).write_bytes(b"first")
            with self.assertRaisesRegex(ValueError, "00002-of"):
                q.shards(files[0])
            Path(files[1]).write_bytes(b"second")
            self.assertEqual(q.shards(files[0]), files)
            with self.assertRaisesRegex(ValueError, "起始文件"):
                q.shards(files[1])

    def test_effort(self):
        for label, effort in (("关闭", "off"), ("低", "low"), ("高", "high"), ("极高", "xhigh")):
            self.assertEqual(q.effort(label, True), effort)
            self.assertEqual(q.effort(effort, True), effort)
            self.assertEqual(q.effort(label, False), "off")
        with self.assertRaises(ValueError):
            q.effort("medium", True)

    def test_final_answer(self):
        for value in ("<think>draft</think>\n结果", "draft</think> 结果 "):
            self.assertEqual(q.final_answer(value), "结果")
        for value in (None, "unfinished", "incomplete</think>\n"):
            with self.assertRaisesRegex(ValueError, "最终回答"):
                q.final_answer(value)

    def test_input_routing(self):
        self.assertEqual(q.resolve("Qwen3.8-27B-Q4.gguf", "Qwen3.8", "None"), ("Qwen3.8", "None"))
        self.assertEqual(q.resolve("Qwen4-35B.gguf", "None", "无"), ("Qwen4", "无"))
        with self.assertRaisesRegex(ValueError, "mmproj"):
            q.resolve("Qwen4-35B.gguf", "Qwen4", "无", images=True)
        with self.assertRaisesRegex(ValueError, "仅适用"):
            q.resolve("Qwen3.8-27B.gguf", "Qwen3.8", q.AUTO)
        self.assertEqual(q.resolve("Qwen4.gguf", "None", "my-projector.gguf")[1], "my-projector.gguf")

    def test_auto_pair(self):
        main = "a/Qwen4-35B.gguf"
        proj = "a/mmproj-Qwen4-F16.gguf"
        files = [main, "a/mmproj-Qwen3.8.gguf", proj, "b/mmproj-Qwen4.gguf"]
        with patch.object(q.folder_paths, "get_filename_list", create=True, return_value=files), \
             patch.object(q, "_path", side_effect=lambda x: x), \
             patch.object(q, "_name", side_effect=lambda x: "paired" if x in (main, proj) else "other"):
            self.assertEqual(q.resolve(main, "Qwen4", q.AUTO)[1], proj)
            files.remove(proj)
            with self.assertRaisesRegex(ValueError, "没有找到"):
                q.resolve(main, "Qwen4", q.AUTO)
            files.extend(["a/mmproj-Qwen4-1.gguf", "a/mmproj-Qwen4-2.gguf"])
            with self.assertRaisesRegex(ValueError, "多个"):
                q.resolve(main, "Qwen4", q.AUTO)

    def test_validation(self):
        info = {"main": {"architecture": "qwen4exp", "dimension": 2048},
                "old": {"architecture": "qwen35", "dimension": 2048},
                "proj": {"architecture": "clip", "dimension": 2048},
                "wrong": {"architecture": "clip", "dimension": 4096}}
        with patch.object(q, "get_gguf_model_info", side_effect=info.get), \
             patch.object(q, "_name", return_value="qwen4"):
            q.validate("main", "proj")
            q.validate("main", None)
            with self.assertRaisesRegex(ValueError, "维度"):
                q.validate("main", "wrong")
            with self.assertRaisesRegex(ValueError, "架构"):
                q.validate("old", "proj")
            with patch.object(q, "_name", return_value="Qwen3.5 4B".lower()):
                with self.assertRaisesRegex(ValueError, "旧版"):
                    q.validate("main", "proj")


if __name__ == "__main__":
    unittest.main()
