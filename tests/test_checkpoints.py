"""Check model selection and loading without downloading data or weights."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from models import checkpoints
from models.checkpoints import EMBEDDER, REVISIONS, SHA256, SUMMARIZER, checkpoint
from models.summarizer import SummarizationModel
from models.topics import TopicModel
from run import load_config


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        download = patch.object(checkpoints, "snapshot_download", return_value=str(self.root))
        self.download = download.start()
        self.addCleanup(download.stop)

    def make_snapshot(self, name):
        expected = {}
        for filename in SHA256[name]:
            file = self.root / filename
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(filename.encode())
            expected[filename] = hashlib.sha256(file.read_bytes()).hexdigest()
        fake_hashes = patch.dict(SHA256, {name: expected})
        fake_hashes.start()
        self.addCleanup(fake_hashes.stop)

    def test_bundled_configs_allow_only_the_declared_roles(self):
        for config in ("default", "quick"):
            model = load_config(Path(__file__).parents[1] / "configs" / f"{config}.yaml")["model"]
            self.assertEqual(model["summarization_model"], SUMMARIZER)
            self.assertEqual(model["embedding_model"], EMBEDDER)
        with self.assertRaises(ValueError):
            TopicModel("unknown/encoder", n_clusters=2, random_state=0)
        with self.assertRaises(ValueError):
            SummarizationModel(EMBEDDER)
        self.download.assert_not_called()

    def test_missing_extra_or_changed_files_block_loading(self):
        self.make_snapshot(EMBEDDER)
        with patch("models.topics.SentenceTransformer") as load:
            for filename in ["weights.bin", "weights.pt", "weights.pth", "model.pkl", "layer.py"]:
                extra = self.root / filename
                extra.touch()
                with self.assertRaises(ValueError):
                    TopicModel(EMBEDDER, 2, 0)
                extra.unlink()
            (self.root / "modules.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "verification failed"):
                TopicModel(EMBEDDER, 2, 0)
            (self.root / "model.safetensors").unlink()
            with self.assertRaisesRegex(ValueError, "incomplete"):
                checkpoint(EMBEDDER, EMBEDDER)
            load.assert_not_called()

    def test_summarizer_uses_local_verified_files_only(self):
        self.make_snapshot(SUMMARIZER)
        with patch("models.summarizer.AutoTokenizer.from_pretrained") as tokenizer, \
             patch("models.summarizer.AutoModelForSeq2SeqLM.from_pretrained") as load:
            SummarizationModel(SUMMARIZER)
        self.assertEqual(self.download.call_args.kwargs["revision"], REVISIONS[SUMMARIZER])
        self.assertEqual(set(self.download.call_args.kwargs["allow_patterns"]), set(SHA256[SUMMARIZER]))
        for loader in (tokenizer, load):
            self.assertEqual(loader.call_args.args, (str(self.root),))
            self.assertTrue(loader.call_args.kwargs["local_files_only"])
            self.assertIs(loader.call_args.kwargs["trust_remote_code"], False)
        self.assertTrue(load.call_args.kwargs["use_safetensors"])

    def test_embedding_uses_local_verified_files_only(self):
        self.make_snapshot(EMBEDDER)
        with patch("models.topics.SentenceTransformer") as load:
            TopicModel(EMBEDDER, 2, 0)
        self.assertEqual(self.download.call_args.kwargs["revision"], REVISIONS[EMBEDDER])
        self.assertEqual(load.call_args.args, (str(self.root),))
        self.assertTrue(load.call_args.kwargs["local_files_only"])
        self.assertIs(load.call_args.kwargs["trust_remote_code"], False)
        self.assertTrue(load.call_args.kwargs["model_kwargs"]["use_safetensors"])
