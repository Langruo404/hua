import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from corpus.prepare import build
from examples.expand_vocab import tiny
from hua import Hua
from hua.expansion import Expansion
from hua.training import batch_loss, evaluate, select, step
from hua.vocabulary import Vocabulary


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_tokens(self):
        m = tiny()
        self.assertEqual(m.vocab.encode("~＊ \n"), [0, 1, 2, 4])
        for s in ("", "甲" * 129, "外"):
            with self.assertRaises(ValueError):
                m.next_probs(s)
        with self.assertRaises(ValueError):
            Vocabulary(list("~＊甲甲"))
        with self.assertRaises(ValueError):
            m.generate("~")
        with self.assertRaises(ValueError):
            m.generate(temperature=0)
        self.assertEqual(m.continuation(max_new_tokens=0), ("", False))
        self.assertAlmostEqual(m.next_probs("甲" * 128).sum().item(), 1, places=5)

    def test_pointer(self):
        m = tiny()
        for x in m.weights.values():
            x.zero_()
        # Eight word logits plus three equally likely pointer locations.
        p = m.next_probs("~甲甲")
        torch.testing.assert_close(p, torch.tensor([2, 1, 1, 1, 1, 3, 1, 1]) / 11)
        m.weights["bias"][:, 1] = 200
        with self.assertRaises(ValueError):
            m.continuation()
        m.weights["bias"][:, 1] = 100
        m.weights["bias"][:, 0] = 80
        self.assertEqual(m.continuation(), ("", True))
        m.weights["bias"][:, 5] = 90
        self.assertEqual(m.continuation("甲" * 127), ("甲", False))

    def test_padding_weights(self):
        m = tiny()
        texts = ["甲", "乙" * 36]
        loss, n, y = batch_loss(m.weights, m.vocab, texts)
        self.assertEqual(len(y), 39)
        weights = torch.ones(39)
        weights[:2] *= 3
        weights[y == 0] *= 2.25
        torch.testing.assert_close(loss, n @ weights / weights.sum())
        torch.testing.assert_close(n, batch_loss(m.weights, m.vocab, texts, pad=6)[1])
        torch.testing.assert_close(
            n, torch.cat([batch_loss(m.weights, m.vocab, [s])[1] for s in texts])
        )

    def test_update(self):
        m = tiny()
        e = Expansion(m, "丁戊")
        self.assertEqual(e.vocab.tokens[:8], m.vocab.tokens)
        self.assertTrue((e.new["bias"] == -4).all())
        torch.testing.assert_close(
            e.new["descriptors"][:, 0], m.weights["descriptors"].mean(1)
        )
        opt = e.optimizer()
        for epoch in (1, 2):
            if epoch == 2:
                e.unfreeze(opt)
            _, norm = step(e, opt, ["甲乙丁戊甲", "乙丙丁" * 14])
            self.assertGreater(norm, 0)
            grads = [p.grad for g in opt.param_groups for p in g["params"]]
            self.assertLessEqual(
                torch.cat([g.flatten() for g in grads]).norm().item(), 1.00001
            )
            self.assertGreater(e.new["input.word"].grad.norm(), 0)
            for k, v in e.old.items():
                if epoch == 1 or k.startswith(("descriptors", "bias", "position")):
                    self.assertTrue(torch.equal(v, m.weights[k]))
        self.assertFalse(torch.equal(e.old["input.word"], m.weights["input.word"]))
        self.assertIsNone(e.new["descriptors"].grad)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            save_file(e.merged(), root / "model.safetensors")
            (root / "vocab.json").write_text(json.dumps(e.vocab.tokens))
            restored = Hua.from_pretrained(root)
            self.assertTrue(
                torch.equal(
                    restored.next_probs("~丁"),
                    Hua(e.merged(), e.vocab).next_probs("~丁"),
                )
            )
            (root / "vocab.json").write_text(json.dumps(m.vocab.tokens))
            with self.assertRaises(ValueError):
                Hua.from_pretrained(root)

    def test_selection(self):
        m = tiny()
        val = evaluate(m.weights, m.vocab, ["  ", "甲乙丙"], 5, 7, batch_size=1)
        self.assertEqual(
            [val[k]["n"] for k in ("all", "old_poem", "s4", "s5")], [7, 3, 2, 1]
        )
        history = {3: val, 2: val}
        base = {k: {"n": 1, "nll": 100} for k in ("s4", "s5")}
        self.assertIsNone(select(history, val, 100))
        self.assertIsNone(select(history, base, 0))
        self.assertEqual(select(history, base, 100), 2)

    def test_corpus(self):
        rows = [
            {"split": "train", "text": "甲乙甲"},
            {"split": "val", "text": "丙丙乙"},
        ]
        vocab = list("~＊甲乙丙")
        stats = build(rows, vocab, 3)
        self.assertEqual(stats["乙"]["count"], 1)
        self.assertEqual(stats["丙"]["count"], 0)
        with self.assertRaises(ValueError):
            build(rows + rows, vocab, 3)
