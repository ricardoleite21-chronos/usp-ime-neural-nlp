"""Testes determinísticos dos componentes locais."""

import unittest

import numpy as np

from pln_pt.experiments import (
    CORPUS,
    bigram_probability,
    cbow_examples,
    cooccurrence,
    gradient_trace,
    neighbors,
    ppmi,
    rnn_forward,
    softmax,
    tokenize,
    train_cbow,
    train_mlp,
    vocabulary,
)
from pln_pt.sequence_models import make_sequence_data, sentiment_dataset


class TestExperiments(unittest.TestCase):
    def test_tokenize(self):
        self.assertEqual(tokenize("AÇÃO, ciência! 2025"), ["ação", "ciência"])

    def test_bigram_distribution(self):
        probs = [bigram_probability(CORPUS, "gato", word) for word in vocabulary(CORPUS)]
        self.assertAlmostEqual(sum(probs), 1.0)

    def test_bigram_unknown(self):
        with self.assertRaises(ValueError):
            bigram_probability(CORPUS, "gato", "desconhecida")

    def test_cooccurrence(self):
        vocab, matrix = cooccurrence(("gato cão gato",), window=1)
        self.assertEqual(matrix[vocab["cão"], vocab["gato"]], 2)
        np.testing.assert_array_equal(matrix, matrix.T)

    def test_no_cross_sentence_context(self):
        _, matrix = cooccurrence(("gato", "cão"), window=2)
        self.assertEqual(matrix.sum(), 0)

    def test_ppmi(self):
        values = ppmi(np.array([[0, 2], [2, 0]]))
        self.assertTrue(np.isfinite(values).all())
        self.assertTrue((values >= 0).all())
        np.testing.assert_array_equal(ppmi(np.zeros((2, 2))), np.zeros((2, 2)))

    def test_neighbors(self):
        vocab, matrix = cooccurrence(CORPUS)
        ranked = neighbors(vocab, ppmi(matrix), "gato")
        self.assertEqual(len(ranked), 3)
        self.assertNotIn("gato", [word for word, _ in ranked])

    def test_cbow_examples(self):
        vocab = vocabulary(("a b c",))
        self.assertEqual(cbow_examples(("a b c",), vocab, 1)[1], ([0, 2], 1))

    def test_softmax(self):
        scores = softmax(np.array([1000, 1001, 1002]))
        self.assertTrue(np.isfinite(scores).all())
        self.assertAlmostEqual(scores.sum(), 1.0)

    def test_cbow_training(self):
        vocab, vectors, losses = train_cbow(epochs=12)
        self.assertEqual(vectors.shape, (len(vocab), 12))
        self.assertTrue(np.isfinite(losses).all())
        self.assertLess(losses[-1], losses[0])

    def test_gradient_trace(self):
        self.assertLess(gradient_trace(0.8)[-1], 0.8)
        self.assertGreater(gradient_trace(1.2)[-1], 1.2)

    def test_rnn_forward(self):
        states = rnn_forward(np.ones((4, 1)), np.ones((1, 2)), np.eye(2))
        self.assertEqual(states.shape, (4, 2))
        self.assertTrue((np.abs(states) <= 1).all())

    def test_mlp_training(self):
        x, y, predicted, losses = train_mlp()
        self.assertEqual(x.shape, y.shape)
        self.assertEqual(y.shape, predicted.shape)
        self.assertLess(losses[-1], losses[0])
        self.assertTrue(np.isfinite(predicted).all())

    def test_sequence_data(self):
        x, y = make_sequence_data(size=10)
        self.assertEqual(x.shape, (10, 12, 1))
        np.testing.assert_array_equal(x[:, 0, 0], y)

    def test_sentiment_dataset_no_vocab_leakage(self):
        vocab, partitions = sentiment_dataset()
        self.assertNotIn("documentário", vocab)
        self.assertNotIn("seminário", vocab)
        for x, y in partitions:
            self.assertEqual(x.shape[2], len(vocab) + 1)
            self.assertEqual(y.mean(), 0.5)
            self.assertEqual(x.shape[0], len(y))
        self.assertGreater(partitions[2][0][:, :, 0].sum(), 0)


if __name__ == "__main__":
    unittest.main()
