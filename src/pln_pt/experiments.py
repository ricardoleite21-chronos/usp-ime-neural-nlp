"""Implementações compactas para estudo, sem dados externos ou serviços pagos."""

import re
from collections import Counter

import numpy as np

CORPUS = (
    "o gato dorme no sofá",
    "o cão dorme no tapete",
    "o gato brinca no jardim",
    "o cão brinca no parque",
    "a menina lê um livro",
    "o menino lê um livro",
    "a menina escreve uma carta",
    "o menino escreve uma carta",
) * 8


def tokenize(text: str) -> list[str]:
    """Baseline simples: minúsculas e palavras Unicode (preserva acentos)."""
    return re.findall(r"[^\W\d_]+", text.casefold(), flags=re.UNICODE)


def vocabulary(corpus: tuple[str, ...]) -> dict[str, int]:
    """Vocabulário ordenado para reproduzir os índices."""
    return {word: i for i, word in enumerate(sorted({w for s in corpus for w in tokenize(s)}))}


def bigram_probability(corpus: tuple[str, ...], previous: str, word: str) -> float:
    """P(palavra | anterior) com suavização de Laplace."""
    vocab = vocabulary(corpus)
    if previous not in vocab or word not in vocab:
        raise ValueError("As palavras precisam pertencer ao vocabulário.")
    pairs = Counter(
        pair for text in corpus for pair in zip(tokenize(text), tokenize(text)[1:])
    )
    count = sum(n for (left, _), n in pairs.items() if left == previous)
    return (pairs[(previous, word)] + 1) / (count + len(vocab))


def cooccurrence(corpus: tuple[str, ...], window: int = 2) -> tuple[dict[str, int], np.ndarray]:
    """Matriz simétrica de coocorrência em janela, sem cruzar sentenças."""
    if window < 1:
        raise ValueError("window deve ser >= 1.")
    vocab = vocabulary(corpus)
    matrix = np.zeros((len(vocab), len(vocab)))
    for sentence in corpus:
        indices = [vocab[w] for w in tokenize(sentence)]
        for i, center in enumerate(indices):
            for j in range(max(0, i - window), min(len(indices), i + window + 1)):
                if i != j:
                    matrix[center, indices[j]] += 1
    return vocab, matrix


def ppmi(matrix: np.ndarray) -> np.ndarray:
    """Positive Pointwise Mutual Information, com zeros tratados explicitamente."""
    total = matrix.sum()
    if total == 0:
        return np.zeros_like(matrix, dtype=float)
    expected = np.outer(matrix.sum(axis=1), matrix.sum(axis=0)) / total
    ratio = np.ones_like(matrix, dtype=float)
    np.divide(matrix, expected, out=ratio, where=(matrix > 0) & (expected > 0))
    return np.maximum(np.log(ratio), 0)


def cosine_scores(vectors: np.ndarray, index: int) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1)
    denom = norms * norms[index]
    return np.divide(vectors @ vectors[index], denom, out=np.zeros(len(vectors)), where=denom > 0)


def neighbors(vocab: dict[str, int], vectors: np.ndarray, word: str, k: int = 3):
    """Vizinhos ranqueados pela similaridade de cosseno (exclui a própria palavra)."""
    if word not in vocab or k < 1:
        raise ValueError("Palavra desconhecida ou k inválido.")
    scores = cosine_scores(vectors, vocab[word])
    return sorted(
        ((w, float(scores[i])) for w, i in vocab.items() if w != word),
        key=lambda item: (-item[1], item[0]),
    )[:k]


def cbow_examples(corpus: tuple[str, ...], vocab: dict[str, int], window: int = 2):
    """Pares (contexto, palavra central) no interior de cada sentença."""
    if window < 1:
        raise ValueError("window deve ser >= 1.")
    examples = []
    for sentence in corpus:
        ids = [vocab[w] for w in tokenize(sentence)]
        for i, target in enumerate(ids):
            context = ids[max(0, i - window):i] + ids[i + 1:i + window + 1]
            if context:
                examples.append((context, target))
    return examples


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max()
    exp = np.exp(shifted)
    return exp / exp.sum()


def train_cbow(corpus=CORPUS, dimensions: int = 12, epochs: int = 35, lr=0.08, seed=42):
    """CBOW didático com softmax completo e SGD; não é otimizado para grandes corpora."""
    vocab = vocabulary(corpus)
    examples = cbow_examples(corpus, vocab)
    if not examples or dimensions < 1 or epochs < 1 or lr <= 0:
        raise ValueError("Corpus ou hiperparâmetros inválidos.")
    rng = np.random.default_rng(seed)
    w_in = rng.normal(0, 0.1, (len(vocab), dimensions))
    w_out = rng.normal(0, 0.1, (dimensions, len(vocab)))
    history = []
    for _ in range(epochs):
        loss = 0.0
        for n in rng.permutation(len(examples)):
            context, target = examples[n]
            hidden = w_in[context].mean(axis=0)
            probs = softmax(hidden @ w_out)
            loss -= np.log(max(probs[target], 1e-15))
            delta = probs.copy()
            delta[target] -= 1
            grad_hidden = (w_out @ delta) / len(context)
            w_out -= lr * np.outer(hidden, delta)
            np.add.at(w_in, context, -lr * grad_hidden)
        history.append(loss / len(examples))
    return vocab, w_in, np.array(history)


def gradient_trace(scale: float, steps: int = 20) -> np.ndarray:
    """Ilustração escalar do produto de derivadas; não mede uma RNN treinada."""
    if scale < 0 or steps < 1:
        raise ValueError("Parâmetros inválidos.")
    return scale ** np.arange(1, steps + 1, dtype=float)


def rnn_forward(sequence: np.ndarray, w_x: np.ndarray, w_h: np.ndarray) -> np.ndarray:
    """RNN simples com ativação tanh, estado inicial zero e todos os estados."""
    hidden = np.zeros(w_h.shape[0])
    states = []
    for x in sequence:
        hidden = np.tanh(x @ w_x + hidden @ w_h)
        states.append(hidden.copy())
    return np.asarray(states)


def train_mlp(seed: int = 42, epochs: int = 2000, lr: float = 0.10):
    """MLP com uma camada tanh, regressão e backpropagation explícito."""
    rng = np.random.default_rng(seed)
    x = np.linspace(-1.0, 1.0, 100).reshape(-1, 1)
    y = x ** 2 + 0.25 * x
    w1 = rng.normal(0, 0.4, (1, 12))
    b1 = np.zeros(12)
    w2 = rng.normal(0, 0.4, (12, 1))
    b2 = np.zeros(1)
    history = []
    for _ in range(epochs):
        h = np.tanh(x @ w1 + b1)
        error = h @ w2 + b2 - y
        history.append(float(np.mean(error ** 2)))
        delta2 = 2 * error / len(x)
        delta1 = (delta2 @ w2.T) * (1 - h ** 2)
        w2 -= lr * (h.T @ delta2)
        b2 -= lr * delta2.sum(axis=0)
        w1 -= lr * (x.T @ delta1)
        b1 -= lr * delta1.sum(axis=0)
    return x, y, np.tanh(x @ w1 + b1) @ w2 + b2, np.array(history)
