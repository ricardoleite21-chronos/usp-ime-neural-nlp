"""Demonstrações de redes recorrentes utilizando Keras (dependência opcional)."""

import numpy as np


def make_sequence_data(size: int = 512, length: int = 12, seed: int = 42):
    """Sequências binárias; o rótulo é o primeiro elemento, uma tarefa de memória."""
    if size < 1 or length < 2:
        raise ValueError("size >= 1 e length >= 2 são necessários.")
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 2, size=(size, length, 1)).astype("float32")
    return x, x[:, 0, 0].copy()


def build_classifier(kind: str, length: int = 12, units: int = 16, seed: int = 42, features: int = 1):
    """Arquiteturas comparáveis; a bidirecional usa a sequência completa."""
    import tensorflow as tf
    from tensorflow import keras

    tf.keras.utils.set_random_seed(seed)
    layers = {
        "SimpleRNN": keras.layers.SimpleRNN,
        "LSTM": keras.layers.LSTM,
        "GRU": keras.layers.GRU,
        "BiLSTM": lambda n: keras.layers.Bidirectional(keras.layers.LSTM(n)),
    }
    if kind not in layers:
        raise ValueError(f"Arquitetura desconhecida: {kind}")
    model = keras.Sequential([
        keras.Input(shape=(length, features)),
        layers[kind](units),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def sentiment_examples(topics: tuple[str, ...]):
    """Frases artificiais e balanceadas; rótulo determinado pelo verbo de opinião."""
    return [
        (f"{verb} o {topic} {detail}", label)
        for topic in topics
        for detail in ("de hoje", "da semana", "com a equipe")
        for verb, label in (("adorei", 1), ("gostei", 1), ("detestei", 0), ("odiei", 0))
    ]


def encode_sentiment(examples, vocab: dict[str, int], length: int = 8):
    """One-hot por posição, com OOV reservado no índice 0; padding é vetor zero."""
    from pln_pt.experiments import tokenize

    x = np.zeros((len(examples), length, len(vocab) + 1), dtype=np.float32)
    y = np.array([label for _, label in examples], dtype=np.float32)
    for i, (text, _) in enumerate(examples):
        for j, word in enumerate(tokenize(text)[:length]):
            x[i, j, vocab.get(word, 0)] = 1
    return x, y


def sentiment_dataset():
    """Partições por tópico, sem ajustar o vocabulário nos dados de validação/teste."""
    from pln_pt.experiments import tokenize

    train = sentiment_examples(("curso", "livro", "filme", "projeto", "evento", "relatório"))
    valid = sentiment_examples(("seminário", "programa"))
    test = sentiment_examples(("documentário", "encontro"))
    tokens = sorted({word for text, _ in train for word in tokenize(text)})
    vocab = {word: i + 1 for i, word in enumerate(tokens)}
    return vocab, tuple(encode_sentiment(examples, vocab) for examples in (train, valid, test))
