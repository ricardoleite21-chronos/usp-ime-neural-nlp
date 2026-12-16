# Módulo 04 — Word2Vec e CBOW

CBOW usa o contexto para prever uma palavra central. O notebook treina vetores de entrada e uma camada de projeção de saída com entropia cruzada, softmax completo e SGD. A implementação trata índices repetidos com acumulação explícita e desloca os logits antes da exponenciação. Não implementa negative sampling ou outras otimizações do Word2Vec em escala real.

## Experimento

- [Abrir notebook local](04_Word2Vec_CBOW.ipynb)
- [Curso e materiais de referência](https://github.com/alan-barzilay/NLPortugues)
- [Voltar ao README](../README.md)

> Demonstração independente para fins educacionais, inspirada nos temas da formação.
