# Retropropagação na MLP

No exemplo NumPy, a rede calcula h = tanh(XW1 + b1) e ŷ = hW2 + b2. A função de perda é o erro quadrático médio. O gradiente da camada de saída é 2(ŷ − y)/n; a derivada de tanh é 1 − h². A rede propaga o gradiente para a primeira camada antes de alterar os pesos. Veja a implementação em [experiments.py](../src/pln_pt/experiments.py).

## Experimento

- [Abrir notebook local](NN_Backpropagation.ipynb)
- [Curso e materiais de referência](https://github.com/alan-barzilay/NLPortugues)
- [Voltar ao README](../README.md)

> Demonstração independente para fins educacionais, inspirada nos temas da formação.
