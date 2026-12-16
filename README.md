# Processamento Neural de Linguagem Natural em Português I — USP

<div align="center">

[![USP](https://img.shields.io/badge/Universidade-USP-005A9C?style=for-the-badge)](https://www.usp.br/)
[![IME-USP](https://img.shields.io/badge/Instituto-IME--USP-003366?style=for-the-badge)](https://www.ime.usp.br/)
[![Coursera](https://img.shields.io/badge/Coursera-0056D2?style=for-the-badge&logo=coursera&logoColor=white)](https://www.coursera.org/learn/processamento-neural-linguagem-natural-em-portugues-i)
[![Certificado](https://img.shields.io/badge/Certificado-Junho%202025-22863A?style=for-the-badge)](https://coursera.org/verify/LK3DE83EZK82)

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)](https://numpy.org/)
[![spaCy](https://img.shields.io/badge/spaCy-09A3D5?style=flat-square&logo=spacy&logoColor=white)](https://spacy.io/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white)](https://keras.io/)
[![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square)](https://matplotlib.org/)

![NLP](https://img.shields.io/badge/NLP-00897B?style=flat-square)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-6A1B9A?style=flat-square)
![CBOW](https://img.shields.io/badge/Word2Vec-CBOW-3949AB?style=flat-square)
![Recorrência](https://img.shields.io/badge/RNN-LSTM%20%7C%20GRU-C62828?style=flat-square)
![Idioma](https://img.shields.io/badge/Idioma-PT--BR-22863A?style=flat-square)

**Laboratório educacional de PLN em português, representação vetorial e redes neurais.**

Ricardo Oliveira Junqueira Leite · Portfólio de Ciência de Dados e IA

</div>

---

## Sobre o projeto

Portfólio acadêmico baseado nos temas do curso **Processamento Neural de Linguagem Natural em Português I**, oferecido pela Universidade de São Paulo (IME-USP) via Coursera. O projeto reúne experimentos de linguística computacional, aprendizado de máquina e redes neurais, com explicações por módulo e exemplos reproduzíveis.

A versão revisada em 2026 acrescenta demonstrações independentes, código reutilizável, testes e automação de qualidade. Os exercícios originais do curso não são redistribuídos nesta versão; estão disponíveis no [repositório de referência NLPortuguês](https://github.com/alan-barzilay/NLPortugues).

## Informações acadêmicas

| Informação | Descrição |
| --- | --- |
| Instituição | Universidade de São Paulo (USP) |
| Unidade | Instituto de Matemática e Estatística (IME) |
| Curso | Processamento Neural de Linguagem Natural em Português I |
| Instrutores | Marcelo Finger e Alan Barzilay |
| Plataforma | Coursera |
| Apoio | C4AI (USP–IBM–FAPESP) e Google |
| Modalidade | Curso online sem créditos acadêmicos |
| Nível | Intermediário, conforme a plataforma |
| Duração | Estimativa de 20 horas (Coursera); não consta como carga horária no certificado |
| Conclusão | 23 de junho de 2025 |
| Credencial | `LK3DE83EZK82` · [Verificação](https://coursera.org/verify/LK3DE83EZK82) |

## Sumário

- [Conteúdo e experimentos](#conteúdo-e-experimentos)
- [Resultados demonstrativos](#resultados-demonstrativos)
- [Competências e tecnologias](#competências-e-tecnologias)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Como executar](#como-executar)
- [Qualidade e limitações](#qualidade-e-limitações)
- [Certificação](#certificação)
- [Referências e créditos](#referências-e-créditos)
- [Autor](#autor)

## Conteúdo e experimentos

| Módulo | Tema e material | Experimento local |
| --- | --- | --- |
| 01 | [Introdução ao PLN](modulo_01_introducao/explicacao_modulo01.md) | [Tokenização e bigramas](modulo_01_introducao/01_Fundamentos_PLN.ipynb) |
| 01 (prática) | [spaCy em português](modulo_01_spacy/explicacao_spacy.md) | [Análise linguística](modulo_01_spacy/01_Spacy.ipynb) |
| 02 | [Redes neurais](modulo_02_redes_neurais/explicacao_modulo02.md) | [MLP e backpropagation](modulo_02_redes_neurais/NN_Backpropagation.ipynb) |
| 03 | [Representação vetorial](modulo_03_embeddings/explicacao_modulo03.md) | [One-hot, coocorrência e PPMI](modulo_03_embeddings/03_Embeddings.ipynb) |
| 04 | [Word2Vec e CBOW](modulo_04_word2vec/explicacao_modulo04.md) | [Treinamento CBOW didático](modulo_04_word2vec/04_Word2Vec_CBOW.ipynb) |
| 05 | [RNN e gradientes](modulo_05_rnn/explicacao_modulo05.md) | [Estados recorrentes e estabilidade](modulo_05_rnn/05_RNN_Gradientes.ipynb) |
| 06 | [LSTM e GRU](modulo_06_lstm_gru/explicacao_modulo06.md) | [Comparação recorrente em tarefa sintética](modulo_06_lstm_gru/06_LSTM_GRU.ipynb) |

O código NumPy implementa a MLP com retropropagação explícita e o objetivo CBOW com softmax completo. O laboratório de spaCy utiliza o modelo `pt_core_news_sm`. A comparação de redes SimpleRNN, LSTM, GRU e BiLSTM requer TensorFlow/Keras; inclui uma tarefa de memória sequencial e uma extensão de classificação de frases sintéticas em português com partição por tópico. Nenhuma representa uma avaliação textual em escala real.

## Resultados demonstrativos

![Painel de resultados: aproximação não linear, curvas de perda MLP e CBOW e evolução ilustrativa de gradientes](docs/resultados.png)

Resultados gerados pelos experimentos locais NumPy com semente fixa. As perdas são de treinamento em dados sintéticos; não demonstram desempenho em produção. O gráfico de gradientes é um produto escalar ilustrativo, não uma medição de uma RNN treinada.

## Competências e tecnologias

| Eixo | Aplicação | Tecnologia |
| --- | --- | --- |
| PLN | Tokenização, lematização, POS, NER, análise sintática | Python, spaCy |
| Modelagem probabilística | Bigramas suavizados | Python |
| Representação semântica | One-hot, coocorrência, PPMI, CBOW, similaridade de cosseno | NumPy |
| Deep Learning | MLP, gradiente descendente, backpropagation | NumPy, TensorFlow/Keras |
| Modelagem sequencial | RNN, LSTM, GRU, BiLSTM e estabilidade de gradientes | NumPy, TensorFlow/Keras |
| Reprodutibilidade | Dependências, notebooks, testes e automação | Jupyter, unittest, GitHub Actions |

## Estrutura do repositório

```text
.
├── modulo_01_introducao/
├── modulo_01_spacy/
├── modulo_02_redes_neurais/
├── modulo_03_embeddings/
├── modulo_04_word2vec/
├── modulo_05_rnn/
├── modulo_06_lstm_gru/
├── src/pln_pt/            # Núcleo reutilizável dos experimentos
├── tests/                 # Testes unitários
├── scripts/               # Validação e geração de resultados
├── docs/                  # Certificação, resultados e avaliação de qualidade
├── .github/workflows/     # Integração contínua configurada
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Como executar

**Requisitos:** Python 3.11 ou 3.12, Git (opcional para ZIP) e acesso à internet para instalar bibliotecas e o modelo linguístico. A GPU não é necessária.

Baixe o repositório pelo botão **Code → Download ZIP** ou clone usando a URL HTTPS indicada pelo GitHub. Abra um terminal na pasta que contém este README.

### 1. Preparar o ambiente

```bash
python -m venv .venv
```

Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### 2. Instalar dependências

Ambiente completo:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m spacy download pt_core_news_sm
```

Para executar somente os experimentos NumPy e os notebooks que não exigem spaCy/TensorFlow:

```bash
python -m pip install -e ".[notebooks]"
```

Nesse ambiente, o notebook spaCy requer instalação adicional. As células opcionais de TensorFlow informarão quando não puderem treinar.

### 3. Abrir os notebooks

```bash
jupyter lab
```

Selecione os notebooks do módulo desejado e execute as células em ordem. Use o kernel do ambiente virtual. Os experimentos usam textos e dados sintéticos incluídos no código; apenas o modelo linguístico spaCy precisa de download adicional.

### 4. Validar o projeto

```bash
python -m unittest discover -s tests -v
python scripts/validate_notebooks.py
```

Após instalar o ambiente completo e o modelo spaCy, rode:

```bash
python scripts/validate_notebooks.py --execute-all
```

Para gerar novamente a figura de resultados:

```bash
python scripts/generate_results.py
```

## Qualidade e limitações

- Código reutilizável, sementes fixas e testes unitários de propriedades matemáticas.
- Dependências declaradas em `pyproject.toml`; intervalos de versões não constituem um lockfile.
- O GitHub Actions está configurado para testes básicos em Python 3.11 e 3.12; a execução integral dos notebooks é um workflow manual.
- Os exemplos são didáticos; não representam benchmarks, nem modelos validados para produção.
- Consulte a [avaliação de qualidade](docs/avaliacao_qualidade.md) para evidências e verificações pendentes, e o [histórico de alterações](docs/changelog.md).

## Certificação

[![Verificar credencial](https://img.shields.io/badge/Verificar%20credencial-LK3DE83EZK82-0056D2?style=for-the-badge&logo=coursera&logoColor=white)](https://coursera.org/verify/LK3DE83EZK82)

[Visualizar certificado fornecido pelo titular](docs/certificado.webp) · Conclusão: 23/06/2025.

## Referências e créditos

- [Curso no Coursera](https://www.coursera.org/learn/processamento-neural-linguagem-natural-em-portugues-i)
- [Repositório de materiais NLPortuguês](https://github.com/alan-barzilay/NLPortugues)
- [IME-USP](https://www.ime.usp.br/)
- [spaCy — modelos para português](https://spacy.io/models/pt)
- [TensorFlow — guias](https://www.tensorflow.org/guide)
- [NumPy — documentação](https://numpy.org/doc/)
- MIKOLOV et al. *Efficient Estimation of Word Representations in Vector Space*. 2013. [Artigo](https://arxiv.org/abs/1301.3781).

Os materiais didáticos originais são creditados aos instrutores e autores do projeto NLPortuguês. Este é um portfólio independente, não um repositório institucional da USP. Não foi atribuída uma licença geral sem anuência do titular; antes de licenciar ou redistribuir materiais de terceiros, confirme seus termos. O certificado pertence ao participante e é apresentado para comprovar a formação.

## Autor

**Ricardo Oliveira Junqueira Leite** — profissional de Dados e Tecnologia, com atuação e interesses em Engenharia de Dados, Machine Learning, Inteligência Artificial, BI e observabilidade de dados.

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=flat-square)](https://www.linkedin.com/in/ricardo-oliveira-junqueira-leite/)
[![GitHub](https://img.shields.io/badge/GitHub-181717?style=flat-square&logo=github&logoColor=white)](https://github.com/ricardoleite21-chronos)
