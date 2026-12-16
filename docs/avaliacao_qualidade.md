# Avaliação de qualidade

Revisão do portfólio em 16/12/2026. Os resultados abaixo se referem à versão revisada, não às avaliações acadêmicas da USP.

## Critérios e evidências

| Critério | Resultado |
| --- | --- |
| Estrutura acadêmica | 6 módulos, 7 notebooks e documentação local |
| Identidade visual | Badges institucionais e de tecnologias, links diretos, figura gerada por código e certificado |
| Reprodutibilidade | Ambiente virtual e dependências declaradas, corpus sintético e sementes fixas |
| Qualidade do núcleo NumPy | 15 testes unitários executados com sucesso |
| Execução integral spaCy/TensorFlow | Pendente; dependências não disponíveis no ambiente de revisão |
| Direitos autorais | Exercícios originais substituídos por demonstrações independentes e fontes creditadas; licença não atribuída |
| Integridade de referências locais | 35 links relativos conferidos |
| Estrutura e sintaxe | 7 notebooks lidos como JSON; 12 células de código compiladas; arquivos Python analisados por AST |
| Execução das células disponíveis | 6 notebooks executados em Python 3.12.16; células opcionais de TensorFlow ignoradas e notebook spaCy apenas compilado |
| Geração de artefato | Figura de resultados renderizada a partir do código |

## Resultados observados

Ambiente: Python 3.12.16; NumPy 2.3.5; Matplotlib 3.10.8.

| Experimento | Perda inicial | Perda final de treinamento |
| --- | ---: | ---: |
| MLP (MSE, 2.000 épocas) | 0,215923 | 0,001013 |
| CBOW (entropia cruzada média, 35 épocas) | 2,916865 | 0,165750 |

As perdas foram calculadas em exemplos sintéticos; não representam acurácia, desempenho de teste ou benchmark. No notebook de sentimento, as partições contêm 72 frases de treino, 24 de validação e 24 de teste; o vocabulário é ajustado exclusivamente no treino. O treinamento Keras está pendente.

## Avaliação qualitativa

| Dimensão | Antes | Após a revisão |
| --- | --- | --- |
| Identidade visual | Básica | Profissional e coerente com o projeto |
| Documentação | README incompleto e links genéricos | Instruções, referências e limites explícitos |
| Cobertura local | 2 notebooks | 7 notebooks |
| Reprodutibilidade | requirements.txt ausente | Dependências declaradas e dados locais |
| Verificação | Sem testes automatizados no ZIP | 15 testes unitários aprovados; integração contínua configurada |
| Dependências pesadas | Sem evidência de execução integral | Pendente de validação em ambiente com spaCy e TensorFlow |

## Pendências e publicação

Não foi possível instalar as dependências ausentes neste ambiente. O validador formal nbformat/nbclient, o lint Ruff, o modelo linguístico spaCy e o treinamento TensorFlow/Keras ainda devem rodar no ambiente de destino. A revisão local compilou o Python de todas as células e executou as demonstrações compatíveis com as bibliotecas disponíveis. O workflow configurado automatiza testes e notebooks de núcleo; a execução completa é acionada manualmente.

Os links externos institucionais e os materiais de referência foram identificados a partir do Coursera e do GitHub original. O funcionamento de cada URL de badge, o link individual da credencial e a execução do GitHub Actions no repositório remoto não foram testados. O certificado foi conferido visualmente. Recomenda-se conferir a publicação do documento pessoal e escolher uma licença para contribuições próprias antes de divulgar.
