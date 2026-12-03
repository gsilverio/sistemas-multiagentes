# Agente GOBR

Agente multiagente que lê regras comerciais de atendimento (texto, PDF ou imagem da
tabela) e devolve essas regras na DSL **GOBR** do goVendas, validadas e explicadas em
português. Quando falta informação, ele pergunta antes de gerar. Usa só modelos open
source e roda numa T4 do Colab.

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gsilverio/sistemas-multiagentes/blob/main/notebooks/gobr_apresentacao.ipynb)

![Interface do agente com a resposta em GOBR](docs/prints/resposta-gobr-conferida.png)

- Apresentação: [`Agente_GOBR.pptx`](Agente_GOBR.pptx)
- Enunciado: [`docs/enunciado.pdf`](docs/enunciado.pdf)
- Arquitetura e decisões: [`docs/ARQUITETURA.md`](docs/ARQUITETURA.md)
- Código, módulo a módulo: [`docs/ESTRUTURA_DO_CODIGO.md`](docs/ESTRUTURA_DO_CODIGO.md)
- Resultados e de onde vem cada número: [`docs/resultados/`](docs/resultados/README.md)
- Telas da interface: [`docs/prints/`](docs/prints/)

## Como funciona

Um grafo em estrela no **LangGraph**. No centro, o **Orquestrador** decide qual nó roda a
cada passo. O LangGraph é o motor: o `StateGraph` monta a estrela com um estado
compartilhado, o `Command(goto=...)` leva ao próximo nó, o `interrupt()` pausa para
perguntar ao usuário e o checkpointer salva cada conversa em SQLite.

| Nó | Tipo | O que faz |
|---|---|---|
| Orquestrador | regras + LLM (`gemma3:12b`) | Escolhe o próximo nó. As regras eliminam o que não pode; o LLM só decide quando sobra mais de uma opção (perguntar ou seguir) |
| Percepção | LLM com visão (`gemma3:12b`) | Lê o texto, PDF ou imagem e estrutura em JSON: grupos de clientes, faixas de dias, frequências |
| Analista | código | Reordena os grupos e acha buracos entre faixas, sobreposições e grupos sem frequência |
| Perguntar | código + `interrupt()` | Pausa o fluxo e pergunta o que falta. Com a resposta, a Percepção relê o pedido |
| Recuperador | código | Busca híbrida por grupo: e5 (sentido) + BM25 (palavras), fusão RRF e diversidade. Entrega 3 exemplos do acervo e 2 trechos do manual |
| Gerador | LLM com fine-tuning (`Qwen3-4B` + QLoRA) | Escreve um bloco GOBR por grupo, seguindo os exemplos |
| Validador | código | Confere a sintaxe, compara cada bloco com o JSON e testa as faixas com clientes simulados. Um bloco errado volta ao Gerador (até 3 vezes) |
| Explicador | código | Explica em português o que cada regra faz, a partir do GOBR gerado e sem ver o pedido |

A resposta traz os pontos de atenção, o GOBR, as explicações e o arquivo `.gobr` para
baixar. Na mesma conversa dá para pedir ajustes ("mude a frequência dos ativos para 7
dias"), e a mensagem mais recente prevalece.

## Resultados

**Acerto** = imaginamos clientes de cada tipo (30 dias sem comprar, 75 dias, nunca
comprou, inadimplente...) e contamos quantos recebem o mesmo tratamento no GOBR do
agente e no GOBR correto.

| Teste | Resultado |
|---|---|
| A mesma regra de 3 clientes reais, escrita de 3 jeitos novos (texto, conversa, tabela) | **96%** (7 de 9 com 100%) |
| 10 casos de teste, antes e depois das correções | 69% → 100% |
| Só o Gerador, em formas de regra que o treino nunca viu | 63% → 80% com fine-tuning |
| Duas mensagens na mesma conversa (troca de cliente; ajuste) | 2 de 2 com 100% |
| Mensagens fora do assunto ("alo", "capital da França") | 3 de 3 sem gerar GOBR |
| Recuperação de exemplos (MRR) | híbrida 0,861 × só BM25 0,796 |

Os 10 casos de teste foram usados para corrigir o agente, então esse 100% é otimista. O
teste das 3 redações é o mais honesto: o agente nunca viu aqueles textos.

## Rodar

### No Colab (o jeito principal)

Abra [`notebooks/gobr_apresentacao.ipynb`](notebooks/gobr_apresentacao.ipynb) com o
botão acima, escolha a GPU T4 e rode as etapas em ordem. A etapa 6 imprime um link
público da interface. O passo a passo e os problemas comuns estão no próprio notebook.

O Gerador treinado (adaptador LoRA, 125 MB) não cabe no Git: a etapa 4 baixa da
[Release `adaptador-v1`](https://github.com/gsilverio/sistemas-multiagentes/releases/tag/adaptador-v1).
Se não conseguir, o Gerador usa o `gemma3:12b`, e o resto funciona igual.

O treino, as avaliações e os lotes estão em
[`notebooks/gobr_colab.ipynb`](notebooks/gobr_colab.ipynb)
(guia: [`docs/COLAB_PASSO_A_PASSO.md`](docs/COLAB_PASSO_A_PASSO.md)).

### Local

Precisa do [Ollama](https://ollama.com) com o `gemma3:12b` (~8 GB).

```powershell
pip install -r requirements.txt
```

```powershell
ollama pull gemma3:12b
```

```powershell
python -m src.interface.app
```

Por padrão todos os nós usam o `gemma3:12b`. Para o Gerador treinado, defina
`GOBR_MODELO_GERADOR=hf:Qwen/Qwen3-4B` e `GOBR_GERADOR_ADAPTADOR=<pasta do adaptador>`
(precisa de GPU). Outras variáveis: `GOBR_LLM_MODEL`, `GOBR_LLM_NUM_CTX` (padrão `4096`)
e `OLLAMA_BASE_URL`.

Testes (sem GPU e sem Ollama):

```powershell
python -m unittest discover -s tests
```

## Estrutura

```
src/
  agents/       os nós: percepcao, analista, recuperador, gerador, validador, explicador
  grafo/        grafo LangGraph, orquestrador, estado e execução pela linha de comando
  gobr/         gramática, parser, AST e simulação de clientes da DSL
  rag/          índices e busca híbrida (BM25 + e5 + RRF)
  explicacao/   rascunho determinístico das explicações e glossário
  finetuning/   dataset, treino QLoRA e avaliação do Gerador
  interface/    aplicação Gradio
  pipelines/    lotes e avaliações (índices, explicações, teste final, provas)
  prompts/      prompts dos nós com LLM
data/
  exemplos/     3 regras reais (PDF + GOBR escrito à mão)
  referencias/  acervo de regras GOBR usado na recuperação e no treino
  manual/       manual da DSL
  explicacoes/  explicações e descrições geradas em lote para o acervo
  avaliacao/    casos de teste e gabaritos
docs/resultados/ resultados brutos das avaliações
outputs/rag/    índices prontos (manual: 98 trechos; exemplos: 1.202 regras)
notebooks/      Colab: apresentação e pipeline completo
tests/          testes unitários
```

## Outros comandos

Rodar o grafo num arquivo, pela linha de comando (`--interativo` pausa para perguntas):

```powershell
python -m src.grafo.executar --arquivo data/exemplos/RegraMaxlub.pdf --trace
```

Validar um arquivo GOBR:

```powershell
python -m src.validation.gobr_validator data/exemplos/RegraMaxlub.gobr
```

Reconstruir os índices de recuperação e medir a busca:

```powershell
python -m src.pipelines.construir_indices
```

```powershell
python -m src.pipelines.avaliar_recuperacao --erros
```

Gerar o dataset do fine-tuning (o treino roda no Colab, etapas 17 a 21):

```powershell
python -m src.finetuning.dataset
```

Teste final do agente inteiro (precisa do Ollama; no Colab, etapa 20b):

```powershell
python -m src.pipelines.avaliar_agente --rotulo ollama
```

LangGraph Studio, para ver o grafo e rodar nó a nó: etapa 16b do `gobr_colab.ipynb`, ou
localmente num ambiente separado (o `langgraph-api` conflita com o Gradio):

```powershell
python -m venv --system-site-packages .venv-studio
```

```powershell
.venv-studio\Scripts\pip install "langgraph-cli[inmem]"
```

```powershell
.venv-studio\Scripts\langgraph dev --allow-blocking
```

Depois abra `https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024` e escolha
o grafo `agente_gobr`.
