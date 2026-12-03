# Resultados

Os arquivos que deram os números da apresentação. Todos foram gerados no Colab (T4).

## Acerto: como ler

**Acerto** = o GOBR gerado e o GOBR correto são aplicados a clientes simulados (um em cada
faixa de dias sem comprar, "nunca comprou", inadimplente, baixado na Receita...). O acerto é a
fração de clientes que recebem o mesmo tratamento nos dois. Detalhes em
[`src/gobr/simulacao.py`](../../src/gobr/simulacao.py).

## `provas_apresentacao.md`: testes da apresentação

Etapa 5b do [`gobr_apresentacao.ipynb`](../../notebooks/gobr_apresentacao.ipynb), com o
código em [`src/pipelines/provas_apresentacao.py`](../../src/pipelines/provas_apresentacao.py).

| Grupo | Resultado |
|---|---|
| Duas mensagens na mesma conversa (troca de cliente; ajuste de frequência) | 2 de 2 com 100% |
| Mensagens fora do assunto ("alo", "capital da França", "piada") | 3 de 3 sem gerar GOBR |
| A mesma regra de 3 clientes reais, escrita de 3 jeitos novos | **96%** (7 de 9 com 100%) |
| Os casos do teste final, depois das correções | 100% em 10 casos (o 11º não tem GOBR de referência) |

## `avaliacao_agente/`: teste final, primeira rodada

Etapa 20b do [`gobr_colab.ipynb`](../../notebooks/gobr_colab.ipynb), com o código em
[`src/pipelines/avaliar_agente.py`](../../src/pipelines/avaliar_agente.py). Os 11 casos de
[`data/avaliacao/casos_agente.json`](../../data/avaliacao/casos_agente.json) rodam com o agente
inteiro. As duas rodadas mudam só o Gerador.

| Arquivo | Gerador | Acerto | GOBR válido |
|---|---|---|---|
| `gerador_treinado.json` | `Qwen3-4B` + fine-tuning | 0,690 | 0,909 |
| `ollama_gemma3_12b.json` | `gemma3:12b` sem treino | 0,687 | 0,909 |

Esse é o **69%** de "antes" na apresentação. Os erros que apareceram aqui foram corrigidos, e a
nova rodada está no relatório da apresentação (100%).

## `finetuning/`: só o Gerador

Etapas 18 a 20 do [`gobr_colab.ipynb`](../../notebooks/gobr_colab.ipynb), com o código em
[`src/finetuning/avaliar.py`](../../src/finetuning/avaliar.py). O modelo escreve um bloco GOBR
a partir da descrição. A métrica principal é `ast_igual`: o bloco tem a mesma estrutura da
referência.

- **teste**: 79 pares de 44 formas de regra que o treino nunca viu.
- **real**: os 17 blocos das 3 regras reais dos clientes.

| Rótulo | Modelo | Exemplos do RAG | `ast_igual` teste | `ast_igual` real |
|---|---|---|---|---|
| `base` | `Qwen3-4B` sem treino | não | 0,000 | 0,000 |
| `base_rag` | `Qwen3-4B` sem treino | sim | 0,633 | 0,235 |
| `treinado` | `Qwen3-4B` + LoRA | não | 0,671 | 0,529 |
| `treinado_rag` | `Qwen3-4B` + LoRA | sim | **0,797** | 0,471 |

O **63% → 80%** da apresentação é `base_rag` → `treinado_rag` no conjunto de teste. Cada
`.jsonl` tem o bloco gerado e as métricas de cada par; o `.resumo.json` tem as médias.

## O modelo treinado

O adaptador LoRA (125 MB) passa do limite de arquivo do GitHub. Por isso ele fica na
[Release `adaptador-v1`](https://github.com/gsilverio/sistemas-multiagentes/releases/tag/adaptador-v1),
e o `gobr_apresentacao.ipynb` baixa de lá.
