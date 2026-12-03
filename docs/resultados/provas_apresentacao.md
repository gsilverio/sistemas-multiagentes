### Memória da conversa (2 mensagens na mesma conversa)

| Caso | Acerto | GOBR válido | Blocos (gerados/esperados) | Corrigidos sem LLM | Tempo |
|---|---|---|---|---|---|
| regras da Infinitto e, na mesma conversa, as da V1 Vidros: valem as da V1 | 100% | sim | 5/5 | 0 | 337s |
| regras da Infinitto e, na mesma conversa, "Mude a frequência dos clientes ativos para 7 dias.": só os ativos mudam | 100% | sim | 5/5 | 0 | 150s |

**Acerto médio: 100% em 2 casos** (2 com 100%)

### Foco: mensagens fora do assunto

| Mensagem | Gerou GOBR? | Início da resposta |
|---|---|---|
| alo | não (ok) | ## Preciso de mais informações |
| Qual é a capital da França? | não (ok) | ## Preciso de mais informações |
| Me conta uma piada. | não (ok) | ## Preciso de mais informações |

**3 de 3 sem GOBR**

### Mesma regra, redações diferentes

| Caso | Acerto | GOBR válido | Blocos (gerados/esperados) | Corrigidos sem LLM | Tempo |
|---|---|---|---|---|---|
| Infinitto, texto direto | 100% | sim | 5/5 | 0 | 77s |
| Infinitto, conversa informal | 100% | sim | 5/5 | 0 | 79s |
| Infinitto, tabela | 100% | sim | 5/5 | 0 | 73s |
| Maxlub, texto direto | 92% | NÃO | 10/10 | 1 | 163s |
| Maxlub, conversa informal | 100% | sim | 10/10 | 0 | 159s |
| Maxlub, tabela | 74% | sim | 8/10 | 0 | 130s |
| V1 Vidros, texto direto | 100% | sim | 5/5 | 0 | 80s |
| V1 Vidros, conversa informal | 100% | sim | 5/5 | 0 | 80s |
| V1 Vidros, tabela | 100% | sim | 5/5 | 0 | 81s |

**Acerto médio: 96% em 9 casos** (7 com 100%)

### Casos de avaliação do agente (os da etapa 20b)

| Caso | Acerto | GOBR válido | Blocos (gerados/esperados) | Corrigidos sem LLM | Tempo |
|---|---|---|---|---|---|
| maxlub | 100% | sim | 8/10 | 0 | 140s |
| infinitto | 100% | sim | 4/5 | 0 | 65s |
| v1vidros | 100% | sim | 5/5 | 0 | 76s |
| televendas_completo | 100% | sim | 7/7 | 0 | 99s |
| campo_preferencia | 100% | sim | 5/5 | 0 | 77s |
| tabela_distribuidora | 100% | sim | 5/5 | 0 | 73s |
| campo_dias_uteis | 100% | sim | 5/5 | 0 | 79s |
| frequencias_por_extenso | 100% | sim | 5/5 | 0 | 86s |
| preferencia_e_demais | 100% | sim | 3/3 | 0 | 48s |
| faixas_com_entre | 100% | sim | 7/7 | 0 | 112s |
| modelagem_com_falhas | - | sim | 3/- | 0 | 54s |

**Acerto médio: 100% em 10 casos** (10 com 100%); 1 sem GOBR de referência (mede só os achados do Analista)

### Onde errou

**redacao-Maxlub-1** (92%)
- cliente última compra há 30 dias, nao se encaixa em nenhuma regra: esperado a cada 14 dias, saiu não agendar
- cliente última compra há 75 dias, nao se encaixa em nenhuma regra: esperado a cada 7 dias, saiu não agendar
- cliente última compra há 105 dias, nao se encaixa em nenhuma regra: esperado a cada 14 dias, saiu não agendar
- cliente última compra há 135 dias, nao se encaixa em nenhuma regra: esperado a cada 21 dias, saiu não agendar
- cliente última compra há 165 dias, nao se encaixa em nenhuma regra: esperado a cada 28 dias, saiu não agendar
- cliente nunca comprou, nao se encaixa em nenhuma regra: esperado a cada 14 dias, saiu não agendar
```
version 1.0

time "televendas":
    vendedores todostelevendas ativados

parametros "clientes baixados na Receita Federal":
    do time("televendas")
    quando status na receita federal definido como baixada
    nao agendar

parametros "clientes inadimplentes":
    do time("televendas")
    quando inadimplentes
    nao agendar

parametros "clientes que já têm data de rota nesta semana":
    do time("televendas")
    quando data da rota na semana
    nao agendar

parametros "Clientes que não se encaixam em nenhuma regra":
    do time("televendas")
    quando nao se encaixa em nenhuma regra
    nao agendar

parametros "Prospects":
    do time("televendas")
    quando no ciclo de vida prospect com a empresa
    frequencia de 14 dias

parametros "Ativos":
    do time("televendas")
    quando recencia de positivacao global em 60 dias
    frequencia de 14 dias

parametros "Risco de inatividade":
    do time("televendas")
    quando recencia de positivacao entre 60 dias e 90 dias
    frequencia de 7 dias

parametros "Inativos de 90 a 120 dias":
    do time("televendas")
    quando recencia de positivacao entre 90 dias e 120 dias
    frequencia de 14 dias

parametros "Inativos de 120 a 150 dias":
    do time("televendas")
    quando recencia de positivacao entre 120 dias e 150 dias
    frequencia de 21 dias

parametros "Inativos de 150 a 180 dias":
    do time("televendas")
    quando recencia de positivacao entre 150 dias e 180 dias
    frequencia de 28 dias

```
**redacao-Maxlub-3** (74%)
- cliente última compra há 30 dias, data da rota na semana: esperado não agendar, saiu a cada 14 dias
- cliente última compra há 75 dias, data da rota na semana: esperado não agendar, saiu a cada 7 dias
- cliente última compra há 105 dias, data da rota na semana: esperado não agendar, saiu a cada 14 dias
- cliente última compra há 135 dias, data da rota na semana: esperado não agendar, saiu a cada 21 dias
- cliente última compra há 165 dias, data da rota na semana: esperado não agendar, saiu a cada 28 dias
- cliente nunca comprou, data da rota na semana: esperado não agendar, saiu a cada 14 dias
- cliente última compra há 30 dias, inadimplentes: esperado não agendar, saiu a cada 14 dias
- cliente última compra há 75 dias, inadimplentes: esperado não agendar, saiu a cada 7 dias
```
version 1.0

time "televendas":
    vendedores todostelevendas ativados

parametros "Bloqueios":
    do time("televendas")
    quando inadimplentes
    e status na receita federal definido como baixada
    e data da rota na semana
    nao agendar

parametros "Ativos":
    do time("televendas")
    quando recencia de positivacao global em 60 dias
    frequencia de 14 dias

parametros "Risco":
    do time("televendas")
    quando recencia de positivacao entre 60 dias e 90 dias
    frequencia de 7 dias

parametros "Inativos 90":
    do time("televendas")
    quando recencia de positivacao entre 90 dias e 120 dias
    frequencia de 14 dias

parametros "Inativos 120":
    do time("televendas")
    quando recencia de positivacao entre 120 dias e 150 dias
    frequencia de 21 dias

parametros "Inativos 150":
    do time("televendas")
    quando recencia de positivacao entre 150 dias e 180 dias
    frequencia de 28 dias

parametros "Prospects":
    do time("televendas")
    quando sem venda ou prospects
    frequencia de 14 dias

parametros "Demais clientes":
    do time("televendas")
    nao agendar

```
**caso-modelagem_com_falhas** (0%)
```
version 1.0

time "televendas":
    vendedores todostelevendas ativados

parametros "Clientes ativos":
    do time("televendas")
    quando recencia de positivacao em 30 dias
    frequencia de 14 dias

parametros "Clientes esfriando":
    do time("televendas")
    quando recencia de positivacao entre 45 dias e 90 dias
    frequencia de 7 dias

parametros "Prospects":
    do time("televendas")
    quando prospect
    frequencia de 10 dias

```