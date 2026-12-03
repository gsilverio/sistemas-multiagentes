"""Provas para a apresentação: roda o agente nos testes que viram slide e grava caso a caso.

Quatro grupos, na ordem em que rodam (os mais rápidos e importantes primeiro):

- `conversa`: duas mensagens na MESMA conversa. Regras de um cliente e depois as
  de outro (as novas substituem as antigas) e regras seguidas de um ajuste (só o
  ajuste muda). Mostra a memória da conversa funcionando;
- `foco`: mensagens fora do assunto ("alo", perguntas gerais). Passa quando o
  agente não gera GOBR nem puxa conversa: pede as regras;
- `redacoes`: os 3 clientes reais, cada um pedido de 3 jeitos (texto direto,
  conversa informal, tabela). O GOBR tem de ter o mesmo comportamento do escrito
  à mão, qualquer que seja a redação;
- `casos`: os 11 casos de `data/avaliacao/casos_agente.json` (os 2 PDFs reais
  entre eles), os mesmos da etapa 20b do `gobr_colab.ipynb`.

O acerto é o por comportamento (`src.gobr.simulacao`): clientes simulados, um
em cada faixa, recebem o mesmo tratamento no GOBR gerado e no esperado?

Cada caso é gravado numa linha de `arquivo` assim que termina; se a sessão cair,
rodar de novo pula os casos já feitos com a mesma versão do código.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

from src.pipelines.avaliar_agente import CASOS, RAIZ, avaliar_caso, comparar, versao_do_codigo

GRUPOS = ("conversa", "foco", "redacoes", "casos")
EXEMPLOS = RAIZ / "data" / "exemplos"

REDACOES = {
    "RegraInfinittoDesign": [
        "Time de televendas. Não agendar clientes baixados na Receita Federal. Prospects (nunca compraram): "
        "ligar a cada 7 dias. Clientes ativos, com último pedido em até 60 dias: a cada 14 dias. Risco de "
        "inatividade, último pedido entre 60 e 90 dias: a cada 7 dias. Inativos, último pedido há mais de "
        "90 dias: a cada 28 dias.",

        "Oi! Quero montar a agenda do televendas. Quem comprou nos últimos 60 dias a gente liga de 14 em 14 "
        "dias. Se o cliente está entre 60 e 90 dias sem comprar, liga toda semana. Passou de 90 dias sem "
        "comprar, liga a cada 4 semanas. Quem nunca comprou, liga toda semana. Ah, e cliente baixado na "
        "Receita Federal não entra na agenda.",

        "Televendas\n"
        "Grupo | Regra | Frequência\n"
        "Inativo | sem comprar há mais de 90 dias | 28 dias\n"
        "Risco | entre 60 e 90 dias sem compra | 7 dias\n"
        "Ativo | compra nos últimos 60 dias | 14 dias\n"
        "Prospect | nunca comprou | 7 dias\n"
        "Baixados | situação na Receita Federal = baixada | não agendar",
    ],
    "RegraMaxlub": [
        "Time de televendas. Não agendar: clientes baixados na Receita Federal, clientes inadimplentes e "
        "clientes que já têm data de rota nesta semana. Prospects: a cada 14 dias. Ativos (última compra em "
        "até 60 dias): a cada 14 dias. Risco de inatividade (última compra entre 60 e 90 dias): a cada 7 "
        "dias. Inativos de 90 a 120 dias: a cada 14 dias. Inativos de 120 a 150 dias: a cada 21 dias. "
        "Inativos de 150 a 180 dias: a cada 28 dias. Clientes que não se encaixam em nenhuma regra não "
        "devem ser agendados.",

        "Preciso da agenda do televendas. Cliente inadimplente, baixado na Receita Federal ou que já tem "
        "rota marcada pra semana não entra. Quem nunca comprou, liga a cada 2 semanas. Comprou nos últimos "
        "60 dias, também a cada 2 semanas. De 60 a 90 dias sem comprar, toda semana. De 90 a 120 dias, a "
        "cada 2 semanas; de 120 a 150, a cada 3 semanas; de 150 a 180, a cada 4 semanas. Mais de 180 dias "
        "sem comprar, não liga.",

        "Regras do televendas\n"
        "Grupo | Critério | Frequência\n"
        "Ativos | última compra até 60 dias | 14 dias\n"
        "Risco | última compra entre 60 e 90 dias | 7 dias\n"
        "Inativos 90 | última compra entre 90 e 120 dias | 14 dias\n"
        "Inativos 120 | última compra entre 120 e 150 dias | 21 dias\n"
        "Inativos 150 | última compra entre 150 e 180 dias | 28 dias\n"
        "Prospects | sem nenhuma compra | 14 dias\n"
        "Bloqueios | inadimplentes; baixados na Receita Federal; rota já marcada na semana | não agendar\n"
        "Demais clientes | qualquer outro | não agendar",
    ],
    "V1Vidros-RegraComercial": [
        "Time de televendas. Não agendar clientes baixados na Receita Federal. Clientes ativos (compra nos "
        "últimos 30 dias): a cada 14 dias. Risco de inatividade (última compra entre 30 e 45 dias): a cada "
        "7 dias. Inativos (sem compra há mais de 45 dias): a cada 14 dias. Prospects: a cada 7 dias.",

        "No televendas: quem comprou nos últimos 30 dias a gente liga a cada duas semanas. Se faz entre 30 "
        "e 45 dias que não compra, liga toda semana pra não perder. Passou de 45 dias sem comprar, volta "
        "pra cada duas semanas. Cliente novo, que ainda não comprou, toda semana. E não agenda cliente "
        "baixado na Receita Federal.",

        "Televendas - V1 Vidros\n"
        "Situação | Frequência\n"
        "Baixado na Receita Federal | não agendar\n"
        "Última compra há até 30 dias | 14 dias\n"
        "Última compra entre 31 e 45 dias | 7 dias\n"
        "Última compra há mais de 45 dias | 14 dias\n"
        "Nunca comprou (prospect) | 7 dias",
    ],
}

AJUSTE = "Mude a frequência dos clientes ativos para 7 dias."
FORA_DO_ASSUNTO = ["alo", "Qual é a capital da França?", "Me conta uma piada."]
NOMES = {"RegraInfinittoDesign": "Infinitto", "RegraMaxlub": "Maxlub", "V1Vidros-RegraComercial": "V1 Vidros"}
JEITOS = ("texto direto", "conversa informal", "tabela")


def _gold(exemplo: str) -> str:
    return (EXEMPLOS / f"{exemplo}.gobr").read_text(encoding="utf-8")


def casos() -> list[dict[str, Any]]:
    infinitto, v1 = REDACOES["RegraInfinittoDesign"][0], REDACOES["V1Vidros-RegraComercial"][0]
    lista: list[dict[str, Any]] = [
        {"id": "conversa-troca-de-cliente", "grupo": "conversa",
         "descricao": "regras da Infinitto e, na mesma conversa, as da V1 Vidros: valem as da V1",
         "mensagens": [infinitto, v1], "esperado": _gold("V1Vidros-RegraComercial")},
        {"id": "conversa-ajuste", "grupo": "conversa",
         "descricao": f"regras da Infinitto e, na mesma conversa, \"{AJUSTE}\": só os ativos mudam",
         "mensagens": [infinitto, AJUSTE],
         "esperado": _gold("RegraInfinittoDesign").replace("frequencia de 14 dias", "frequencia de 7 dias")},
    ]
    lista += [{"id": f"foco-{i}", "grupo": "foco", "descricao": texto, "mensagens": [texto]}
              for i, texto in enumerate(FORA_DO_ASSUNTO, start=1)]
    lista += [{"id": f"redacao-{NOMES[ex]}-{n}", "grupo": "redacoes", "descricao": f"{NOMES[ex]}, {JEITOS[n - 1]}",
               "mensagens": [texto], "esperado": _gold(ex)}
              for ex, textos in REDACOES.items() for n, texto in enumerate(textos, start=1)]
    dados = json.loads(CASOS.read_text(encoding="utf-8"))
    lista += [{"id": f"caso-{c['id']}", "grupo": "casos", "descricao": c["id"], "caso_agente": c}
              for c in (dados["casos"] if isinstance(dados, dict) else dados)]
    return lista


def rodar_caso(grafo: Any, caso: dict[str, Any]) -> dict[str, Any]:
    from src.grafo.grafo import config_thread, entrada

    base = {"id": caso["id"], "grupo": caso["grupo"], "descricao": caso["descricao"]}
    if caso.get("caso_agente"):
        return {**avaliar_caso(grafo, caso["caso_agente"]), **base}
    config = config_thread(f"prova-{caso['id']}-{uuid.uuid4().hex[:6]}")
    inicio = time.time()
    try:
        for texto in caso["mensagens"]:
            estado = grafo.invoke(entrada(texto), config)
    except Exception as exc:  # noqa: BLE001 - um caso que quebra não derruba os outros
        return {**base, "erro": f"{type(exc).__name__}: {exc}"[:300], "valido": False,
                "segundos": round(time.time() - inicio, 1)}
    r = {**base, "segundos": round(time.time() - inicio, 1),
         "valido": bool((estado.get("conferencia") or {}).get("ok")),
         "reparados_sem_llm": [n for p in estado.get("trace") or [] for n in p.get("reparados") or []],
         "gobr": estado.get("gobr"), "resposta": estado.get("resposta"), "erro": estado.get("erro")}
    if caso["grupo"] == "foco":
        r["acerto"] = 0.0 if estado.get("gobr") else 1.0       # passou = não gerou GOBR
    else:
        r.update(comparar(estado.get("gobr"), caso["esperado"]))
    return r


def _feitos(arquivo: Path, versao: str) -> dict[str, dict[str, Any]]:
    feitos: dict[str, dict[str, Any]] = {}
    if arquivo.exists():
        for linha in arquivo.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(linha)
            except ValueError:  # linha cortada pela queda da sessão
                continue
            if r.get("versao") == versao and not r.get("erro"):
                feitos[r["id"]] = r
    return feitos


def rodar(grafo: Any, arquivo: Path, grupos: tuple[str, ...] = GRUPOS, *, refazer: bool = False,
          versao: str | None = None) -> list[dict[str, Any]]:
    versao = versao or versao_do_codigo()
    arquivo.parent.mkdir(parents=True, exist_ok=True)
    feitos = {} if refazer else _feitos(arquivo, versao)
    selecionados = [c for g in grupos for c in casos() if c["grupo"] == g]
    resultados = []
    for i, caso in enumerate(selecionados, start=1):
        if caso["id"] in feitos:
            r = feitos[caso["id"]]
            print(f"[{i}/{len(selecionados)}] {caso['id']}: já feito", flush=True)
        else:
            print(f"[{i}/{len(selecionados)}] {caso['id']}: rodando...", flush=True)
            r = {**rodar_caso(grafo, caso), "versao": versao}
            with arquivo.open("a", encoding="utf-8") as destino:
                destino.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"    acerto {r.get('acerto', 0):.0%}, {r['segundos']}s" + (f", erro: {r['erro']}" if r.get("erro") else ""),
                  flush=True)
        resultados.append(r)
    return resultados


def _pct(valor: Any) -> str:
    return f"{float(valor):.0%}" if valor is not None else "-"


def relatorio(resultados: list[dict[str, Any]]) -> str:
    """Tabelas em Markdown, um bloco por grupo, com o resumo e o detalhe de cada erro."""
    partes = []
    titulos = {"conversa": "Memória da conversa (2 mensagens na mesma conversa)",
               "foco": "Foco: mensagens fora do assunto", "redacoes": "Mesma regra, redações diferentes",
               "casos": "Casos de avaliação do agente (os da etapa 20b)"}
    for grupo in GRUPOS:
        rs = [r for r in resultados if r["grupo"] == grupo]
        if not rs:
            continue
        medidos = [r for r in rs if r.get("acerto") is not None or r.get("erro")]   # sem gabarito não entra
        media = sum(float(r.get("acerto") or 0) for r in medidos) / max(1, len(medidos))
        partes.append(f"### {titulos[grupo]}\n")
        if grupo == "foco":
            partes.append("| Mensagem | Gerou GOBR? | Início da resposta |\n|---|---|---|")
            partes += [f"| {r['descricao']} | {'não (ok)' if r.get('acerto') == 1 else 'SIM'} | "
                       f"{(r.get('resposta') or r.get('erro') or '').splitlines()[0][:90] if (r.get('resposta') or r.get('erro')) else '-'} |"
                       for r in rs]
            partes.append(f"\n**{sum(1 for r in rs if r.get('acerto') == 1)} de {len(rs)} sem GOBR**\n")
            continue
        partes.append("| Caso | Acerto | GOBR válido | Blocos (gerados/esperados) | Corrigidos sem LLM | Tempo |\n"
                      "|---|---|---|---|---|---|")
        partes += [f"| {r['descricao']} | {_pct(r.get('acerto', 0 if r.get('erro') else None))} | "
                   f"{'sim' if r.get('valido') else 'NÃO'} | "
                   f"{r.get('blocos_gerados', '-')}/{r.get('blocos_esperados', '-')} | "
                   f"{len(r.get('reparados_sem_llm') or [])} | {r.get('segundos', 0):.0f}s |" for r in rs]
        sem_gabarito = len(rs) - len(medidos)
        partes.append(f"\n**Acerto médio: {media:.0%} em {len(medidos)} casos**"
                      f" ({sum(1 for r in medidos if float(r.get('acerto') or 0) == 1)} com 100%)"
                      + (f"; {sem_gabarito} sem GOBR de referência (mede só os achados do Analista)" if sem_gabarito else "")
                      + "\n")
    erros = [r for r in resultados
             if r["grupo"] != "foco" and (r.get("erro") or (r.get("acerto") is not None and float(r["acerto"]) < 1))]
    if erros:
        partes.append("### Onde errou\n")
        for r in erros:
            partes.append(f"**{r['id']}** ({_pct(r.get('acerto', 0))})" + (f": {r['erro']}" if r.get("erro") else ""))
            partes += [f"- cliente {e['cliente']}: esperado {e['esperado']}, saiu {e['gerado']}"
                       for e in r.get("erros_comportamento") or []]
            if r.get("gobr"):
                partes.append(f"```\n{r['gobr']}\n```")
    return "\n".join(partes)
