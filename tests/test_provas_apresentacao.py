import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.pipelines import provas_apresentacao as provas


class GrafoFalso:
    """Responde por conversa: guarda as mensagens de cada thread e devolve o GOBR do roteiro."""

    def __init__(self, roteiro):
        self.roteiro = roteiro          # função (mensagens da thread) -> estado
        self.threads = {}

    def invoke(self, entrada, config):
        thread = config["configurable"]["thread_id"]
        self.threads.setdefault(thread, []).append(entrada["mensagens"][-1]["texto"])
        return self.roteiro(self.threads[thread])


def gold(exemplo):
    return provas._gold(exemplo)


def roteiro_correto(mensagens):
    ultima = mensagens[-1]
    if ultima in provas.FORA_DO_ASSUNTO:
        return {"gobr": None, "resposta": "## Preciso de mais informações\nQuais são os grupos?"}
    if ultima == provas.AJUSTE:
        return {"gobr": gold("RegraInfinittoDesign").replace("frequencia de 14 dias", "frequencia de 7 dias"),
                "conferencia": {"ok": True}}
    exemplo = next(ex for ex, textos in provas.REDACOES.items() if ultima in textos)
    return {"gobr": gold(exemplo), "conferencia": {"ok": True}}


class ProvasTests(unittest.TestCase):
    def rodar(self, roteiro, grupos=("conversa", "foco", "redacoes"), arquivo=None):
        arquivo = arquivo or Path(tempfile.mkdtemp()) / "provas.jsonl"
        grafo = GrafoFalso(roteiro)
        return grafo, arquivo, provas.rodar(grafo, arquivo, grupos, versao="v1")

    def test_casos_tem_os_grupos_esperados(self):
        por_grupo = {g: [c for c in provas.casos() if c["grupo"] == g] for g in provas.GRUPOS}
        self.assertEqual([2, 3, 9, 11], [len(por_grupo[g]) for g in provas.GRUPOS])
        self.assertEqual(len({c["id"] for c in provas.casos()}), len(provas.casos()))

    def test_tudo_certo_da_100_porcento(self):
        _, _, resultados = self.rodar(roteiro_correto)
        self.assertEqual(14, len(resultados))
        self.assertTrue(all(r["acerto"] == 1.0 for r in resultados), [(r["id"], r.get("acerto")) for r in resultados])
        texto = provas.relatorio(resultados)
        self.assertIn("**Acerto médio: 100% em 9 casos**", texto)
        self.assertIn("**3 de 3 sem GOBR**", texto)
        self.assertNotIn("Onde errou", texto)

    def test_conversa_usa_a_mesma_thread(self):
        grafo, _, _ = self.rodar(roteiro_correto, grupos=("conversa",))
        self.assertEqual([2, 2], [len(m) for m in grafo.threads.values()])

    def test_conversa_que_mantem_as_regras_antigas_falha(self):
        def preso_na_primeira(mensagens):
            return roteiro_correto(mensagens[:1])
        _, _, resultados = self.rodar(preso_na_primeira, grupos=("conversa",))
        self.assertTrue(all(r["acerto"] < 1 for r in resultados))
        texto = provas.relatorio(resultados)
        self.assertIn("Onde errou", texto)
        self.assertIn("conversa-troca-de-cliente", texto)

    def test_foco_falha_se_gerar_gobr(self):
        _, _, resultados = self.rodar(lambda m: {"gobr": gold("RegraMaxlub")}, grupos=("foco",))
        self.assertEqual([0.0] * 3, [r["acerto"] for r in resultados])
        self.assertIn("**0 de 3 sem GOBR**", provas.relatorio(resultados))

    def test_erro_num_caso_nao_derruba_os_outros_e_retoma(self):
        def quebra_no_ajuste(mensagens):
            if mensagens[-1] == provas.AJUSTE:
                raise RuntimeError("Ollama caiu")
            return roteiro_correto(mensagens)
        _, arquivo, resultados = self.rodar(quebra_no_ajuste, grupos=("conversa",))
        self.assertIn("Ollama caiu", next(r for r in resultados if r["id"] == "conversa-ajuste")["erro"])
        grafo, _, resultados = self.rodar(roteiro_correto, grupos=("conversa",), arquivo=arquivo)
        self.assertEqual(1, len(grafo.threads))               # só o que deu erro roda de novo
        self.assertTrue(all(r["acerto"] == 1.0 for r in resultados))

    def test_grupo_casos_usa_a_avaliacao_do_agente(self):
        with mock.patch.object(provas, "avaliar_caso", return_value={"id": "x", "acerto": 0.5, "segundos": 1}):
            _, _, resultados = self.rodar(roteiro_correto, grupos=("casos",))
        self.assertEqual(11, len(resultados))
        self.assertEqual("caso-maxlub", resultados[0]["id"])
        self.assertIn("**Acerto médio: 50% em 11 casos**", provas.relatorio(resultados))

    def test_caso_sem_gabarito_nao_entra_na_media(self):
        resultados = [{"id": "caso-a", "grupo": "casos", "descricao": "a", "acerto": 1.0, "segundos": 1},
                      {"id": "caso-b", "grupo": "casos", "descricao": "b", "blocos_gerados": 3, "segundos": 1}]
        texto = provas.relatorio(resultados)
        self.assertIn("**Acerto médio: 100% em 1 casos** (1 com 100%); 1 sem GOBR de referência", texto)
        self.assertIn("| b | - |", texto)
        self.assertNotIn("Onde errou", texto)


if __name__ == "__main__":
    unittest.main()
