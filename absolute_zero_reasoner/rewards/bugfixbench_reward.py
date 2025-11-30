import json
from typing import List, Dict, Any, Tuple

from absolute_zero_reasoner.rewards.base_reward import BaseReward
from evaluation.code_eval.coding.bugfixbench.sandbox import run_bugfix_candidate_inproc
from evaluation.code_eval.coding.bugfixbench.quixbugs_loader import TestCase


def _deserialize_tests(tests_json: List[Dict[str, Any]]) -> List[TestCase]:
    """
    Converte a lista serializada de testes (json) de volta para TestCase.
    """
    tests: List[TestCase] = []
    for t in tests_json:
        tests.append(TestCase(
            args=t["args"],
            kwargs=t.get("kwargs", {}),
            expected=t["expected"]
        ))
    return tests


class BugFixBenchReward(BaseReward):
    """
    Reward model para tarefas de Program Repair do BugFixBench.

    O modelo devolve um código Python "candidato".
    Avaliamos o código tentando:
        - compilar
        - executar cada testcase com sandbox
        - comparar retorno com expected

    Recompensa: (# testes passados) / (total de testes)
    """

    def __init__(self, entry_func: str, tests_json: List[Dict[str, Any]]):
        super().__init__()
        self.entry_func = entry_func
        self.tests = _deserialize_tests(tests_json)

    def score(self, prediction: str) -> Tuple[float, Dict[str, Any]]:
        """
        prediction : código Python gerado pelo modelo.

        Retorna:
            reward: float
            info: dict (para logging)
        """
        ok_count = 0
        total = len(self.tests)

        # roda no sandbox
        ok, msg = run_bugfix_candidate_inproc(
            candidate_source=prediction,
            entry_func=self.entry_func,
            tests=self.tests,
            timeout=2.0
        )

        # run_bugfix_candidate_inproc já executa TODOS os testes
        # e retorna ok=True somente se TODOS passaram.
        if ok:
            ok_count = total
        else:
            # Mensagem pode ser "WrongAnswer", "CompileError", etc
            # mas precisamos contar quantos passaram individualmente.
            # Então reexecutamos teste por teste para reward parcial.
            ok_count = 0
            detailed = []
            for t in self.tests:
                single_ok, single_msg = run_bugfix_candidate_inproc(
                    candidate_source=prediction,
                    entry_func=self.entry_func,
                    tests=[t],
                    timeout=2.0
                )
                detailed.append({
                    "args": t.args,
                    "kwargs": t.kwargs,
                    "expected": t.expected,
                    "ok": single_ok,
                    "msg": single_msg
                })
                if single_ok:
                    ok_count += 1

            reward = ok_count / total
            return reward, {
                "passed": ok_count,
                "total": total,
                "details": detailed,
                "global_msg": msg,
            }

        # Caso ALL PASS
        reward = 1.0
        return reward, {
            "passed": total,
            "total": total,
            "details": "all_pass"
        }
