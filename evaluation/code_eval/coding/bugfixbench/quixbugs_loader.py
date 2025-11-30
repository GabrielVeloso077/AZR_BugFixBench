# bugfixbench/quixbugs_loader.py

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, List, Dict



QUIXBUGS_ROOT = os.path.join(
    os.path.dirname(__file__),
    "third_party",
    "quixbugs",
)


@dataclass
class TestCase:
    """Um único caso de teste para uma função."""
    args: List[Any]
    kwargs: Dict[str, Any]
    expected: Any


@dataclass
class BugFixProblem:
    """
    Representa um programa do QuixBugs que queremos usar no BugFixBench.
    """
    name: str                 # ex: "bitcount"
    entry_func: str           # normalmente igual a name
    buggy_source_path: str    # ex: .../python_programs/bitcount.py
    json_tests_path: str      # ex: .../json_testcases/bitcount.json


def _python_programs_dir() -> str:
    return os.path.join(QUIXBUGS_ROOT, "python_programs")


def _json_testcases_dir() -> str:
    return os.path.join(QUIXBUGS_ROOT, "json_testcases")


def discover_quixbugs_programs() -> List[BugFixProblem]:
    """
    Descobre automaticamente quais programas Python do QuixBugs têm
    JSON de testcases correspondente.

    Retorna uma lista de BugFixProblem.
    """
    py_dir = _python_programs_dir()
    json_dir = _json_testcases_dir()

    problems: List[BugFixProblem] = []

    for fname in os.listdir(py_dir):
        if not fname.endswith(".py"):
            continue
        name = fname[:-3]  
        entry_func = name

        buggy_path = os.path.join(py_dir, fname)
        json_path = os.path.join(json_dir, f"{name}.json")

        if not os.path.exists(json_path):

            continue

        problems.append(
            BugFixProblem(
                name=name,
                entry_func=entry_func,
                buggy_source_path=buggy_path,
                json_tests_path=json_path,
            )
        )

    problems.sort(key=lambda p: p.name)
    return problems


def load_testcases(json_path: str) -> List[TestCase]:
    """
    Lê um arquivo json_testcases/<prog>.json do QuixBugs e converte para
    uma lista de TestCase.

    Formatos suportados por linha:
    1) Dicionário, por exemplo:
       {"inputs": [a, b], "output": c}
       {"input": [a, b], "expected": c}
       ...

    2) Lista de tamanho 2, por exemplo:
       [[a, b], c]
       onde:
         - item[0] = inputs (lista ou escalar)
         - item[1] = expected
    """
    tests: List[TestCase] = []

    with open(json_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            item = json.loads(line)

            # Caso 1: dict {"inputs": ..., "output": ...}
            if isinstance(item, dict):
                # --- Inferir argumentos ---
                if "inputs" in item:
                    raw_inputs = item["inputs"]
                elif "input" in item:
                    raw_inputs = item["input"]
                else:
                    raise KeyError(
                        f"Não encontrei 'inputs' nem 'input' em um teste de {json_path}: {item}"
                    )

                if isinstance(raw_inputs, list):
                    args = raw_inputs
                else:
                    args = [raw_inputs]

                # --- Inferir saída esperada ---
                if "output" in item:
                    expected = item["output"]
                elif "expected" in item:
                    expected = item["expected"]
                elif "result" in item:
                    expected = item["result"]
                else:
                    raise KeyError(
                        f"Não encontrei 'output'/'expected'/'result' em um teste de {json_path}: {item}"
                    )

                tests.append(TestCase(args=args, kwargs={}, expected=expected))
                continue

            # Caso 2: lista [inputs, expected]
            if isinstance(item, list) or isinstance(item, tuple):
                if len(item) != 2:
                    raise ValueError(
                        f"Lista de teste inesperada em {json_path}: {item!r}"
                    )

                raw_inputs, expected = item[0], item[1]

                if isinstance(raw_inputs, list):
                    args = raw_inputs
                else:
                    args = [raw_inputs]

                tests.append(TestCase(args=args, kwargs={}, expected=expected))
                continue

            # Se não for nem dict nem lista/tupla, erro.
            raise ValueError(
                f"Item de teste inesperado em {json_path}: {item!r}"
            )

    return tests
