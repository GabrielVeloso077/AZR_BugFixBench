# bugfixbench/sandbox.py

from __future__ import annotations

import signal
import threading
from dataclasses import dataclass
from typing import Any, List, Tuple, Optional

from .quixbugs_loader import TestCase


class TimeoutError(Exception):
    """Erro usado para indicar estouro de tempo de execução."""
    pass

# =========================
def _timeout_unix(seconds: float):
    """Timeout baseado em signal.SIGALRM (Unix)."""

    def decorator(fn):
        def handler(signum, frame):
            raise TimeoutError(f"Execution timed out after {seconds} seconds")

        def wrapper(*args, **kwargs):
            old_handler = signal.signal(signal.SIGALRM, handler)
            signal.setitimer(signal.ITIMER_REAL, seconds)
            try:
                return fn(*args, **kwargs)
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, old_handler)

        return wrapper

    return decorator


def _timeout_thread(seconds: float):
    """Timeout baseado em thread (fallback p/ Windows ou ambientes sem SIGALRM)."""

    def decorator(fn):
        def wrapper(*args, **kwargs):
            result = {}
            error = {}

            def target():
                try:
                    result["value"] = fn(*args, **kwargs)
                except BaseException as e:  # noqa: BLE001
                    error["exc"] = e

            t = threading.Thread(target=target, daemon=True)
            t.start()
            t.join(seconds)
            if t.is_alive():
                raise TimeoutError(f"Execution timed out after {seconds} seconds")
            if "exc" in error:
                raise error["exc"]
            return result.get("value")

        return wrapper

    return decorator


def with_timeout(seconds: float):
    """
    Decorator genérico: usa SIGALRM quando disponível, caso contrário thread.
    """
    if hasattr(signal, "SIGALRM"):
        return _timeout_unix(seconds)
    return _timeout_thread(seconds)

# =========================

def _float_equal(a: float, b: float, eps: float = 1e-6) -> bool:
    return abs(a - b) <= eps


def _deep_equal(expected: Any, actual: Any) -> bool:
    """
    Comparação "robusta" para resultados de QuixBugs:
    - trata floats com tolerância
    - lida com listas/tuplas/dicts recursivamente
    - caso geral: usa ==
    """
    # Floats
    if isinstance(expected, float) and isinstance(actual, float):
        return _float_equal(expected, actual)

    # List / tuple
    if isinstance(expected, (list, tuple)) and isinstance(actual, (list, tuple)):
        if len(expected) != len(actual):
            return False
        return all(_deep_equal(e, a) for e, a in zip(expected, actual))

    # Dict
    if isinstance(expected, dict) and isinstance(actual, dict):
        if expected.keys() != actual.keys():
            return False
        return all(_deep_equal(expected[k], actual[k]) for k in expected.keys())

    # Caso geral
    return expected == actual


def run_bugfix_candidate_inproc(
    candidate_source: str,
    entry_func: str,
    tests: List[TestCase],
    timeout: float = 2.0,
) -> Tuple[bool, Optional[str]]:
    """
    Executa o código corrigido em memória, chama a função `entry_func`
    para todos os `tests` e verifica se o resultado bate com `expected`.

    Retorna:
        (ok, error_msg)
        ok = True  -> todos os testes passaram
        ok = False -> algum teste falhou / lançou exceção / timeout
        error_msg  -> string descritiva ou None se sucesso
    """

    @with_timeout(timeout)
    def _run_all_tests() -> Tuple[bool, Optional[str]]:
        # Namespace isolado pra exec do código do modelo.
        glb: dict = {}
        loc: dict = {}

        try:
        # DEBUG :           
            print("===== CANDIDATE SOURCE BEGIN =====")
            print(candidate_source)
            print("===== CANDIDATE SOURCE END =====")

            exec(candidate_source, glb, loc)
        except Exception as e:  # noqa: BLE001
            return False, f"CompileError: {type(e).__name__}: {e}"


        # Recupera a função de entrada.
        fn = loc.get(entry_func) or glb.get(entry_func)
        if not callable(fn):
            return False, f"Entry function '{entry_func}' not found or not callable"

        # Roda todos os testes.
        for i, test in enumerate(tests):
            try:
                result = fn(*test.args, **test.kwargs)
            except Exception as e:  # noqa: BLE001
                return False, f"RuntimeError (test #{i}): {type(e).__name__}: {e}"

            if not _deep_equal(test.expected, result):
                return False, (
                    f"WrongAnswer (test #{i}): expected={test.expected!r}, "
                    f"got={result!r}"
                )

        return True, None

    try:
        ok, msg = _run_all_tests()
        return ok, msg
    except TimeoutError as e:
        return False, f"TimeoutError: {e}"
    except Exception as e:  # noqa: BLE001
        # Caso extremo: erro inesperado no próprio sandbox.
        return False, f"SandboxError: {type(e).__name__}: {e}"
# =========================