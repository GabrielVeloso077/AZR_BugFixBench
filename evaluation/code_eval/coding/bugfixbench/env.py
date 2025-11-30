# bugfixbench/env.py

from __future__ import annotations

import textwrap
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .quixbugs_loader import (
    BugFixProblem,
    TestCase,
    discover_quixbugs_programs,
    load_testcases,
)
from .sandbox import run_bugfix_candidate_inproc


FEW_SHOT_EXAMPLE = """\
Here is an example of how to fix a buggy function.

[EXAMPLE 1 - BUGGY]

```python
def add(a, b):
    # BUG: subtracting instead of adding
    return a - b
[EXAMPLE 1 - FIXED]

def add(a, b):
    # FIX: use addition
    return a + b

[EXAMPLE 2 - BUGGY]
def is_even(n):
    # BUG: wrong condition
    return n % 2 == 1

[EXAMPLE 2 - FIXED]

def is_even(n):
    # FIX: correct even check
    return n % 2 == 0

Now you will be given ANOTHER BUGGY function from the benchmark.
You must output ONLY the FIXED Python file for that specific function.
"""

SYSTEM_PROMPT = """\
You are a highly skilled software engineer.
You will be given a BUGGY Python function from the QuixBugs benchmark.
Your task is to FIX the bug and return a VALID Python file.

REQUIREMENTS:
- Keep the same function name and signature.
- Do NOT change the intended behavior described by the examples.
- You may add helper functions if needed.
- Do NOT include any extra top-level code (no prints, no I/O, no test code).
- The file you return must be pure Python code.
- IMPORTANT: Return ONLY the Python code of the fixed file.
  Do NOT return explanations, comments about what you did, Markdown, or backticks.
"""

@dataclass
class BugFixBenchExample:
    """Internal representation of a single example to feed the model."""
    problem: BugFixProblem
    tests: List[TestCase]
    prompt: str


class BugFixBenchEnvironment:
    """
    Simple environment wrapper for BugFixBench (QuixBugs-based).

    Responsibilities:
    - Discover available QuixBugs problems.
    - Build prompts for each buggy program.
    - Evaluate model outputs using sandbox + JSON testcases.
    """

    def __init__(self, max_examples_per_problem: int = 3) -> None:
        """
        Args:
            max_examples_per_problem: how many testcases to show as examples
                                      inside the prompt (for few-shot I/O).
        """
        self.max_examples_per_problem = max_examples_per_problem
        self._problems: List[BugFixProblem] = discover_quixbugs_programs()
        self._examples_cache: Dict[str, BugFixBenchExample] = {}

        if not self._problems:
            raise RuntimeError(
                "No QuixBugs problems discovered. "
                "Check that third_party/quixbugs is present and has "
                "python_programs/ + json_testcases/."
            )


    @property
    def problem_names(self) -> List[str]:
        """List of all available problem names (e.g., ['bitcount', 'bucketsort', ...])."""
        return [p.name for p in self._problems]

    def get_example(self, name: str) -> BugFixBenchExample:
        """
        Return a ready-to-use example (prompt + tests) for a given problem name.
        """
        if name in self._examples_cache:
            return self._examples_cache[name]

        problem = self._find_problem_by_name(name)
        tests = load_testcases(problem.json_tests_path)

        prompt = self._build_prompt(problem, tests)

        example = BugFixBenchExample(problem=problem, tests=tests, prompt=prompt)
        self._examples_cache[name] = example
        return example

    def build_prompt(self, name: str) -> str:
        """Convenience: return only the prompt string for a given problem name."""
        return self.get_example(name).prompt

    def evaluate_output(
        self,
        name: str,
        model_output: str,
        timeout: float = 2.0,
    ) -> Tuple[bool, Optional[str]]:
        """
        Avalia a saída do modelo para um problema.
        """
        example = self.get_example(name)
        entry_func = example.problem.entry_func

        candidate_source = self._extract_candidate_source(model_output, entry_func)

        ok, msg = run_bugfix_candidate_inproc(
            candidate_source=candidate_source,
            entry_func=entry_func,
            tests=example.tests,
            timeout=timeout,
        )
        return ok, msg


    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _find_problem_by_name(self, name: str) -> BugFixProblem:
        for p in self._problems:
            if p.name == name:
                return p
        raise KeyError(f"Unknown problem name: {name!r}")

    def _build_prompt(
        self,
        problem: BugFixProblem,
        tests: List[TestCase],
    ) -> str:
        """
        Build the full text prompt for a given problem:
        - system instructions
        - few-shot examples of bugfix
        - buggy source code of the target problem
        - a few input/output examples extracted from JSON testcases
        """
        with open(problem.buggy_source_path, "r", encoding="utf-8") as f:
            buggy_source = f.read()

        # Build some I/O examples using the first N testcases.
        example_lines: List[str] = []
        for idx, test in enumerate(tests[: self.max_examples_per_problem]):
            call_str = self._format_call(problem.entry_func, test.args, test.kwargs)
            example_lines.append(f"# Example {idx + 1}:")
            example_lines.append(f"# Input:  {call_str}")
            example_lines.append(f"# Output: {repr(test.expected)}")
            example_lines.append("")

        examples_block = "\n".join(example_lines) if example_lines else "# (No examples available)"

        user_content = f"""\
        {SYSTEM_PROMPT}

        {FEW_SHOT_EXAMPLE}

        Now fix the following BUGGY Python file from QuixBugs:

        ```python
        {buggy_source}

        Here are some input/output examples that your FIXED function must satisfy:

        {examples_block}

        Remember: return ONLY the fixed Python file, with NO explanations, NO Markdown and NO backticks.
        """
        user_content = textwrap.dedent(user_content).strip() + "\n"
        return user_content


    @staticmethod
    def _format_call(func_name: str, args: List[Any], kwargs: Dict[str, Any]) -> str:
        """Render a function call as Python code, e.g. bitcount(7) or foo(1, 2, x=3)."""
        arg_strs = [repr(a) for a in args]
        kw_strs = [f"{k}={repr(v)}" for k, v in kwargs.items()]
        all_parts = arg_strs + kw_strs
        return f"{func_name}({', '.join(all_parts)})"

    @staticmethod
    @staticmethod
    def _extract_candidate_source(model_output: str, entry_func: str) -> str:
        """
        Extrai o código Python da saída do modelo.

        Heurística:
        0. Se houver </think>, descartamos TUDO antes dele (DeepSeek-R1 style).
        1. Remove quaisquer tags <think> e </think> restantes.
        2. Se houver bloco ```python ... ```, usa isso.
        3. Senão, se houver bloco ``` ... ```, usa isso.
        4. Senão, procura a primeira linha que começa com `def <entry_func>(`
           e pega daí até o fim.
        5. Se nada disso funcionar, devolve o texto todo.
        """
        # Normaliza quebras de linha
        text = model_output.strip().replace("\r\n", "\n")

        if "</think>" in text:
            # Mantém só o que vem depois do último </think>
            parts = text.split("</think>")
            text = parts[-1].strip()

        text = text.replace("<think>", "").replace("</think>", "")

        def _between(s: str, start: str, end: str) -> Optional[str]:
            i = s.find(start)
            if i == -1:
                return None
            i += len(start)
            j = s.find(end, i)
            if j == -1:
                return None
            return s[i:j]

        block = _between(text, "```python", "```")
        if block is not None:
            return block.strip()

        block = _between(text, "```", "```")
        if block is not None:
            return block.strip()

        lines = text.split("\n")
        start_idx = None
        for i, line in enumerate(lines):
            stripped = line.lstrip()
            if stripped.startswith(f"def {entry_func}("):
                start_idx = i
                break

        if start_idx is not None:
            code = "\n".join(lines[start_idx:])
            return code.strip()

        return text

