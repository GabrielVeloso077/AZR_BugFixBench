# bugfixbench/runner.py

from __future__ import annotations

import random
from typing import Callable, Dict, List, Tuple

from .env import BugFixBenchEnvironment


import requests
import os

def call_model(prompt: str) -> str:
    url = "https://api.deepinfra.com/v1/openai/chat/completions"
    token = os.getenv("DEEPINFRA_TOKEN")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}",
    }

    payload = {
        "model": "deepseek-ai/DeepSeek-R1",   # ou outro modelo OpenAI-style
        "messages": [
            {"role": "system", "content": "You are a Python bug-fixing assistant."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "max_tokens": 4096,
    }

    resp = requests.post(url, headers=headers, json=payload, timeout=60)
    resp.raise_for_status()

    content = resp.json()["choices"][0]["message"]["content"]
    return content


def evaluate_pass_at_1(
    env: BugFixBenchEnvironment,
    problems: List[str],
    rng_seed: int = 0,
) -> Dict[str, Tuple[bool, str | None]]:
    """
    Roda UMA tentativa (pass@1) para cada problema em `problems`.

    Retorna um dict:
        {problem_name: (ok, msg)}
    """
    random.seed(rng_seed)
    results: Dict[str, Tuple[bool, str | None]] = {}

    for name in problems:
        print("\n" + "#" * 80)
        print(f"# Problem: {name}")
        print("#" * 80 + "\n")

        prompt = env.build_prompt(name)
        completion = call_model(prompt)

        ok, msg = env.evaluate_output(name, completion)
        results[name] = (ok, msg)

        print(f"\nResult for {name}: {'PASS' if ok else 'FAIL'}")
        if msg:
            print(f"Detail: {msg}")

    return results


def summarize_results(results: Dict[str, Tuple[bool, str | None]]) -> None:
    """
    Imprime um resumo tipo LiveCodeBench: quantos passaram / quantos falharam.
    """
    total = len(results)
    passed = sum(1 for (ok, _) in results.values() if ok)
    failed = total - passed

    print("\n" + "=" * 80)
    print("BugFixBench (QuixBugs) — Summary")
    print("=" * 80)
    print(f"Total problems: {total}")
    print(f"Passed:         {passed}")
    print(f"Failed:         {failed}")
    if total > 0:
        print(f"Pass@1:         {passed / total:.3f}")
    print("=" * 80 + "\n")

def main():
    env = BugFixBenchEnvironment(max_examples_per_problem=3)
    all_names = env.problem_names

    subset_size = min(5, len(all_names))
    problems = sorted(random.sample(all_names, subset_size))

    print("Selected problems:", problems)

    results = evaluate_pass_at_1(env, problems)
    summarize_results(results)


if __name__ == "__main__":
    main()
