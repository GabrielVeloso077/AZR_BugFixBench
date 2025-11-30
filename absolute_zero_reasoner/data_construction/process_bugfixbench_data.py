from pathlib import Path
import argparse
import json

import pandas as pd
from tqdm import tqdm

from absolute_zero_reasoner.rewards.code_reward import format_python_code
from absolute_zero_reasoner.data_construction.prompts import get_code_problem_predictor_prompt

from evaluation.code_eval.coding.bugfixbench.env import BugFixBenchEnvironment
from evaluation.code_eval.coding.bugfixbench.quixbugs_loader import TestCase


def format_tests_for_reward(testcases):
    """
    Converte lista de TestCase em algo serializável pra guardar em ground_truth.
    """
    out = []
    for t in testcases:
        out.append({
            "args": t.args,
            "kwargs": t.kwargs,
            "expected": t.expected,
        })
    return out


def build_bugfix_prompt(entry_func: str, buggy_code: str, tests) -> str:
    """
    Constrói um prompt no estilo dos dados de código do AZR,
    reaproveitando get_code_problem_predictor_prompt.

    Aqui:
      - 'problem'  = código buggy
      - 'input'    = descrição textual com exemplos I/O
      - 'output'   = string vazia (não há única resposta textual)
    """
    examples = []
    for t in tests[:3]:
        call = f"{entry_func}({', '.join(repr(a) for a in t.args)}"
        if t.kwargs:
            kw_str = ", ".join(f"{k}={repr(v)}" for k, v in t.kwargs.items())
            call += (", " if t.args else "") + kw_str
        call += ")"
        examples.append(f"Input:  {call}\nOutput: {repr(t.expected)}")

    examples_block = "\n\n".join(examples) if examples else "(no examples)"

    problem_str = buggy_code
    input_str = (
        "You are given a BUGGY Python function. "
        "The following examples show the correct input/output behavior "
        "that the FIXED function must satisfy.\n\n"
        f"{examples_block}"
    )
    output_str = ""  # não temos uma única saída “gold” textual

    prompt = get_code_problem_predictor_prompt(
        "code_i",
        problem_str,
        input_str,
        output_str,
    )

    # Sem instruction_following: usamos o prompt diretamente
    return prompt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_length", type=int, default=-1)
    parser.add_argument(
        "--output_path",
        type=str,
        default="data/bugfixbench/bugfixbench.parquet",
    )
    args = parser.parse_args()

    env = BugFixBenchEnvironment(max_examples_per_problem=3)

    output_data = []

    for i, name in enumerate(tqdm(env.problem_names, desc="Processing BugFixBench")):
        example = env.get_example(name)

        # Código buggy original
        with open(example.problem.buggy_source_path, "r", encoding="utf-8") as f:
            buggy_code = f.read()
        buggy_code = format_python_code(buggy_code)

        # Testes serializáveis para reward / logging
        tests_serializable = format_tests_for_reward(example.tests)

        # Prompt no estilo code_reason
        formatted_question = build_bugfix_prompt(
            entry_func=example.problem.entry_func,
            buggy_code=buggy_code,
            tests=example.tests,
        )

        output_data.append({
            "data_source": "bugfixbench",
            "prompt": [{
                "role": "user",
                "content": formatted_question,
            }],
            "problem": buggy_code,
            "ability": "code",
            "reward_model": {
                "style": "rule",  # AZR já usa isso em CruxEval/LiveCodeBench
                "ground_truth": {
                    "source": "bugfixbench",
                    "entry_func": example.problem.entry_func,
                    "tests": tests_serializable,
                },
            },
            "extra_info": {
                "split": "train",
                "index": i,
                "benchmark": "bugfixbench",
                "problem_name": name,
                "metric": "bugfix_pass",
                "problem_type": "code_i",
            },
        })

    df = pd.DataFrame(output_data)
    if args.max_length > 0:
        df = df.iloc[:args.max_length]

    # Serializa reward_model como JSON string para evitar problemas de schema no Parquet
    df["reward_model"] = df["reward_model"].apply(json.dumps)

    out_path = Path(args.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path)

    print(f"[BugFixBench] Gerado parquet em: {out_path} (n={len(df)})")
