from pathlib import Path
import argparse
import json
import re

import pandas as pd
from tqdm import tqdm

from absolute_zero_reasoner.data_construction.prompts import get_code_problem_predictor_prompt
from absolute_zero_reasoner.data_construction.process_data import instruction_following
from absolute_zero_reasoner.rewards.code_reward import format_python_code

from evaluation.code_eval.coding.bugfixbench.env import BugFixBenchEnvironment
from evaluation.code_eval.coding.bugfixbench.quixbugs_loader import TestCase


def format_tests_for_reward(testcases):
    """
    Transforma os TestCase de QuixBugs em um formato serializável
    para ser consumido como reward_model.
    """
    out = []
    for t in testcases:
        out.append({
            "args": t.args,
            "kwargs": t.kwargs,
            "expected": t.expected,
        })
    return out


def build_prompt(entry_func, buggy_code, tests):
    """
    BugFixBench prompt no mesmo estilo do pipeline do AZR:
    usa instruction_following.format(), get_code_problem_predictor_prompt, etc.
    """

    # Monta I/O examples simples igual CruxEval/LCB, mas a partir dos testes
    examples = []
    for t in tests[:3]:  # limitar a 3 igual env padrão
        call = f"{entry_func}({', '.join(map(repr, t.args))})"
        examples.append(f"Input: {call}\nOutput: {repr(t.expected)}")

    examples_block = "\n\n".join(examples) if examples else "(no examples)"

    prompt = get_code_problem_predictor_prompt(
        'code_i',
        buggy_code,
        "",           # input no estilo cruxeval não existe aqui
        examples_block  # ground truth textual colocamos apenas como "exemplos"
    )

    formatted = instruction_following.format(prompt)
    return formatted


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_length", type=int, default=-1)
    parser.add_argument(
        "--output_path",
        type=str,
        default="data/bugfixbench/bugfixbench_train.parquet",
        help="Onde salvar o parquet final"
    )
    args = parser.parse_args()

    # Instancia o ambiente
    env = BugFixBenchEnvironment(max_examples_per_problem=3)

    output_data = []

    print("Carregando BugFixBench (QuixBugs)...")
    for name in tqdm(env.problem_names, desc="Processing BugFixBench"):
        example = env.get_example(name)

        # Código buggy original
        with open(example.problem.buggy_source_path, "r", encoding="utf-8") as f:
            buggy_code = f.read()
        buggy_code = format_python_code(buggy_code)

        # Testes (reward supervision)
        tests_serializable = format_tests_for_reward(example.tests)

        # Montar prompt estilo AZR
        prompt = build_prompt(
            entry_func=example.problem.entry_func,
            buggy_code=buggy_code,
            tests=example.tests
        )

        output_data.append({
            "data_source": "bugfixbench",
            "prompt": [{
                "role": "user",
                "content": prompt
            }],
            "problem": buggy_code,
            "ability": "code",
            "reward_model": {
                "style": "bugfixbench",   
                "tests": tests_serializable,
                "entry_func": example.problem.entry_func
            },
            "extra_info": {
                "benchmark": "bugfixbench",
                "problem_name": name,
                "entry_func": example.problem.entry_func,
                "metric": "bugfix_pass",
                "split": "train"
            }
        })

    df = pd.DataFrame(output_data)

    if args.max_length > 0:
        df = df.iloc[:args.max_length]

    out = Path(args.output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)

    print(f"✔ BugFixBench convertido e salvo em: {out}")
