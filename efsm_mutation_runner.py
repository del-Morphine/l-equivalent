from __future__ import annotations

import argparse
import copy
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

from efsm_model import EFSMModel


def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8-sig") as file:
        return json.load(file)


def _dump_json(path: str, payload: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)


def _transition_source(transition: Dict[str, Any]) -> str:
    source = transition.get("src")
    if source is None:
        source = transition.get("source")
    return str(source or "")


def _transition_target(transition: Dict[str, Any]) -> str:
    target = transition.get("dst")
    if target is None:
        target = transition.get("target")
    return str(target or "")


def _set_transition_target(transition: Dict[str, Any], target: str) -> None:
    if "dst" in transition:
        transition["dst"] = target
    if "target" in transition:
        transition["target"] = target
    if "dst" not in transition and "target" not in transition:
        transition["dst"] = target


def _canonical_event(event: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if event is None:
        return None
    symbol = str(event.get("symbol", "") or "")
    params = event.get("params")
    if not isinstance(params, dict):
        params = {}
    return {
        "symbol": symbol,
        "params": copy.deepcopy(params),
    }


def _event_label(event: Optional[Dict[str, Any]]) -> str:
    if event is None:
        return "<none>"
    symbol = str(event.get("symbol", "") or "")
    params = event.get("params") or {}
    if not isinstance(params, dict) or not params:
        return symbol
    rendered = ", ".join(
        f"{key}={json.dumps(value, ensure_ascii=False)}"
        for key, value in params.items()
    )
    return f"{symbol}({rendered})"


@dataclass
class MutantModel:
    id: str
    model: Dict[str, Any]
    mutation: Dict[str, Any]


class EFSMExecutor:
    def __init__(self, raw_model: Dict[str, Any], name: str = "efsm", debug: bool = False):
        self.model = EFSMModel(raw_model or {})
        self.name = name
        self.debug = debug

    def run_input_sequence(
        self,
        input_sequence: List[Dict[str, Any]],
        stop_on_error: bool = True,
    ) -> Dict[str, Any]:
        return self.model.run_input_sequence(
            input_sequence=input_sequence,
            stop_on_error=stop_on_error,
        )


def _collect_model_states(model: Dict[str, Any]) -> List[str]:
    states: List[str] = []
    raw_states = model.get("states") or {}
    if isinstance(raw_states, dict):
        states.extend(str(name) for name in raw_states.keys())
    elif isinstance(raw_states, list):
        for item in raw_states:
            if isinstance(item, str):
                states.append(item)
            elif isinstance(item, dict):
                name = item.get("id") or item.get("name") or item.get("state")
                if name is not None:
                    states.append(str(name))

    for transition in model.get("transitions") or []:
        if not isinstance(transition, dict):
            continue
        source = _transition_source(transition)
        target = _transition_target(transition)
        if source:
            states.append(source)
        if target:
            states.append(target)

    return list(dict.fromkeys(states))


def _collect_output_symbols(model: Dict[str, Any]) -> List[str]:
    symbols: List[str] = []
    for transition in model.get("transitions") or []:
        if not isinstance(transition, dict):
            continue
        output = transition.get("output") or {}
        if not isinstance(output, dict):
            continue
        symbol = output.get("symbol")
        if symbol is None:
            continue
        symbols.append(str(symbol))
    return list(dict.fromkeys(symbols))


def generate_mutants(
    base_model: Dict[str, Any],
    mutation_types: Iterable[str],
    max_mutants: Optional[int] = None,
) -> List[MutantModel]:
    mutation_kinds = set(str(kind).strip().lower() for kind in mutation_types)
    transitions = base_model.get("transitions") or []
    states = _collect_model_states(base_model)
    output_symbols = _collect_output_symbols(base_model)

    mutants: List[MutantModel] = []
    for transition_index, transition in enumerate(transitions):
        if not isinstance(transition, dict):
            continue
        source = _transition_source(transition)
        target = _transition_target(transition)
        input_symbol = str(((transition.get("input") or {}).get("symbol", "") or ""))
        output_symbol = str(((transition.get("output") or {}).get("symbol", "") or ""))

        if "target" in mutation_kinds:
            for new_target in states:
                if not new_target or new_target == target:
                    continue
                mutant_model = copy.deepcopy(base_model)
                mutant_transition = mutant_model["transitions"][transition_index]
                _set_transition_target(mutant_transition, new_target)
                mutants.append(
                    MutantModel(
                        id=f"mutant_{len(mutants):04d}",
                        model=mutant_model,
                        mutation={
                            "type": "target_state",
                            "transition_index": transition_index,
                            "source": source,
                            "input_symbol": input_symbol,
                            "from": target,
                            "to": new_target,
                        },
                    )
                )

        if "output" in mutation_kinds:
            for new_symbol in output_symbols:
                if new_symbol == output_symbol:
                    continue
                mutant_model = copy.deepcopy(base_model)
                mutant_transition = mutant_model["transitions"][transition_index]
                output = mutant_transition.get("output")
                if not isinstance(output, dict):
                    output = {}
                    mutant_transition["output"] = output
                output["symbol"] = new_symbol
                mutants.append(
                    MutantModel(
                        id=f"mutant_{len(mutants):04d}",
                        model=mutant_model,
                        mutation={
                            "type": "output_symbol",
                            "transition_index": transition_index,
                            "source": source,
                            "input_symbol": input_symbol,
                            "from": output_symbol,
                            "to": new_symbol,
                        },
                    )
                )

    if max_mutants is not None and max_mutants >= 0:
        mutants = mutants[:max_mutants]

    for index, mutant in enumerate(mutants):
        mutant.id = f"mutant_{index:04d}"
    return mutants


def load_tests(path: str) -> List[Dict[str, Any]]:
    payload = _load_json(path)
    if isinstance(payload, dict):
        raw_tests = payload.get("sequences")
        if raw_tests is None:
            raw_tests = payload.get("tests")
    elif isinstance(payload, list):
        raw_tests = payload
    else:
        raw_tests = None

    if not isinstance(raw_tests, list):
        raise ValueError("Unsupported tests file format: expected {'sequences': [...]} or a list")

    tests: List[Dict[str, Any]] = []
    for index, raw_test in enumerate(raw_tests):
        if not isinstance(raw_test, dict):
            continue
        test_name = str(raw_test.get("name") or f"test_{index}")
        input_sequence = raw_test.get("input_sequence") or []
        expected_output_sequence = (
            raw_test.get("output_sequence")
            if raw_test.get("output_sequence") is not None
            else raw_test.get("expected_output_sequence")
        )
        if expected_output_sequence is None:
            expected_output_sequence = []

        tests.append(
            {
                "name": test_name,
                "input_sequence": copy.deepcopy(input_sequence),
                "expected_output_sequence": copy.deepcopy(expected_output_sequence),
            }
        )
    return tests


def _compare_output_sequences(
    expected: List[Dict[str, Any]],
    actual: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    max_len = max(len(expected), len(actual))
    for index in range(max_len):
        exp = _canonical_event(expected[index]) if index < len(expected) else None
        act = _canonical_event(actual[index]) if index < len(actual) else None
        if exp != act:
            return {
                "step_index": index,
                "expected_output": exp,
                "actual_output": act,
                "reason": "expected_output_mismatch",
            }
    return None


def _build_divergence(
    reason: str,
    step_index: int,
    reference_step: Optional[Dict[str, Any]],
    mutant_step: Optional[Dict[str, Any]],
    reference_run: Dict[str, Any],
    mutant_run: Dict[str, Any],
) -> Dict[str, Any]:
    input_event = None
    if mutant_step and mutant_step.get("input_event") is not None:
        input_event = copy.deepcopy(mutant_step.get("input_event"))
    elif reference_step and reference_step.get("input_event") is not None:
        input_event = copy.deepcopy(reference_step.get("input_event"))

    return {
        "reason": reason,
        "step_index": step_index,
        "input_event": input_event,
        "reference_output": copy.deepcopy(reference_step.get("output_event")) if reference_step else None,
        "mutant_output": copy.deepcopy(mutant_step.get("output_event")) if mutant_step else None,
    }


def compare_reference_and_mutant(
    reference_run: Dict[str, Any],
    mutant_run: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """
    Compare only the output sequences (including errors) of reference and mutant.
    Returns divergence if outputs differ at any step, otherwise None.
    """
    reference_steps = reference_run.get("steps", []) or []
    mutant_steps = mutant_run.get("steps", []) or []

    max_len = max(len(reference_steps), len(mutant_steps))
    for step_index in range(max_len):
        reference_step = reference_steps[step_index] if step_index < len(reference_steps) else None
        mutant_step = mutant_steps[step_index] if step_index < len(mutant_steps) else None

        # Если один из шагов отсутствует (разная длина), это уже расхождение
        if reference_step is None or mutant_step is None:
            return _build_divergence(
                reason="output_mismatch",  # разная длина последовательностей
                step_index=step_index,
                reference_step=reference_step,
                mutant_step=mutant_step,
                reference_run=reference_run,
                mutant_run=mutant_run,
            )

        # Получаем выходные события (None если ошибка)
        reference_output = _canonical_event(reference_step.get("output_event"))
        mutant_output = _canonical_event(mutant_step.get("output_event"))

        if reference_output != mutant_output:
            return _build_divergence(
                reason="output_mismatch",
                step_index=step_index,
                reference_step=reference_step,
                mutant_step=mutant_step,
                reference_run=reference_run,
                mutant_run=mutant_run,
            )

        # Если оба выхода совпадают, но один из шагов имеет ошибку, а другой нет — это уже расхождение:
        # (ошибка приводит к None, поэтому предыдущая проверка уже поймает различие),
        # но если ошибка в одном из них, а выход None, то сравнение уже даст неравенство.
        # Поэтому доп проверку пропуск.
        pass

    # Если все шаги совпали, но итоговый статус разный (например, reference успешен, mutant упал на последнем шаге)
    # В текущей реализации такого быть не может, потому что если мутант упал, то на шаге ошибки выход будет None,
    # и сравнение уже зафиксирует расхождение. Поэтому оставляем только проверку по шагам.
    return None


def _ensure_tests_have_names(tests: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    for index, test in enumerate(tests):
        test["name"] = str(test.get("name") or f"test_{index}")
    return tests


def _save_mutant_models(
    output_dir: str,
    original_model: Dict[str, Any],
    mutants: List[MutantModel],
) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    original_path = os.path.join(output_dir, "original_efsm.json")
    _dump_json(original_path, original_model)

    saved_mutants: List[Dict[str, Any]] = []
    for mutant in mutants:
        model_path = os.path.join(output_dir, f"{mutant.id}.json")
        _dump_json(model_path, mutant.model)
        saved_mutants.append(
            {
                "id": mutant.id,
                "path": os.path.abspath(model_path),
            }
        )
    return {
        "original_path": os.path.abspath(original_path),
        "mutants": saved_mutants,
    }


def run_mutation_campaign(
    model: Dict[str, Any],
    tests: List[Dict[str, Any]],
    mutants: List[MutantModel],
    stop_on_first_failure_per_mutant: bool,
    debug: bool,
) -> Dict[str, Any]:
    tests = _ensure_tests_have_names(tests)
    reference_executor = EFSMExecutor(model, name="reference", debug=debug)

    # Запускаем эталон и проверяем соответствие ожидаемым выходам из тестов
    reference_runs: Dict[str, Dict[str, Any]] = {}
    reference_expected_mismatches: List[Dict[str, Any]] = []
    for test in tests:
        test_name = test["name"]
        reference_run = reference_executor.run_input_sequence(test.get("input_sequence") or [])
        reference_runs[test_name] = reference_run
        expected_output_sequence = test.get("expected_output_sequence") or []
        mismatch = _compare_output_sequences(
            expected_output_sequence,
            reference_run.get("output_sequence") or [],
        )
        if mismatch is not None:
            reference_expected_mismatches.append(
                {
                    "test_name": test_name,
                    **mismatch,
                }
            )

    mutant_reports: List[Dict[str, Any]] = []
    killed_mutants = 0

    for mutant in mutants:
        executor = EFSMExecutor(mutant.model, name=mutant.id, debug=debug)
        failed_tests: List[str] = []
        first_failure: Optional[Dict[str, Any]] = None

        for test in tests:
            test_name = test["name"]
            reference_run = reference_runs[test_name]
            mutant_run = executor.run_input_sequence(test.get("input_sequence") or [])
            divergence = compare_reference_and_mutant(reference_run, mutant_run)
            if divergence is None:
                continue

            failed_tests.append(test_name)
            if first_failure is None:
                first_failure = {
                    "test_name": test_name,
                    **divergence,
                }
            if stop_on_first_failure_per_mutant:
                break

        survived = len(failed_tests) == 0
        if not survived:
            killed_mutants += 1

        mutant_reports.append(
            {
                "id": mutant.id,
                "mutation": copy.deepcopy(mutant.mutation),
                "survived": survived,
                "killed_by_tests": failed_tests,
                "num_failed_tests": len(failed_tests),
                "first_failure": first_failure,
            }
        )

    mutation_score = 0.0
    if mutants:
        mutation_score = killed_mutants / len(mutants)

    return {
        "summary": {
            "tests_total": len(tests),
            "mutants_total": len(mutants),
            "mutants_killed": killed_mutants,
            "mutants_survived": len(mutants) - killed_mutants,
            "mutation_score": mutation_score,
            "stop_on_first_failure_per_mutant": stop_on_first_failure_per_mutant,
        },
        "reference": {
            "expected_output_mismatches": reference_expected_mismatches,
            "tests_with_expected_mismatch": len(reference_expected_mismatches),
        },
        "mutants": mutant_reports,
    }


def _print_campaign_summary(report: Dict[str, Any]) -> None:
    summary = report.get("summary", {}) or {}
    print(
        "Mutation campaign:",
        f"tests={summary.get('tests_total', 0)}",
        f"mutants={summary.get('mutants_total', 0)}",
        f"killed={summary.get('mutants_killed', 0)}",
        f"survived={summary.get('mutants_survived', 0)}",
        f"score={summary.get('mutation_score', 0.0):.3f}",
    )

    reference = report.get("reference", {}) or {}
    mismatches = reference.get("expected_output_mismatches") or []
    if mismatches:
        print(f"Reference mismatch vs expected outputs: {len(mismatches)} test(s)")
        for mismatch in mismatches[:5]:
            print(
                "  -",
                mismatch.get("test_name"),
                f"step={mismatch.get('step_index')}",
                f"reason={mismatch.get('reason')}",
                f"expected={_event_label(mismatch.get('expected_output'))}",
                f"actual={_event_label(mismatch.get('actual_output'))}",
            )
        if len(mismatches) > 5:
            print(f"  ... and {len(mismatches) - 5} more")
    else:
        print("Reference outputs are consistent with expected test outputs")

    for mutant in report.get("mutants", []) or []:
        mutation = mutant.get("mutation", {}) or {}
        mutation_descr = (
            f"{mutation.get('type')} "
            f"tr#{mutation.get('transition_index')} "
            f"{mutation.get('from')} -> {mutation.get('to')}"
        )
        if mutant.get("survived"):
            print(f"[SURVIVED] {mutant.get('id')} ({mutation_descr})")
            continue

        first_failure = mutant.get("first_failure") or {}
        print(
            f"[KILLED]   {mutant.get('id')} ({mutation_descr})",
            f"by {first_failure.get('test_name')}",
            f"step={first_failure.get('step_index')}",
            f"reason={first_failure.get('reason')}",
            f"input={_event_label(first_failure.get('input_event'))}",
            f"ref_output={_event_label(first_failure.get('reference_output'))}",
            f"mutant_output={_event_label(first_failure.get('mutant_output'))}",
        )


def _build_default_output_path(model_path: str) -> str:
    base, _ = os.path.splitext(model_path)
    return base + "_mutation_report.json"


def _parse_mutation_types(raw_value: str) -> List[str]:
    allowed = {"target", "output"}
    mutation_types = [item.strip().lower() for item in raw_value.split(",") if item.strip()]
    if not mutation_types:
        raise ValueError("At least one mutation type is required")
    invalid = [item for item in mutation_types if item not in allowed]
    if invalid:
        raise ValueError(f"Unsupported mutation type(s): {', '.join(invalid)}; allowed: target,output")
    return mutation_types


def _cli_main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate EFSM mutants, run tests on reference and mutants, and report "
            "the first output divergence."
        )
    )
    parser.add_argument("model", help="Path to EFSM JSON model")
    parser.add_argument("tests", help="Path to tests JSON file")
    parser.add_argument("-o", "--output", help="Path to report JSON file", default=None)
    parser.add_argument(
        "--mutation-types",
        help="Comma-separated mutation kinds: target,output (default: target,output)",
        default="target,output",
    )
    parser.add_argument(
        "--max-mutants",
        type=int,
        default=None,
        help="Optional limit for number of generated mutants",
    )
    parser.add_argument(
        "--mutants-dir",
        default=None,
        help="Optional directory to save original EFSM + mutant EFSM JSON files",
    )
    parser.add_argument(
        "--stop-on-first-failure-per-mutant",
        action="store_true",
        help="Stop evaluating a mutant right after its first failing test",
    )
    parser.add_argument("--debug", action="store_true", help="Enable debug logs")
    args = parser.parse_args()

    model_path = args.model
    tests_path = args.tests
    output_path = args.output or _build_default_output_path(model_path)
    mutation_types = _parse_mutation_types(args.mutation_types)

    model = _load_json(model_path)
    tests = load_tests(tests_path)
    mutants = generate_mutants(
        model,
        mutation_types=mutation_types,
        max_mutants=args.max_mutants,
    )

    report = run_mutation_campaign(
        model=model,
        tests=tests,
        mutants=mutants,
        stop_on_first_failure_per_mutant=args.stop_on_first_failure_per_mutant,
        debug=args.debug,
    )
    report["settings"] = {
        "model_path": os.path.abspath(model_path),
        "tests_path": os.path.abspath(tests_path),
        "output_path": os.path.abspath(output_path),
        "mutation_types": mutation_types,
        "max_mutants": args.max_mutants,
    }

    if args.mutants_dir:
        saved_models = _save_mutant_models(args.mutants_dir, model, mutants)
        report["saved_models"] = saved_models

    _dump_json(output_path, report)
    _print_campaign_summary(report)
    print(f"Wrote mutation report to {os.path.abspath(output_path)}")


if __name__ == "__main__":
    _cli_main()