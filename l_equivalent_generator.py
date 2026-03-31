from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import copy
from collections import deque
import json
import os

from efsm_model import EFSMModel
from fsm_model import ConcreteSymbol, FSMTransition, FiniteStateMachine
from predicate_solver_z3 import create_predicate_solver


class LEquivalentGenerator:
    def __init__(
        self,
        efsm_model: Dict[str, Any],
        debug: bool = False,
        **_ignored: Any,
    ):
        self.efsm_model = EFSMModel(efsm_model or {})
        self.debug = debug
        self.solver = create_predicate_solver(
            step_config=self.efsm_model.step_config,
            debug=debug,
        )

    def _dbg(self, *args, **kwargs):
        if self.debug:
            print("[LEquivalentGenerator]", *args, **kwargs)

    @staticmethod
    def _transition_source(transition: Dict[str, Any]) -> Any:
        return transition.get("src") or transition.get("source")

    @staticmethod
    def _transition_target(transition: Dict[str, Any]) -> Any:
        return transition.get("dst") or transition.get("target")

    def _build_l_equivalent_fsm(self, l_value: int) -> FiniteStateMachine:
        if l_value < 0:
            raise ValueError("l_value must be non-negative")

        automaton = FiniteStateMachine()
        root_configuration = self.efsm_model.initial_configuration()
        root_id = automaton.add_state(root_configuration, depth=0)

        shortest_depth: Dict[str, int] = {root_id: 0}
        queue = deque([(root_id, root_configuration, 0)])
        while queue:
            state_id, configuration, depth = queue.popleft()
            if depth >= l_value:
                continue
            if depth != shortest_depth.get(state_id):
                continue

            for transition in self.efsm_model.transitions_from(configuration.state):
                params_domain = transition.params_domain()
                predicate = transition.predicate

                try:
                    solved_params = self.solver.solve_predicate(
                        predicate,
                        copy.deepcopy(configuration.variables),
                        params_domain,
                        list(params_domain.keys()) if params_domain else None,
                    )
                except Exception as exc:
                    self._dbg("Predicate solving failed:", exc, predicate)
                    solved_params = None

                if solved_params is None:
                    continue

                applied = self.efsm_model.apply_transition(
                    configuration=configuration,
                    transition=transition,
                    input_params=solved_params,
                    check_predicate=True,
                )
                if applied is None:
                    continue

                next_configuration = applied["next_configuration"]
                target_id = automaton.add_state(next_configuration, depth=depth + 1)

                input_symbol = ConcreteSymbol(
                    name=transition.input_symbol,
                    params=copy.deepcopy(solved_params or {}),
                )
                output_symbol = ConcreteSymbol(
                    name=(applied["output_event"] or {}).get("symbol", ""),
                    params=copy.deepcopy((applied["output_event"] or {}).get("params", {}) or {}),
                )

                automaton.add_transition(
                    source=state_id,
                    target=target_id,
                    depth=depth,
                    predicate=predicate,
                    raw_transition=transition.raw_transition,
                    input_symbol=input_symbol,
                    output_symbol=output_symbol,
                    source_vars=configuration.variables,
                    target_vars=next_configuration.variables,
                )

                candidate_depth = depth + 1
                known_depth = shortest_depth.get(target_id)
                if candidate_depth < l_value and (known_depth is None or candidate_depth < known_depth):
                    shortest_depth[target_id] = candidate_depth
                    queue.append((target_id, next_configuration, candidate_depth))

        return automaton

    def generate_l_equivalent(self, l_value: int) -> Dict[str, Any]:
        return self._build_l_equivalent_fsm(l_value).to_dict(height=l_value)

    @staticmethod
    def _configuration_trace(
        automaton: FiniteStateMachine,
        path: List[FSMTransition],
    ) -> List[Dict[str, Any]]:
        if automaton.initial_state_id is None:
            return []

        trace = [automaton.states[automaton.initial_state_id].configuration.to_dict()]
        for transition in path:
            trace.append(automaton.states[transition.target].configuration.to_dict())
        return trace

    def _path_to_test_case(
        self,
        automaton: FiniteStateMachine,
        path: List[FSMTransition],
        index: int,
    ) -> Dict[str, Any]:
        last_transition = path[-1]
        raw_last = last_transition.raw_transition or {}
        covered = [
            (
                f"{self._transition_source(transition.raw_transition) or '?'} -> "
                f"{self._transition_target(transition.raw_transition) or '?'} : "
                f"{(transition.raw_transition.get('input') or {}).get('symbol', '')}"
            )
            for transition in path
        ]

        return {
            "name": f"test_{index}",
            "length": len(path),
            "covered_transition": (
                f"{self._transition_source(raw_last) or '?'} -> "
                f"{self._transition_target(raw_last) or '?'} : "
                f"{(raw_last.get('input') or {}).get('symbol', '')}"
            ),
            "covered_transitions": covered,
            "input_sequence": [transition.input_symbol.to_sequence_dict() for transition in path],
            "expected_output_sequence": [transition.output_symbol.to_sequence_dict() for transition in path],
            "monolithic_input_sequence": [transition.input_symbol.encoded() for transition in path],
            "monolithic_output_sequence": [transition.output_symbol.encoded() for transition in path],
            "transition_path": [transition.id for transition in path],
            "configuration_trace": self._configuration_trace(automaton, path),
        }

    def _transition_priority(
        self,
        automaton: FiniteStateMachine,
        transition: FSMTransition,
        uncovered: set,
    ) -> Tuple[int, int, str, str, str]:
        target_depth = automaton.states[transition.target].depth
        return (
            0 if transition.id in uncovered else 1,
            -target_depth,
            transition.input_symbol.encoded(),
            transition.output_symbol.encoded(),
            transition.id,
        )

    @staticmethod
    def _trim_path_to_last_uncovered(
        path: List[FSMTransition],
        uncovered: set,
    ) -> List[FSMTransition]:
        last_uncovered_index = -1
        for index, transition in enumerate(path):
            if transition.id in uncovered:
                last_uncovered_index = index

        if last_uncovered_index < 0:
            return []
        return list(path[: last_uncovered_index + 1])

    @staticmethod
    def _path_new_transition_ids(
        path: List[FSMTransition],
        uncovered: set,
    ) -> List[str]:
        seen: set = set()
        ordered: List[str] = []
        for transition in path:
            if transition.id in uncovered and transition.id not in seen:
                seen.add(transition.id)
                ordered.append(transition.id)
        return ordered

    def _find_best_covering_path(
        self,
        automaton: FiniteStateMachine,
        l_value: int,
        uncovered: set,
    ) -> List[FSMTransition]:
        if automaton.initial_state_id is None or l_value <= 0:
            return []

        best_path: List[FSMTransition] = []
        best_score: Optional[Tuple[int, int, Tuple[str, ...]]] = None

        def consider(path: List[FSMTransition]) -> None:
            nonlocal best_path, best_score
            trimmed = self._trim_path_to_last_uncovered(path, uncovered)
            if not trimmed:
                return

            new_ids = self._path_new_transition_ids(trimmed, uncovered)
            if not new_ids:
                return

            score = (
                len(new_ids),
                -len(trimmed),
                tuple(transition.id for transition in trimmed),
            )
            if best_score is None or score > best_score:
                best_score = score
                best_path = list(trimmed)

        def dfs(state_id: str, remaining_depth: int, path: List[FSMTransition]) -> None:
            consider(path)
            if remaining_depth <= 0:
                return

            outgoing = sorted(
                automaton.outgoing(state_id),
                key=lambda transition: self._transition_priority(automaton, transition, uncovered),
            )
            for transition in outgoing:
                path.append(transition)
                dfs(transition.target, remaining_depth - 1, path)
                path.pop()

        dfs(automaton.initial_state_id, l_value, [])
        return best_path

    @staticmethod
    def _serialize_test_case(test_case: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "input_sequence": copy.deepcopy(test_case.get("input_sequence", [])),
            "output_sequence": copy.deepcopy(test_case.get("expected_output_sequence", [])),
            "configuration_trace": copy.deepcopy(test_case.get("configuration_trace", [])),
        }

    @staticmethod
    def _transition_set_for_test(test_case: Dict[str, Any]) -> set:
        return set(test_case.get("transition_path", []) or [])

    @staticmethod
    def _io_signature(test_case: Dict[str, Any]) -> Tuple[str, str]:
        return (
            json.dumps(test_case.get("input_sequence", []), ensure_ascii=False, sort_keys=True),
            json.dumps(test_case.get("expected_output_sequence", []), ensure_ascii=False, sort_keys=True),
        )

    @staticmethod
    def _is_strict_prefix(shorter: List[str], longer: List[str]) -> bool:
        if len(shorter) >= len(longer):
            return False
        return longer[: len(shorter)] == shorter

    def _prune_prefix_tests(self, tests: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if len(tests) <= 1:
            return tests

        paths = [list(test_case.get("transition_path", []) or []) for test_case in tests]
        keep = [True for _ in tests]
        for i, short_path in enumerate(paths):
            if not keep[i]:
                continue
            for j, long_path in enumerate(paths):
                if i == j or not keep[j]:
                    continue
                if self._is_strict_prefix(short_path, long_path):
                    keep[i] = False
                    break

        return [tests[index] for index, marker in enumerate(keep) if marker]

    @staticmethod
    def _renumber_tests(tests: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        for index, test_case in enumerate(tests):
            test_case["name"] = f"test_{index}"
            test_case["length"] = len(test_case.get("transition_path", []) or [])
        return tests

    def _prune_duplicate_and_redundant_tests(
        self,
        tests: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        if not tests:
            return []

        # Keep one exact duplicate (same input/output and same transition path).
        deduplicated: List[Dict[str, Any]] = []
        seen_keys: set = set()
        for test_case in tests:
            key = (
                self._io_signature(test_case),
                tuple(test_case.get("transition_path", []) or []),
            )
            if key in seen_keys:
                continue
            seen_keys.add(key)
            deduplicated.append(test_case)

        deduplicated = self._prune_prefix_tests(deduplicated)
        if len(deduplicated) <= 1:
            return self._renumber_tests(deduplicated)

        required_coverage: set = set()
        coverage_by_test: List[set] = []
        for test_case in deduplicated:
            covered = self._transition_set_for_test(test_case)
            coverage_by_test.append(covered)
            required_coverage.update(covered)

        kept_indices = list(range(len(deduplicated)))
        changed = True
        while changed:
            changed = False
            for index in list(kept_indices):
                remaining = [i for i in kept_indices if i != index]
                if not remaining:
                    continue
                remaining_coverage: set = set()
                for other in remaining:
                    remaining_coverage.update(coverage_by_test[other])
                if required_coverage.issubset(remaining_coverage):
                    kept_indices.remove(index)
                    changed = True
                    break

        optimized = [deduplicated[index] for index in kept_indices]
        return self._renumber_tests(optimized)

    def generate_test_sequences(self, l_value: int, max_tests: int = 500) -> List[Dict[str, Any]]:
        automaton = self._build_l_equivalent_fsm(l_value)
        if automaton.initial_state_id is None or not automaton.transitions:
            return []

        uncovered = set(automaton.transitions.keys())
        tests: List[Dict[str, Any]] = []

        while uncovered and len(tests) < max_tests:
            candidate_path = self._find_best_covering_path(automaton, l_value, uncovered)
            newly_covered = self._path_new_transition_ids(candidate_path, uncovered)
            if not candidate_path or not newly_covered:
                break

            test_case = self._path_to_test_case(automaton, candidate_path, len(tests))
            tests.append(test_case)

            for transition_id in newly_covered:
                uncovered.discard(transition_id)

        return self._prune_duplicate_and_redundant_tests(tests)


def _cli_main():
    import argparse

    parser = argparse.ArgumentParser(description="Generate L-equivalent tests for an EFSM JSON model")
    parser.add_argument("input", help="Input EFSM model JSON file")
    parser.add_argument("-o", "--output", help="Output JSON file for tests (default: input_tests.json)", default=None)
    parser.add_argument("-l", "--lvalue", help="L depth (default: 3)", type=int, default=3)
    parser.add_argument("--max-tests", help="Max tests generated (default: 500)", type=int, default=500)
    parser.add_argument("--debug", help="Enable debug prints", action="store_true")
    args = parser.parse_args()

    input_path = args.input
    output_path = args.output or (os.path.splitext(input_path)[0] + "_tests.json")

    with open(input_path, "r", encoding="utf-8-sig") as file:
        model = json.load(file)

    generator = LEquivalentGenerator(
        model,
        debug=args.debug,
    )
    tests = generator.generate_test_sequences(args.lvalue, max_tests=args.max_tests)
    result: Dict[str, Any] = {
        "sequences": [generator._serialize_test_case(test_case) for test_case in tests],
    }

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)

    print(f"Wrote {len(tests)} tests to {output_path}")


if __name__ == "__main__":
    _cli_main()
