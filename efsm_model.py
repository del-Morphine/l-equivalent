from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import copy
import re


@dataclass
class EFSMConfiguration:
    state: str
    variables: Dict[str, Any]

    def label(self) -> str:
        serialized = ",".join(
            f"{name}={self.variables.get(name)!s}"
            for name in sorted(self.variables.keys())
        )
        return f"{self.state}[{serialized}]"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "state": self.state,
            "variables": copy.deepcopy(self.variables),
            "label": self.label(),
        }

    def to_legacy(self) -> List[Any]:
        return [self.state, copy.deepcopy(self.variables)]


@dataclass
class EFSMTransition:
    source: str
    target: str
    input_symbol: str
    input_spec: Dict[str, Any]
    predicate: str
    actions: Any
    output_spec: Dict[str, Any]
    raw_transition: Dict[str, Any]
    index: int = -1

    def params_domain(self) -> Dict[str, Any]:
        params_domain: Dict[str, Any] = {}
        params = (self.input_spec or {}).get("params", []) or []

        if isinstance(params, list):
            for item in params:
                if not isinstance(item, dict):
                    continue
                name = item.get("name")
                if not name:
                    continue
                params_domain[name] = {
                    "type": item.get("type", "str"),
                    "domain": item.get("domain", {}) or {},
                }
            return params_domain

        if isinstance(params, dict):
            for name, config in params.items():
                if isinstance(config, str):
                    params_domain[name] = {"type": config, "domain": {}}
                elif isinstance(config, dict):
                    params_domain[name] = {
                        "type": config.get("type", "str"),
                        "domain": config.get("domain", {}) or {},
                    }
        return params_domain


class EFSMModel:
    def __init__(self, raw_model: Optional[Dict[str, Any]] = None):
        self.raw_model = copy.deepcopy(raw_model or {})
        self.states = copy.deepcopy(self.raw_model.get("states") or {})
        self.initial_state = self._resolve_initial_state()
        self.variables = copy.deepcopy(self.raw_model.get("vars") or {})
        self.step_config = copy.deepcopy(self.raw_model.get("step") or {"int": 1, "float": 0.1})
        self.transitions: List[EFSMTransition] = self._parse_transitions(self.raw_model.get("transitions") or [])
        self._transitions_by_source: Dict[str, List[EFSMTransition]] = {}
        for transition in self.transitions:
            self._transitions_by_source.setdefault(transition.source, []).append(transition)

    @staticmethod
    def _transition_source(transition: Dict[str, Any]) -> Any:
        return transition.get("src") or transition.get("source")

    @staticmethod
    def _transition_target(transition: Dict[str, Any]) -> Any:
        return transition.get("dst") or transition.get("target")

    def _resolve_initial_state(self) -> str:
        direct = self.raw_model.get("initial")
        if direct is not None and str(direct).strip():
            return str(direct)

        if isinstance(self.states, dict):
            for state_name, payload in self.states.items():
                if isinstance(payload, dict) and bool(payload.get("is_initial")):
                    return str(state_name)
        return ""

    @staticmethod
    def _coerce_initial_value(var_type: Optional[str], value: Any) -> Any:
        if value is None:
            if var_type == "int":
                return 0
            if var_type == "float":
                return 0.0
            if var_type == "bool":
                return False
            return ""

        if var_type == "int":
            return int(value)
        if var_type == "float":
            return float(value)
        if var_type == "bool":
            if isinstance(value, str):
                return value.strip().lower() in {"1", "true", "yes", "on"}
            return bool(value)
        return value

    def initial_variables(self) -> Dict[str, Any]:
        defaults: Dict[str, Any] = {}
        for name, config in self.variables.items():
            defaults[name] = self._coerce_initial_value(config.get("type"), config.get("init"))
        return defaults

    def initial_configuration(self) -> EFSMConfiguration:
        return EFSMConfiguration(
            state=self.initial_state,
            variables=self.initial_variables(),
        )

    def variable_names(self) -> List[str]:
        return list(self.variables.keys())

    def transitions_from(self, state: str) -> List[EFSMTransition]:
        return list(self._transitions_by_source.get(state, []))

    @staticmethod
    def _normalize_regex_pattern(pattern: str) -> str:
        if "\\\\" not in pattern:
            return pattern
        normalized = pattern.replace("\\\\", "\\")
        try:
            re.compile(normalized)
            return normalized
        except re.error:
            return pattern

    @staticmethod
    def _matches(value: Any, pattern: str) -> bool:
        normalized = EFSMModel._normalize_regex_pattern(str(pattern))
        try:
            return re.fullmatch(normalized, str(value)) is not None
        except re.error:
            return False

    @staticmethod
    def _normalize_input_event(input_event: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        event = input_event or {}
        symbol = str(event.get("symbol", "") or "")
        params = event.get("params")
        if not isinstance(params, dict):
            params = {}
        return {
            "symbol": symbol,
            "params": copy.deepcopy(params),
        }

    @staticmethod
    def normalize_action_statements(actions: Optional[Any]) -> List[str]:
        if not actions:
            return []

        if isinstance(actions, str):
            return [
                statement.strip()
                for statement in actions.split(";")
                if statement.strip()
            ]

        statements: List[str] = []
        if isinstance(actions, list):
            for item in actions:
                if isinstance(item, str):
                    stripped = item.strip()
                    if stripped:
                        statements.append(stripped)
                    continue
                if not isinstance(item, dict):
                    continue
                variable = item.get("variable") or item.get("var") or item.get("name")
                expression = item.get("expression") or item.get("expr") or item.get("value")
                if variable and expression is not None:
                    statements.append(f"{variable} = {expression}")
        return statements

    @staticmethod
    def normalize_output_items(output_spec: Dict[str, Any]) -> List[Tuple[str, Any]]:
        params = (output_spec or {}).get("params", []) or []
        items: List[Tuple[str, Any]] = []

        if isinstance(params, dict):
            for name, config in params.items():
                if isinstance(config, dict):
                    expression = config.get("expression") or config.get("expr") or config.get("value")
                else:
                    expression = config
                items.append((name, expression))
            return items

        if isinstance(params, list):
            for item in params:
                if not isinstance(item, dict):
                    continue
                items.append(
                    (
                        item.get("name"),
                        item.get("expression") or item.get("expr") or item.get("value"),
                    )
                )
        return items

    def predicate_holds(
        self,
        predicate: str,
        state_vars: Dict[str, Any],
        input_params: Dict[str, Any],
    ) -> bool:
        env: Dict[str, Any] = dict(state_vars or {})
        env.update(input_params or {})
        env["re"] = re
        env["matches"] = self._matches
        try:
            return bool(eval(predicate or "True", {}, env))
        except Exception:
            return False

    def execute_actions_and_compute_output(
        self,
        actions: Optional[Any],
        state_vars: Dict[str, Any],
        input_params: Dict[str, Any],
        output_spec: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        env = dict(state_vars or {})
        env.update(input_params or {})

        for statement in self.normalize_action_statements(actions):
            try:
                exec(statement, {}, env)
            except Exception:
                continue

        outputs: Dict[str, Any] = {}
        for name, expression in self.normalize_output_items(output_spec):
            if name is None:
                continue
            if expression is None:
                outputs[name] = None
                continue
            try:
                outputs[name] = eval(expression, {}, env)
            except Exception:
                outputs[name] = None

        next_vars: Dict[str, Any] = {}
        for variable_name in self.variable_names():
            next_vars[variable_name] = env.get(
                variable_name,
                state_vars.get(variable_name) if state_vars else None,
            )
        return next_vars, outputs

    @staticmethod
    def transition_snapshot(transition: EFSMTransition) -> Dict[str, Any]:
        return {
            "index": transition.index,
            "source": transition.source,
            "target": transition.target,
            "input_symbol": transition.input_symbol,
            "predicate": transition.predicate,
            "output_symbol": str((transition.output_spec or {}).get("symbol", "") or ""),
        }

    def apply_transition(
        self,
        configuration: EFSMConfiguration,
        transition: EFSMTransition,
        input_params: Optional[Dict[str, Any]] = None,
        check_predicate: bool = True,
    ) -> Optional[Dict[str, Any]]:
        params = copy.deepcopy(input_params or {})

        if transition.source != configuration.state:
            return None
        if check_predicate and not self.predicate_holds(transition.predicate, configuration.variables, params):
            return None

        next_vars, output_values = self.execute_actions_and_compute_output(
            transition.actions,
            configuration.variables,
            params,
            transition.output_spec,
        )
        output_event = {
            "symbol": str((transition.output_spec or {}).get("symbol", "") or ""),
            "params": copy.deepcopy(output_values),
        }
        next_configuration = EFSMConfiguration(
            state=transition.target,
            variables=copy.deepcopy(next_vars),
        )

        return {
            "transition": transition,
            "transition_snapshot": self.transition_snapshot(transition),
            "input_event": {
                "symbol": transition.input_symbol,
                "params": copy.deepcopy(params),
            },
            "output_event": output_event,
            "source_configuration": configuration,
            "next_configuration": next_configuration,
        }

    def step(self, configuration: EFSMConfiguration, input_event: Dict[str, Any]) -> Dict[str, Any]:
        normalized_input = self._normalize_input_event(input_event)
        symbol = normalized_input["symbol"]
        params = normalized_input["params"]

        for transition in self.transitions_from(configuration.state):
            if transition.input_symbol != symbol:
                continue
            applied = self.apply_transition(
                configuration=configuration,
                transition=transition,
                input_params=params,
                check_predicate=True,
            )
            if applied is None:
                continue
            next_configuration = applied["next_configuration"]
            return {
                "status": "ok",
                "input_event": copy.deepcopy(normalized_input),
                "output_event": copy.deepcopy(applied["output_event"]),
                "state_before": configuration.state,
                "state_after": next_configuration.state,
                "vars_before": copy.deepcopy(configuration.variables),
                "vars_after": copy.deepcopy(next_configuration.variables),
                "transition": copy.deepcopy(applied["transition_snapshot"]),
                "next_configuration": next_configuration,
                "error": None,
            }

        return {
            "status": "error",
            "input_event": copy.deepcopy(normalized_input),
            "output_event": None,
            "state_before": configuration.state,
            "state_after": None,
            "vars_before": copy.deepcopy(configuration.variables),
            "vars_after": None,
            "transition": None,
            "next_configuration": None,
            "error": (
                f"No enabled transition in state '{configuration.state}' for input "
                f"'{symbol}' with params {params}"
            ),
        }

    def run_input_sequence(
        self,
        input_sequence: List[Dict[str, Any]],
        stop_on_error: bool = True,
    ) -> Dict[str, Any]:
        current_configuration = self.initial_configuration()
        steps: List[Dict[str, Any]] = []
        output_sequence: List[Dict[str, Any]] = []
        configuration_trace: List[Dict[str, Any]] = [current_configuration.to_dict()]

        status = "ok"
        error_message: Optional[str] = None
        error_step: Optional[int] = None

        for step_index, input_event in enumerate(input_sequence or []):
            step_result = self.step(current_configuration, input_event)
            next_configuration = step_result.pop("next_configuration")
            step_result["step_index"] = step_index
            steps.append(step_result)

            if step_result["status"] == "ok":
                output_sequence.append(copy.deepcopy(step_result["output_event"]))
                current_configuration = next_configuration
                configuration_trace.append(current_configuration.to_dict())
                continue

            status = "error"
            error_message = step_result.get("error")
            error_step = step_index
            if stop_on_error:
                break

        return {
            "status": status,
            "error_message": error_message,
            "error_step": error_step,
            "output_sequence": output_sequence,
            "steps": steps,
            "configuration_trace": configuration_trace,
            "final_state": current_configuration.state,
            "final_variables": copy.deepcopy(current_configuration.variables),
        }

    def _parse_transitions(self, raw_transitions: List[Dict[str, Any]]) -> List[EFSMTransition]:
        parsed: List[EFSMTransition] = []
        for index, transition in enumerate(raw_transitions):
            if not isinstance(transition, dict):
                continue

            source = self._transition_source(transition)
            target = self._transition_target(transition)
            if source is None or target is None:
                continue

            input_spec = copy.deepcopy(transition.get("input") or {})
            output_spec = copy.deepcopy(transition.get("output") or {})
            parsed.append(
                EFSMTransition(
                    index=index,
                    source=str(source),
                    target=str(target),
                    input_symbol=str(input_spec.get("symbol", "") or ""),
                    input_spec=input_spec,
                    predicate=str(transition.get("predicate") or "True"),
                    actions=copy.deepcopy(transition.get("actions") or transition.get("action")),
                    output_spec=output_spec,
                    raw_transition=copy.deepcopy(transition),
                )
            )
        return parsed
