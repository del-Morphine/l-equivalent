from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import copy
import json

from efsm_model import EFSMConfiguration


@dataclass
class ConcreteSymbol:
    name: str
    params: Dict[str, Any] = field(default_factory=dict)

    def encoded(self) -> str:
        if not self.params:
            return self.name
        rendered = ", ".join(
            f"{key}={json.dumps(value, ensure_ascii=False)}"
            for key, value in self.params.items()
        )
        return f"{self.name}({rendered})"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.name,
            "params": copy.deepcopy(self.params),
            "label": self.encoded(),
        }

    def to_sequence_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.name,
            "params": copy.deepcopy(self.params),
        }


@dataclass
class FSMState:
    id: str
    depth: int
    configuration: EFSMConfiguration
    outgoing_transitions: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "depth": self.depth,
            "configuration": self.configuration.to_dict(),
            "is_leaf": not self.outgoing_transitions,
        }


@dataclass
class FSMTransition:
    id: str
    source: str
    target: str
    depth: int
    predicate: str
    raw_transition: Dict[str, Any]
    input_symbol: ConcreteSymbol
    output_symbol: ConcreteSymbol
    source_vars: Dict[str, Any]
    target_vars: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "source": self.source,
            "target": self.target,
            "depth": self.depth,
            "predicate": self.predicate,
            "raw_transition": copy.deepcopy(self.raw_transition),
            "input": self.input_symbol.to_dict(),
            "output": self.output_symbol.to_dict(),
            "input_symbol": self.input_symbol.encoded(),
            "output_symbol": self.output_symbol.encoded(),
            "source_vars": copy.deepcopy(self.source_vars),
            "target_vars": copy.deepcopy(self.target_vars),
        }


class FiniteStateMachine:
    def __init__(self):
        self.states: Dict[str, FSMState] = {}
        self.transitions: Dict[str, FSMTransition] = {}
        self.initial_state_id: Optional[str] = None
        self.input_alphabet: List[str] = []
        self.output_alphabet: List[str] = []
        self._state_counter = 0
        self._transition_counter = 0
        self._state_ids_by_label: Dict[str, str] = {}
        self._transition_ids_by_signature: Dict[Tuple[Any, ...], str] = {}
        self._runtime_state_id: Optional[str] = None

    def _remember_symbol(self, alphabet: List[str], symbol: str) -> None:
        if symbol and symbol not in alphabet:
            alphabet.append(symbol)

    def add_state(self, configuration: EFSMConfiguration, depth: int) -> str:
        label = configuration.label()
        existing = self._state_ids_by_label.get(label)
        if existing is not None:
            self.states[existing].depth = min(self.states[existing].depth, depth)
            return existing

        state_id = f"q{self._state_counter}"
        self._state_counter += 1
        self.states[state_id] = FSMState(
            id=state_id,
            depth=depth,
            configuration=configuration,
        )
        self._state_ids_by_label[label] = state_id
        if self.initial_state_id is None:
            self.initial_state_id = state_id
            self._runtime_state_id = state_id
        return state_id

    def add_transition(
        self,
        source: str,
        target: str,
        depth: int,
        predicate: str,
        raw_transition: Dict[str, Any],
        input_symbol: ConcreteSymbol,
        output_symbol: ConcreteSymbol,
        source_vars: Dict[str, Any],
        target_vars: Dict[str, Any],
    ) -> str:
        signature = (
            source,
            target,
            input_symbol.encoded(),
            output_symbol.encoded(),
            predicate,
        )
        existing = self._transition_ids_by_signature.get(signature)
        if existing is not None:
            return existing

        transition_id = f"t{self._transition_counter}"
        self._transition_counter += 1
        transition = FSMTransition(
            id=transition_id,
            source=source,
            target=target,
            depth=depth,
            predicate=predicate,
            raw_transition=raw_transition,
            input_symbol=input_symbol,
            output_symbol=output_symbol,
            source_vars=copy.deepcopy(source_vars),
            target_vars=copy.deepcopy(target_vars),
        )
        self.transitions[transition_id] = transition
        self.states[source].outgoing_transitions.append(transition_id)
        self._transition_ids_by_signature[signature] = transition_id
        self._remember_symbol(self.input_alphabet, input_symbol.encoded())
        self._remember_symbol(self.output_alphabet, output_symbol.encoded())
        return transition_id

    def outgoing(self, state_id: str) -> List[FSMTransition]:
        state = self.states[state_id]
        return [self.transitions[transition_id] for transition_id in state.outgoing_transitions]

    @staticmethod
    def _normalize_runtime_input(input_symbol: Any) -> str:
        if isinstance(input_symbol, ConcreteSymbol):
            return input_symbol.encoded()

        if isinstance(input_symbol, dict):
            symbol = str(input_symbol.get("symbol", "") or "")
            params = input_symbol.get("params")
            if not isinstance(params, dict):
                params = {}
            return ConcreteSymbol(name=symbol, params=copy.deepcopy(params)).encoded()

        return str(input_symbol or "")

    def reset_runtime(self, start_state_id: Optional[str] = None) -> str:
        state_id = start_state_id or self.initial_state_id
        if state_id is None:
            raise ValueError("FSM has no initial state")
        if state_id not in self.states:
            raise ValueError(f"Unknown FSM state id: {state_id}")
        self._runtime_state_id = state_id
        return state_id

    @property
    def runtime_state_id(self) -> Optional[str]:
        return self._runtime_state_id

    def step_from(self, state_id: str, input_symbol: Any) -> Optional[FSMTransition]:
        encoded = self._normalize_runtime_input(input_symbol)
        for transition in self.outgoing(state_id):
            if transition.input_symbol.encoded() == encoded:
                return transition
        return None

    def step(self, input_symbol: Any) -> Optional[FSMTransition]:
        if self._runtime_state_id is None:
            self.reset_runtime()
        assert self._runtime_state_id is not None
        transition = self.step_from(self._runtime_state_id, input_symbol)
        if transition is None:
            return None
        self._runtime_state_id = transition.target
        return transition

    def run(
        self,
        input_sequence: List[Any],
        start_state_id: Optional[str] = None,
        stop_on_error: bool = True,
    ) -> Dict[str, Any]:
        self.reset_runtime(start_state_id=start_state_id)
        assert self._runtime_state_id is not None

        steps: List[Dict[str, Any]] = []
        output_sequence: List[Dict[str, Any]] = []
        state_trace: List[str] = [self._runtime_state_id]
        status = "ok"
        error_message: Optional[str] = None
        error_step: Optional[int] = None

        for step_index, input_symbol in enumerate(input_sequence or []):
            before = self._runtime_state_id
            transition = self.step(input_symbol)
            if transition is None:
                status = "error"
                error_step = step_index
                error_message = (
                    f"No enabled transition from state '{before}' "
                    f"for input '{self._normalize_runtime_input(input_symbol)}'"
                )
                steps.append(
                    {
                        "step_index": step_index,
                        "input_symbol": self._normalize_runtime_input(input_symbol),
                        "transition_id": None,
                        "state_before": before,
                        "state_after": None,
                        "output_symbol": None,
                        "error": error_message,
                    }
                )
                if stop_on_error:
                    break
                continue

            after = transition.target
            steps.append(
                {
                    "step_index": step_index,
                    "input_symbol": transition.input_symbol.encoded(),
                    "transition_id": transition.id,
                    "state_before": before,
                    "state_after": after,
                    "output_symbol": transition.output_symbol.to_dict(),
                    "error": None,
                }
            )
            output_sequence.append(transition.output_symbol.to_dict())
            state_trace.append(after)

        return {
            "status": status,
            "error_message": error_message,
            "error_step": error_step,
            "steps": steps,
            "output_sequence": output_sequence,
            "state_trace": state_trace,
            "final_state": self._runtime_state_id,
        }

    def to_dict(self, height: int) -> Dict[str, Any]:
        states = [state.to_dict() for state in self.states.values()]
        transitions = [transition.to_dict() for transition in self.transitions.values()]
        configurations = {
            state_id: state.configuration.to_legacy()
            for state_id, state in self.states.items()
        }
        return {
            "type": "l_equivalent_fsm",
            "height": height,
            "initial_state": self.initial_state_id,
            "states": states,
            "transitions": transitions,
            "input_alphabet": list(self.input_alphabet),
            "output_alphabet": list(self.output_alphabet),
            # Compatibility with the rest of the application.
            "configurations": configurations,
            "edges": copy.deepcopy(transitions),
            "initial": self.initial_state_id,
        }
