from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import ast
import itertools
import random
import re
import sys

import rstr
import z3


class PredicateSolverZ3:
    """
    Solve EFSM predicates and produce one concrete parameter assignment.

    Numeric and boolean constraints are delegated to Z3. Regex constraints over
    string parameters are handled by generating deterministic candidate strings
    and checking them together with the Z3 model.
    """

    MAX_STRING_CANDIDATES = 24
    MAX_STRING_COMBINATIONS = 2048
    DEFAULT_STRING_SAMPLES = ("", "a", "0", "test", "user1")

    def __init__(self, step_config: Optional[Dict[str, Any]] = None, debug: bool = False):
        self.step_config = step_config or {"int": 1, "float": 0.1}
        self.debug = debug
        self._regex_generator = rstr.Rstr(random.Random(0))

    def _dbg(self, *args, **kwargs):
        if self.debug:
            print("[PredicateSolverZ3]", *args, **kwargs, file=sys.stderr)

    @staticmethod
    def _normalize_predicate(predicate_expr: Optional[str]) -> str:
        return predicate_expr or "True"

    @staticmethod
    def _param_spec(params_domain: Dict[str, Any], name: str) -> Dict[str, Any]:
        return (params_domain or {}).get(name, {"type": "str", "domain": {}})

    @staticmethod
    def _matches(value: str, pattern: str) -> bool:
        pattern = PredicateSolverZ3._normalize_regex_pattern(pattern)
        try:
            return re.fullmatch(pattern, value) is not None
        except re.error:
            return False

    def _predicate_holds(self, predicate_expr: str, vars_dict: Dict[str, Any], params: Dict[str, Any]) -> bool:
        env = dict(vars_dict or {})
        env.update(params or {})
        env["re"] = re
        env["matches"] = self._matches
        try:
            return bool(eval(predicate_expr, {}, env))
        except Exception as exc:
            self._dbg("Predicate evaluation failed for candidate:", params, exc)
            return False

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
    def _unique(values: List[Any]) -> List[Any]:
        return list(dict.fromkeys(values))

    @staticmethod
    def _extract_regex_call(node: ast.AST) -> Optional[Tuple[str, str]]:
        if not isinstance(node, ast.Call):
            return None

        func = node.func
        if isinstance(func, ast.Name) and func.id == "matches" and len(node.args) >= 2:
            subject = node.args[0]
            pattern = node.args[1]
            if isinstance(subject, ast.Name) and isinstance(pattern, ast.Constant) and isinstance(pattern.value, str):
                return subject.id, pattern.value
            if isinstance(subject, ast.Name) and isinstance(pattern, ast.Str):
                return subject.id, pattern.s

        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id == "re"
            and func.attr in ("match", "fullmatch")
            and len(node.args) >= 2
        ):
            first = node.args[0]
            second = node.args[1]
            if isinstance(first, ast.Constant) and isinstance(first.value, str) and isinstance(second, ast.Name):
                return second.id, first.value
            if isinstance(first, ast.Str) and isinstance(second, ast.Name):
                return second.id, first.s
            if isinstance(second, ast.Constant) and isinstance(second.value, str) and isinstance(first, ast.Name):
                return first.id, second.value
            if isinstance(second, ast.Str) and isinstance(first, ast.Name):
                return first.id, second.s

        return None

    def _literal_candidate_from_pattern(self, pattern: str) -> List[str]:
        normalized = self._normalize_regex_pattern(pattern)
        match = re.fullmatch(r"^\^?([^\\\^\$\.\*\+\?\[\]\|()]+)\$?$", normalized)
        if match:
            return [match.group(1)]
        return []

    def _generate_matching_strings(self, pattern: str) -> List[str]:
        normalized = self._normalize_regex_pattern(pattern)
        values: List[str] = []

        for candidate in self._literal_candidate_from_pattern(normalized):
            if candidate not in values and self._matches(candidate, normalized):
                values.append(candidate)

        while len(values) < self.MAX_STRING_CANDIDATES:
            try:
                candidate = self._regex_generator.xeger(normalized)
            except Exception as exc:
                self._dbg("Regex sample generation failed:", normalized, exc)
                break
            if candidate not in values:
                values.append(candidate)

        return values[: self.MAX_STRING_CANDIDATES]

    def _generate_non_matching_strings(self, pattern: str) -> List[str]:
        normalized = self._normalize_regex_pattern(pattern)
        values = [
            candidate
            for candidate in self.DEFAULT_STRING_SAMPLES
            if not self._matches(candidate, normalized)
        ]
        if values:
            return list(values)

        for matching in self._generate_matching_strings(normalized):
            mutations = [
                matching + "_",
                "_" + matching,
                matching[::-1],
                matching[:-1],
                matching[1:],
            ]
            for candidate in mutations:
                if candidate and not self._matches(candidate, normalized) and candidate not in values:
                    values.append(candidate)
                if len(values) >= self.MAX_STRING_CANDIDATES:
                    return values
        return values

    def _parse_predicate(self, predicate_expr: str) -> Optional[ast.AST]:
        try:
            return ast.parse(predicate_expr, mode="eval")
        except Exception:
            try:
                return ast.parse(predicate_expr, mode="exec")
            except Exception:
                return None

    @staticmethod
    def _python_value_to_z3(value: Any) -> Any:
        if isinstance(value, bool):
            return z3.BoolVal(value)
        if isinstance(value, int):
            return z3.IntVal(int(value))
        if isinstance(value, float):
            return z3.RealVal(str(float(value)))
        return z3.StringVal(str(value))

    def _build_parameter_vars(self, names: List[str], params_domain: Dict[str, Any]) -> Dict[str, Any]:
        z3_vars: Dict[str, Any] = {}
        for name in names:
            spec = self._param_spec(params_domain, name)
            param_type = spec.get("type", "str")
            if param_type == "int":
                z3_vars[name] = z3.Int(name)
            elif param_type == "float":
                z3_vars[name] = z3.Real(name)
            elif param_type == "bool":
                z3_vars[name] = z3.Bool(name)
            else:
                z3_vars[name] = z3.String(name)
        return z3_vars

    def _build_concrete_vars(self, vars_dict: Dict[str, Any]) -> Dict[str, Any]:
        return {
            name: self._python_value_to_z3(value)
            for name, value in (vars_dict or {}).items()
        }

    def _build_formula(
        self,
        parsed: Optional[ast.AST],
        z3_vars: Dict[str, Any],
        concrete_vars: Dict[str, Any],
    ) -> Optional[Any]:
        if parsed is None:
            return z3.BoolVal(True)
        try:
            builder = PredicateSolverZ3._Z3ExprBuilder(z3_vars, concrete_vars, z3)
            return builder.visit(parsed)
        except Exception as exc:
            self._dbg("Z3 AST translation failed:", exc)
            return None

    @staticmethod
    def _model_value(z3_var: Any, model: Any) -> Any:
        if z3_var is None:
            return None

        try:
            model_value = model.eval(z3_var, model_completion=True)
        except Exception:
            return None

        if model_value is None:
            return None

        try:
            sort_name = z3_var.sort().name()
        except Exception:
            sort_name = None

        if sort_name == "Int":
            try:
                return model_value.as_long()
            except Exception:
                try:
                    return int(str(model_value))
                except Exception:
                    return None

        if sort_name == "Real":
            try:
                return model_value.numerator_as_long() / model_value.denominator_as_long()
            except Exception:
                try:
                    return float(model_value.as_decimal(20).rstrip("?"))
                except Exception:
                    try:
                        return float(str(model_value))
                    except Exception:
                        return None

        if sort_name == "Bool":
            return z3.is_true(model_value)

        try:
            return model_value.as_string() if hasattr(model_value, "as_string") else str(model_value)
        except Exception:
            return str(model_value)

    def _model_to_dict(
        self,
        names: List[str],
        z3_vars: Dict[str, Any],
        model: Any,
        string_param_names: Optional[List[str]] = None,
        string_values: Optional[Tuple[str, ...]] = None,
    ) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for name in names:
            if string_param_names and string_values and name in string_param_names:
                result[name] = string_values[string_param_names.index(name)]
            else:
                result[name] = self._model_value(z3_vars.get(name), model)
        return result

    def _add_numeric_domain_constraints(
        self,
        solver: Any,
        names: List[str],
        z3_vars: Dict[str, Any],
        params_domain: Dict[str, Any],
    ) -> None:
        for name in names:
            spec = self._param_spec(params_domain, name)
            param_type = spec.get("type", "str")
            if param_type not in {"int", "float"}:
                continue

            domain = spec.get("domain", {}) or {}
            minimum = domain.get("min")
            maximum = domain.get("max")
            caster = int if param_type == "int" else float

            if minimum is not None:
                try:
                    solver.add(z3_vars[name] >= caster(minimum))
                except Exception:
                    pass
            if maximum is not None:
                try:
                    solver.add(z3_vars[name] <= caster(maximum))
                except Exception:
                    pass

    def _add_simple_relation_constraints(
        self,
        solver: Any,
        z3_vars: Dict[str, Any],
        vars_dict: Dict[str, Any],
        equals: List[Tuple[str, str]],
        not_equals: List[Tuple[str, str]],
    ) -> None:
        for left, right in equals:
            if left in z3_vars and right in vars_dict:
                solver.add(z3_vars[left] == self._python_value_to_z3(vars_dict[right]))
            if right in z3_vars and left in vars_dict:
                solver.add(z3_vars[right] == self._python_value_to_z3(vars_dict[left]))

        for left, right in not_equals:
            if left in z3_vars and right in vars_dict:
                solver.add(z3_vars[left] != self._python_value_to_z3(vars_dict[right]))
            if right in z3_vars and left in vars_dict:
                solver.add(z3_vars[right] != self._python_value_to_z3(vars_dict[left]))

    def _build_string_candidates(
        self,
        names: List[str],
        params_domain: Dict[str, Any],
        positive_regex: Dict[str, List[str]],
        negative_regex: Dict[str, List[str]],
        vars_dict: Dict[str, Any],
    ) -> Tuple[Dict[str, List[str]], List[str]]:
        candidates: Dict[str, List[str]] = {}
        impossible: List[str] = []

        for name in names:
            spec = self._param_spec(params_domain, name)
            if spec.get("type", "str") != "str":
                continue

            positive_patterns = list(positive_regex.get(name, []))
            negative_patterns = list(negative_regex.get(name, []))
            domain_regex = (spec.get("domain", {}) or {}).get("regex")
            if domain_regex:
                positive_patterns.insert(0, domain_regex)

            positive_patterns = self._unique([
                self._normalize_regex_pattern(pattern)
                for pattern in positive_patterns
            ])
            negative_patterns = self._unique([
                self._normalize_regex_pattern(pattern)
                for pattern in negative_patterns
            ])

            if not positive_patterns and not negative_patterns:
                continue

            raw_candidates: List[str] = []
            if positive_patterns:
                for pattern in positive_patterns:
                    raw_candidates.extend(self._generate_matching_strings(pattern))
            else:
                raw_candidates.extend(self.DEFAULT_STRING_SAMPLES)

            for pattern in negative_patterns:
                raw_candidates.extend(self._generate_non_matching_strings(pattern))

            raw_candidates.extend(
                value
                for value in (vars_dict or {}).values()
                if isinstance(value, str)
            )
            raw_candidates.extend(self.DEFAULT_STRING_SAMPLES)
            filtered = [
                candidate
                for candidate in self._unique(raw_candidates)
                if all(self._matches(candidate, pattern) for pattern in positive_patterns)
                and all(not self._matches(candidate, pattern) for pattern in negative_patterns)
            ]

            if filtered:
                candidates[name] = filtered[: self.MAX_STRING_CANDIDATES]
            else:
                impossible.append(name)

        return candidates, impossible

    def _string_combinations(
        self,
        string_param_names: List[str],
        string_candidates: Dict[str, List[str]],
    ) -> List[Tuple[str, ...]]:
        if not string_param_names:
            return [tuple()]

        combinations: List[Tuple[str, ...]] = []
        for combination in itertools.product(*(string_candidates[name] for name in string_param_names)):
            combinations.append(combination)
            if len(combinations) >= self.MAX_STRING_COMBINATIONS:
                break
        return combinations

    def _solve_without_params(self, predicate_expr: str, vars_dict: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        return {} if self._predicate_holds(predicate_expr, vars_dict, {}) else None

    def _solve_z3_only(
        self,
        predicate_expr: str,
        vars_dict: Dict[str, Any],
        solver: Any,
        names: List[str],
        z3_vars: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        if solver.check() != z3.sat:
            return None

        result = self._model_to_dict(names, z3_vars, solver.model())
        if self._predicate_holds(predicate_expr, vars_dict, result):
            return result
        return None

    def _solve_with_string_candidates(
        self,
        predicate_expr: str,
        vars_dict: Dict[str, Any],
        solver: Any,
        names: List[str],
        z3_vars: Dict[str, Any],
        string_param_names: List[str],
        string_candidates: Dict[str, List[str]],
    ) -> Optional[Dict[str, Any]]:
        for combination in self._string_combinations(string_param_names, string_candidates):
            solver.push()
            for name, value in zip(string_param_names, combination):
                solver.add(z3_vars[name] == z3.StringVal(value))

            if solver.check() == z3.sat:
                result = self._model_to_dict(
                    names,
                    z3_vars,
                    solver.model(),
                    string_param_names,
                    combination,
                )
                solver.pop()
                if self._predicate_holds(predicate_expr, vars_dict, result):
                    return result
            else:
                solver.pop()

        return None

    def solve_predicate(
        self,
        predicate_expr: str,
        vars_dict: Dict[str, Any],
        params_domain: Dict[str, Any],
        param_names: Optional[List[str]] = None,
        timeout_ms: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        predicate_expr = self._normalize_predicate(predicate_expr)
        names = list(dict.fromkeys(param_names or list((params_domain or {}).keys())))

        if not names:
            return self._solve_without_params(predicate_expr, vars_dict)

        parsed = self._parse_predicate(predicate_expr)
        positive_regex: Dict[str, List[str]] = {}
        negative_regex: Dict[str, List[str]] = {}
        simple_equals: List[Tuple[str, str]] = []
        simple_not_equals: List[Tuple[str, str]] = []

        if parsed is not None:
            regex_collector = PredicateSolverZ3._RegexCollector()
            regex_collector.visit(parsed)
            positive_regex = regex_collector.positive
            negative_regex = regex_collector.negative

            relation_collector = PredicateSolverZ3._SimpleRelationCollector()
            relation_collector.visit(parsed)
            simple_equals = relation_collector.equals
            simple_not_equals = relation_collector.not_equals

        z3_vars = self._build_parameter_vars(names, params_domain or {})
        concrete_vars = self._build_concrete_vars(vars_dict or {})
        formula = self._build_formula(parsed, z3_vars, concrete_vars)

        solver = z3.Solver()
        if timeout_ms is not None:
            try:
                solver.set("timeout", int(timeout_ms))
            except Exception:
                pass

        if formula is not None:
            try:
                solver.add(formula)
            except Exception as exc:
                self._dbg("Adding formula failed:", exc)

        self._add_numeric_domain_constraints(solver, names, z3_vars, params_domain or {})
        self._add_simple_relation_constraints(
            solver,
            z3_vars,
            vars_dict or {},
            simple_equals,
            simple_not_equals,
        )

        string_candidates, impossible = self._build_string_candidates(
            names,
            params_domain or {},
            positive_regex,
            negative_regex,
            vars_dict or {},
        )
        if impossible:
            self._dbg("No regex candidates for:", impossible)
            return None

        string_param_names = [name for name in names if name in string_candidates]
        if not string_param_names:
            return self._solve_z3_only(predicate_expr, vars_dict or {}, solver, names, z3_vars)

        return self._solve_with_string_candidates(
            predicate_expr,
            vars_dict or {},
            solver,
            names,
            z3_vars,
            string_param_names,
            string_candidates,
        )

    class _RegexCollector(ast.NodeVisitor):
        def __init__(self):
            self.positive: Dict[str, List[str]] = {}
            self.negative: Dict[str, List[str]] = {}

        @staticmethod
        def _remember(bucket: Dict[str, List[str]], param_name: str, pattern: str) -> None:
            bucket.setdefault(param_name, []).append(pattern)

        def visit_UnaryOp(self, node: ast.UnaryOp):
            if isinstance(node.op, ast.Not):
                extracted = PredicateSolverZ3._extract_regex_call(node.operand)
                if extracted is not None:
                    self._remember(self.negative, extracted[0], extracted[1])
                    return
            self.generic_visit(node)

        def visit_Call(self, node: ast.Call):
            extracted = PredicateSolverZ3._extract_regex_call(node)
            if extracted is not None:
                self._remember(self.positive, extracted[0], extracted[1])
                return
            self.generic_visit(node)

    class _SimpleRelationCollector(ast.NodeVisitor):
        def __init__(self):
            self.equals: List[Tuple[str, str]] = []
            self.not_equals: List[Tuple[str, str]] = []

        def visit_Compare(self, node: ast.Compare):
            if (
                isinstance(node.left, ast.Name)
                and len(node.ops) == 1
                and len(node.comparators) == 1
                and isinstance(node.comparators[0], ast.Name)
            ):
                left = node.left.id
                right = node.comparators[0].id
                op = node.ops[0]
                if isinstance(op, ast.Eq):
                    self.equals.append((left, right))
                    return
                if isinstance(op, ast.NotEq):
                    self.not_equals.append((left, right))
                    return
            self.generic_visit(node)

    class _Z3ExprBuilder(ast.NodeVisitor):
        def __init__(self, z3_vars: Dict[str, Any], concrete_vars: Dict[str, Any], z3_ref: Any):
            self.z3_vars = z3_vars
            self.concrete_vars = concrete_vars
            self.z3 = z3_ref

        def _py_to_z3(self, value: Any) -> Any:
            if isinstance(value, bool):
                return self.z3.BoolVal(value)
            if isinstance(value, int):
                return self.z3.IntVal(value)
            if isinstance(value, float):
                return self.z3.RealVal(str(value))
            return self.z3.StringVal(str(value))

        def visit_Expression(self, node: ast.Expression):
            return self.visit(node.body)

        def visit_Module(self, node: ast.Module):
            for statement in node.body:
                if isinstance(statement, ast.Expr):
                    return self.visit(statement.value)
            return self.z3.BoolVal(True)

        def visit_Name(self, node: ast.Name):
            if node.id in self.concrete_vars:
                return self.concrete_vars[node.id]
            if node.id in self.z3_vars:
                return self.z3_vars[node.id]
            return self.z3.IntVal(0)

        def visit_Constant(self, node: ast.Constant):
            return self._py_to_z3(node.value)

        def visit_Num(self, node: ast.Num):
            return self._py_to_z3(node.n)

        def visit_Str(self, node: ast.Str):
            return self._py_to_z3(node.s)

        def visit_BoolOp(self, node: ast.BoolOp):
            values = [self.visit(value) for value in node.values]
            if isinstance(node.op, ast.And):
                return self.z3.And(*values)
            return self.z3.Or(*values)

        def visit_UnaryOp(self, node: ast.UnaryOp):
            if isinstance(node.op, ast.Not) and PredicateSolverZ3._extract_regex_call(node.operand) is not None:
                return self.z3.BoolVal(True)

            value = self.visit(node.operand)
            if isinstance(node.op, ast.Not):
                return self.z3.Not(value)
            if isinstance(node.op, ast.USub):
                return -value
            return value

        def visit_BinOp(self, node: ast.BinOp):
            left = self.visit(node.left)
            right = self.visit(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                try:
                    return left / right
                except Exception:
                    return self.z3.ToReal(left) / self.z3.ToReal(right)
            if isinstance(node.op, ast.Mod):
                return self.z3.Mod(left, right)
            raise NotImplementedError(f"Unsupported BinOp: {type(node.op)}")

        def visit_Compare(self, node: ast.Compare):
            left = self.visit(node.left)
            predicates = []
            for op, comparator in zip(node.ops, node.comparators):
                right = self.visit(comparator)
                if isinstance(op, ast.Eq):
                    predicates.append(left == right)
                elif isinstance(op, ast.NotEq):
                    predicates.append(left != right)
                elif isinstance(op, ast.Lt):
                    predicates.append(left < right)
                elif isinstance(op, ast.LtE):
                    predicates.append(left <= right)
                elif isinstance(op, ast.Gt):
                    predicates.append(left > right)
                elif isinstance(op, ast.GtE):
                    predicates.append(left >= right)
                else:
                    raise NotImplementedError(f"Unsupported Compare op: {type(op)}")
                left = right
            return predicates[0] if len(predicates) == 1 else self.z3.And(*predicates)

        def visit_Call(self, node: ast.Call):
            if PredicateSolverZ3._extract_regex_call(node) is not None:
                return self.z3.BoolVal(True)

            func = node.func
            if isinstance(func, ast.Name):
                func_name = func.id
            elif isinstance(func, ast.Attribute):
                func_name = func.attr
            else:
                func_name = None

            args = [self.visit(argument) for argument in node.args]
            if func_name == "len" and len(args) == 1:
                try:
                    return self.z3.Length(args[0])
                except Exception:
                    return self.z3.IntVal(0)
            if func_name in {"int", "float", "str", "bool"} and len(args) == 1:
                return args[0]
            return self.z3.BoolVal(True)


def create_predicate_solver(
    step_config: Optional[Dict[str, Any]] = None,
    debug: bool = False,
) -> PredicateSolverZ3:
    return PredicateSolverZ3(step_config=step_config, debug=debug)
