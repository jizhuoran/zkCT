"""Interpret a small Python AST at compile time. Never import, eval or exec model code."""

import ast
import operator
from dataclasses import dataclass

from .common import ValidationError
from .ir import ABI, MAX_INSTRUCTIONS, infer, require, shape_tuple, validate


@dataclass(frozen=True)
class Ref:
    id: str
    shape: tuple
    dtype: str = "float32"


class Returned(Exception):
    def __init__(self, value):
        self.value = value


def weight_tree(spec, *, check_shape=shape_tuple):
    metadata = []
    def visit(value, path):
        if isinstance(value, list) and value and all(type(x) is int for x in value):
            shape = check_shape(value)
            ident = f"w{len(metadata)}"
            metadata.append({"id": ident, "path": path, "shape": list(shape), "dtype": "float32"})
            return Ref(ident, shape)
        if isinstance(value, dict):
            require(all(isinstance(k, str) and "/" not in k for k in value), "invalid weight key")
            return {k: visit(value[k], path + "/" + k) for k in sorted(value)}
        if isinstance(value, list):
            return [visit(v, path + f"/{i}") for i, v in enumerate(value)]
        raise ValidationError("weight spec must be a tree of shapes")
    tree = visit(spec, "")
    return tree, metadata


class Compiler:
    primitives = {"embedding", "silu", "rms_norm", "causal_attention"}
    check_weight_shape = staticmethod(shape_tuple)
    infer_op = staticmethod(infer)

    def __init__(self, source, spec):
        require(len(source.encode()) <= 200_000, "source too large")
        try:
            self.module = ast.parse(source)
        except (SyntaxError, RecursionError) as exc:
            raise ValidationError("invalid Python source") from exc
        require(sum(1 for _ in ast.walk(self.module)) <= 20_000, "AST limit exceeded")
        # Validate even unreachable functions/statements: syntax outside the DSL is always rejected.
        allowed = (ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Assign, ast.Return,
                   ast.For, ast.Name, ast.Load, ast.Store, ast.Constant, ast.BinOp, ast.Add,
                   ast.Mult, ast.MatMult, ast.Sub, ast.FloorDiv, ast.Call, ast.keyword,
                   ast.Subscript, ast.Attribute, ast.UnaryOp, ast.USub)
        for node in ast.walk(self.module):
            require(isinstance(node, allowed), f"unsupported syntax: {type(node).__name__}")
        self.functions = {}
        for fn in self.module.body:
            require(isinstance(fn, ast.FunctionDef), "module may only contain functions")
            require(fn.name not in self.functions and fn.name not in self.primitives | {"range", "config", "weights"}, "invalid function name")
            require(not fn.decorator_list and fn.returns is None and not fn.type_comment, "function metadata is not supported")
            args = fn.args
            require(not (args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg or args.defaults or args.kw_defaults),
                    "only plain positional function parameters are supported")
            require(all(a.annotation is None for a in args.args), "annotations are not supported")
            self.functions[fn.name] = fn
        require("forward" in self.functions, "forward entry point is required")
        self.weights, self.metadata = weight_tree(spec["weights"], check_shape=self.check_weight_shape)
        self.config = spec["config"]
        require(isinstance(self.config, dict) and all(type(v) in (int, float, bool) for v in self.config.values()),
                "config must contain numeric constants")
        self.instructions = []
        self.steps = self.depth = 0
        self.input_shape = shape_tuple([spec["input_length"]])

    def tick(self):
        self.steps += 1
        require(self.steps <= 100_000, "compile-time step limit exceeded")

    def emit(self, op, args, attrs=None):
        require(all(isinstance(a, Ref) for a in args), "operator arguments must be tensors")
        require(len(self.instructions) < MAX_INSTRUCTIONS, "instruction limit exceeded")
        shape, dtype = self.infer_op(op, [(a.shape, a.dtype) for a in args], attrs or {})
        ident = f"t{len(self.instructions)}"
        self.instructions.append({"id": ident, "op": op, "args": [a.id for a in args],
                                  "attrs": attrs or {}, "shape": list(shape), "dtype": dtype})
        return Ref(ident, shape, dtype)

    def call(self, name, args):
        require(name in self.functions, f"unknown function: {name}")
        fn = self.functions[name]
        require(len(args) == len(fn.args.args), "function arity mismatch")
        require(self.depth < 24, "function recursion/depth limit exceeded")
        names = [a.arg for a in fn.args.args]
        require(len(set(names)) == len(names), "duplicate parameters")
        require(not set(names) & (self.primitives | set(self.functions) | {"config", "weights", "range"}), "reserved parameter name")
        env = dict(zip(names, args))
        self.depth += 1
        try:
            self.block(fn.body, env)
        except Returned as returned:
            return returned.value
        finally:
            self.depth -= 1
        raise ValidationError(f"function {name} has no return")

    def bind(self, name, value, env):
        require(name not in self.primitives | set(self.functions) | {"config", "weights", "range"}, "reserved assignment target")
        env[name] = value

    def block(self, statements, env):
        for stmt in statements:
            self.tick()
            if isinstance(stmt, ast.Assign):
                require(len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name), "only local name assignment is supported")
                self.bind(stmt.targets[0].id, self.expr(stmt.value, env), env)
            elif isinstance(stmt, ast.Return):
                raise Returned(self.expr(stmt.value, env))
            elif isinstance(stmt, ast.For):
                require(isinstance(stmt.target, ast.Name) and not stmt.orelse, "invalid for loop")
                call = stmt.iter
                require(isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "range" and not call.keywords,
                        "loops require static range")
                args = [self.expr(a, env) for a in call.args]
                require(1 <= len(args) <= 3 and all(type(a) is int for a in args), "range requires fixed integers")
                try:
                    values = range(*args)
                    require(len(values) <= 4096, "loop bound too large")
                except (ValueError, OverflowError) as exc:
                    raise ValidationError("invalid range") from exc
                for value in values:
                    self.bind(stmt.target.id, value, env)
                    self.block(stmt.body, env)
            else:
                raise ValidationError(f"unsupported statement: {type(stmt).__name__}")

    def expr(self, node, env):
        self.tick()
        if isinstance(node, ast.Name):
            if node.id == "weights":
                return self.weights
            if node.id == "config":
                return self.config
            require(node.id in env, f"undefined local: {node.id}")
            return env[node.id]
        if isinstance(node, ast.Constant):
            require(type(node.value) in (int, float, str, bool), "unsupported constant")
            return node.value
        if isinstance(node, ast.Attribute):
            require(isinstance(node.value, ast.Name) and node.value.id == "config" and node.attr in self.config,
                    "only config.name attribute access is supported")
            return self.config[node.attr]
        if isinstance(node, ast.Subscript):
            container, key = self.expr(node.value, env), self.expr(node.slice, env)
            require((type(container) is dict and type(key) is str) or (type(container) is list and type(key) is int),
                    "only static weight/config indexing is supported")
            try:
                return container[key]
            except (KeyError, IndexError) as exc:
                raise ValidationError("static index out of bounds") from exc
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            value = self.expr(node.operand, env)
            require(type(value) in (int, float), "unary minus requires a static number")
            return -value
        if isinstance(node, ast.BinOp):
            left, right = self.expr(node.left, env), self.expr(node.right, env)
            if isinstance(left, Ref) or isinstance(right, Ref):
                ops = {ast.MatMult: "matmul", ast.Add: "add", ast.Mult: "mul"}
                require(type(node.op) in ops, "unsupported tensor operator")
                return self.emit(ops[type(node.op)], [left, right])
            require(type(left) in (int, float) and type(right) in (int, float), "static arithmetic requires numbers")
            ops = {ast.Add: operator.add, ast.Mult: operator.mul, ast.Sub: operator.sub, ast.FloorDiv: operator.floordiv}
            require(type(node.op) in ops, "unsupported static operator")
            try:
                result = ops[type(node.op)](left, right)
            except (ZeroDivisionError, OverflowError) as exc:
                raise ValidationError("invalid static arithmetic") from exc
            require(abs(result) <= 10**12, "static arithmetic limit exceeded")
            return result
        if isinstance(node, ast.Call):
            require(isinstance(node.func, ast.Name), "only direct calls to DSL functions are allowed")
            name = node.func.id
            args = [self.expr(a, env) for a in node.args]
            require(all(k.arg is not None for k in node.keywords), "keyword expansion is not supported")
            keys = [k.arg for k in node.keywords]
            require(len(keys) == len(set(keys)), "duplicate keyword")
            attrs = {k.arg: self.expr(k.value, env) for k in node.keywords}
            if name in self.primitives:
                if name == "rms_norm":
                    attrs.setdefault("eps", 1e-5)
                return self.emit(name, args, attrs)
            require(not attrs, "helper functions only accept positional arguments")
            return self.call(name, args)
        raise ValidationError(f"unsupported expression: {type(node).__name__}")

    def compile(self):
        output = self.call("forward", [Ref("tokens", self.input_shape, "int64")])
        require(isinstance(output, Ref) and output.dtype == "float32", "forward must return a float tensor")
        ir = {"schema": "zktee/ir/v1", "abi": ABI,
              "input": {"id": "tokens", "shape": list(self.input_shape), "dtype": "int64"},
              "weights": self.metadata, "instructions": self.instructions, "output": output.id}
        validate(ir)
        return ir


def compile_source(source, spec):
    return Compiler(source, spec).compile()
