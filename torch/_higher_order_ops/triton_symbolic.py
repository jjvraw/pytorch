"""
Why this file exists:

The symbolic analysis was developed on a separate branch
(https://github.com/pytorch/pytorch/pull/179149, unmerged), where it was built
into triton_kernel_wrap.py by modifying upstream's TTIR parsing. As a shortcut,
the modified functions were ported here rather than re-applying the
modifications. Op and ttir_to_functions are therefore copies of the upstream
versions; see the triton_kernel_wrap.py diff in that PR for what changed. The
upstream versions are unchanged and still drive the mutation analysis.
"""

import dataclasses
import itertools
import logging
from collections import defaultdict
from collections.abc import Callable
from typing import Any, TYPE_CHECKING

import sympy

from torch._higher_order_ops.triton_kernel_wrap import (
    generate_ttir,
    Intermediate,
    Param,
)


if TYPE_CHECKING:
    from triton._C.libtriton.ir import (
        module as TritonIRModule,
        operation as TritonIROperation,
    )


log = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class SymbolicAccess:
    name: str
    index: sympy.Expr
    var_names: tuple[sympy.Symbol, ...]
    size: tuple[sympy.Expr, ...]
    kinds: tuple[tuple, ...]


@dataclasses.dataclass(frozen=True)
class InductionVar(Intermediate):
    """
    Represents the loop induction variable in scf.for.
    """

    lb: Intermediate | Param
    ub: Intermediate | Param
    step: Intermediate | Param


@dataclasses.dataclass(frozen=True)
class IterArg(Intermediate):
    """
    Replaces the iter_arg block arguments of scf.for and captures the
    iter_arg-yield relationship.
    """

    init: Intermediate | Param
    next: Intermediate | Param
    iv: InductionVar


@dataclasses.dataclass(frozen=True, slots=True)
class Op:
    name: str
    fn_call_name: str | None
    args: list[Param | Intermediate]
    ret: Intermediate = dataclasses.field(repr=False)
    sub_idx: int | None = None
    is_pure: bool = False

    int_attrs: dict[str, int] = dataclasses.field(default_factory=dict)
    list_attrs: dict[str, tuple] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.name == "tt.call":
            if self.fn_call_name is None:
                raise AssertionError("fn_call_name must not be None for tt.call op")
        else:
            if self.fn_call_name is not None:
                raise AssertionError(
                    f"fn_call_name must be None for non-tt.call op, got {self.fn_call_name}"
                )

    def get_int_attr(self, key: str) -> int:
        # When calling get_int_attr we expect there to be a valid return.
        # Raise otherwise.
        value = self.int_attrs.get(key, None)
        if value is None:
            log.debug("Missing int_attr %s on op %s", key, self)
            raise KeyError(key)

        return value

    def get_list_attr(self, key: str) -> tuple:
        # When calling get_list_attr we expect there to be a valid return.
        # Raise otherwise.
        value = self.list_attrs.get(key, None)
        if value is None:
            log.debug("Missing list_attr %s on op %s", key, self)
            raise KeyError(key)

        return value




def ttir_to_functions(
    ttir_module: "TritonIRModule",
) -> dict[str, dict[Intermediate, list[Op]]]:
    """
    Walk the `ttir_module` bottom up to mine the `functions` from
    the structured MLIR entities representing the Triton kernel
    (mlir::Operation, mlir::Block, mlir::Region).
    """
    functions: dict[str, dict[Intermediate, list[Op]]] = {}

    # block id --> op result (Intermediate) --> one or more ops
    op_stack: dict[int, dict[Intermediate, list[Op]]] = defaultdict(
        lambda: defaultdict(list)
    )
    region_id_to_block_ids: dict[int, list[int]] = defaultdict(list)
    block_id_to_block_arg_ids: dict[int, list[int]] = {}
    replacements: dict[int, Intermediate | Param] = {}
    reindex_map: dict[int, int] = {}
    next_fake_intermediate = 0

    def reindex(idx: int) -> int:
        if idx not in reindex_map:
            reindex_map[idx] = len(reindex_map)
        return reindex_map[idx]

    def mlir_to_functions(op: "TritonIROperation") -> None:
        name: str = op.get_name()
        if name == "builtin.module":
            # this wraps all tt.func ops
            return

        operand_ids: list[int] = [
            reindex(op.get_operand(i).id()) for i in range(op.get_num_operands())
        ]
        result_ids: list[int] = [
            reindex(op.get_result(i).id()) for i in range(op.get_num_results())
        ]

        child_block_ids: list[int] = []
        for i in [op.get_region(i).id() for i in range(op.get_num_regions())]:
            # as the walk is bottom-up, the region_id_to_block_ids[i]
            # must be populated by the time we process the enclosing op
            child_block_ids.extend(region_id_to_block_ids[i])

        parent_block_id = -1
        parent_block = op.get_block()
        if parent_block is not None:
            parent_block_id = parent_block.id()
            if parent_block_id not in block_id_to_block_arg_ids:
                block_id_to_block_arg_ids[parent_block_id] = []
                for i in range(parent_block.get_num_arguments()):
                    block_id_to_block_arg_ids[parent_block_id].append(
                        reindex(parent_block.get_argument(i).id()),
                    )
                # the region info is collected via ops' parent blocks to be
                # used later when the region's encloding op is traversed
                parent_region = parent_block.get_parent()
                if parent_region is not None:
                    region_id_to_block_ids[parent_region.id()].append(parent_block_id)

        nonlocal next_fake_intermediate

        if name == "tt.func":
            # for function ops: gather and inline
            # the ops from all child blocks
            fn_ops = defaultdict(list)
            for child_block_id in child_block_ids:
                for result, block_fn_ops in op_stack.pop(child_block_id).items():
                    for block_fn_op in block_fn_ops:
                        fn_ops[result].append(block_fn_op)

            # replace the corresponding Intermediates in the
            # child op args with the function args (Params)
            for i, idx in enumerate(block_id_to_block_arg_ids[child_block_ids[0]]):
                replacements[idx] = Param(i)

            for fn_op_list in fn_ops.values():
                for fn_op in fn_op_list:
                    for i in range(len(fn_op.args)):
                        arg = fn_op.args[i]
                        seen = set()  # to break cycles
                        # there can be transitive replacements, but likely
                        # no cycles (we keep the `seen` set just in case)
                        while (
                            isinstance(arg, Intermediate)
                            and arg.idx in replacements
                            and arg.idx not in seen
                        ):
                            seen.add(arg.idx)
                            arg = fn_op.args[i] = replacements[arg.idx]

            # next function capture starts
            # with empty replacements
            replacements.clear()

            fn_name = op.get_str_attr("sym_name")
            functions[fn_name] = fn_ops
        elif child_block_ids:
            if name in {"scf.if", "scf.for", "scf.while", "tt.reduce", "tt.scan"}:
                # for blocked ops: inline the enclosed ops into
                # the parent block + rewire the last op in each
                # child block to return the block result
                return_ops = []
                for block_id in child_block_ids:
                    if name == "scf.for":
                        # example:
                        # %result = scf.for %iv = %lb to %ub step %step iter_args(%arg = %init) -> (i32) ...
                        # block args: 2 (%iv, %arg)
                        # op operands: 4 (%lb, %ub, %step, %init)
                        # `%arg` is mapping to `%init`

                        block_ops_peek = op_stack.get(block_id, {})
                        yield_args = None
                        if block_ops_peek:
                            _, last_ops = next(reversed(block_ops_peek.items()))
                            if all(op.name == "scf.yield" for op in last_ops):
                                # To account for induction variable in iter_arg:
                                # For index i, yield.arg[i] == "next value" for iter_arg i - 1
                                yield_args = last_ops[0].args

                        block_args = block_id_to_block_arg_ids[block_id]
                        iv_idx = block_args[0]
                        iv = InductionVar(
                            idx=iv_idx,
                            lb=Intermediate(operand_ids[0]),
                            ub=Intermediate(operand_ids[1]),
                            step=Intermediate(operand_ids[2]),
                        )
                        replacements[iv_idx] = iv

                        for i, idx in enumerate(block_args[1:], start=1):
                            if yield_args is not None:
                                replacements[idx] = IterArg(
                                    idx=idx,
                                    init=Intermediate(operand_ids[i + 2]),
                                    next=yield_args[i - 1],  # corresponding yield arg
                                    iv=iv,
                                )
                            else:
                                replacements[idx] = Intermediate(operand_ids[i + 2])

                    elif name == "scf.while":
                        # example:
                        # %3:3 = scf.while (%arg2 = %1, %arg3 = %2, %arg4 = %c0_i32_8) ...
                        # block args: 3 (%arg2, %arg3, %arg4)
                        # op operands: 3 (%1, %2, %c0_i32_8)
                        # `%arg2` is mapping to `%1`, `%arg3` is mapping to `%2`, ...
                        for i, idx in enumerate(block_id_to_block_arg_ids[block_id]):
                            replacements[idx] = Intermediate(operand_ids[i])
                    elif name == "scf.if":
                        # the scf block args are ignored by the pass. but, as they
                        # may be used as operands of the ops inside the block
                        # (and nested blocks inlined in the current block by now),
                        # they are replaced by new fake Intermediates to avoid "this
                        # operand is not returned by any other op in the fn" error
                        # in the downstream analysis
                        for idx in block_id_to_block_arg_ids[block_id]:
                            next_fake_intermediate -= 1
                            replacements[idx] = Intermediate(next_fake_intermediate)
                    else:
                        if name not in ("tt.reduce", "tt.scan"):
                            raise AssertionError(
                                f"Expected op name to be 'tt.reduce' or 'tt.scan', got {name}"
                            )
                        # wire the block arguments to the op arguments
                        num_operands = len(operand_ids)
                        block_arg_ids = block_id_to_block_arg_ids[block_id]
                        if len(block_arg_ids) != 2 * num_operands:
                            raise AssertionError(
                                f"{name} is expected to have twice as "
                                "many block arguments as op arguments: "
                                f"{operand_ids=}, {block_arg_ids=}."
                            )
                        for i, idx in enumerate(block_arg_ids):
                            # for a tt.reduce/tt.scan op with N arguments, the block
                            # arguments comprise N reduced values followed by
                            # N current values corresponding to the N op args
                            replacements[idx] = Intermediate(
                                operand_ids[i % num_operands]
                            )

                    if block_id in op_stack:
                        block_ops = op_stack.pop(block_id)
                        if not block_ops:
                            continue
                        last_ret, last_ops = block_ops.popitem()
                        if all(
                            op.name
                            in ("scf.yield", "tt.reduce.return", "tt.scan.return")
                            for op in last_ops
                        ):
                            # if last_ops are all return ops, treat them separately
                            return_ops.extend(last_ops)
                        else:
                            # otherwise, return last_ops to the block
                            block_ops[last_ret] = last_ops
                        for op_result, child_ops in block_ops.items():
                            op_stack[parent_block_id][op_result].extend(child_ops)

                scf_results = [Intermediate(idx) for idx in result_ids]

                if return_ops and all(
                    (op.name == "scf.yield" and len(result_ids) == len(op.args))
                    for op in return_ops
                ):
                    # [Note: scf.yield fix-up]
                    #
                    # TL;DR: if our scf.yield takes N args, then we'll create N scf.yield ops to handle each of the
                    # args.
                    #
                    #      **Context**:
                    # During mutation analysis, the analysis pass will identify mutating ops (e.g. tt.store)
                    # and then DFS upwards towards the parameters of the function. Specifically, the analysis pass
                    # looks at the mutated arg in tt.store; then looks for its source ops; and then recurses on the
                    # arguments to each of the source ops.
                    #
                    # In the case of scf.if/scf.for, we may have multiple return ops, each passed as an arg
                    # to scf.yield:
                    #
                    # %18:2 = scf.if %... -> (!tt.ptr<f32>, !tt.ptr<f32>) {
                    #   ...
                    #   scf.yield %1, %2
                    # } else {
                    #   scf.yield %3, %4
                    # }
                    #
                    # And for each of the returns of the scf.if, we'd naively assign the source op of each of the
                    # return values to be the scf.yields. But the scf.yields take _all_ the returns as arguments.
                    # Therefore, if _any_ of the return values of the scf.if are mutated, then the analysis pass
                    # would mark _all_ of the yield args as mutated.
                    #
                    #      **Solution**:
                    # For the purposes of this analysis pass, we create N yield ops - one for each
                    # return-val/yield-arg. In the example above, we'll have two scf.yield's for each branch of the
                    # scf.if.

                    for return_op in return_ops:
                        for i, (scf_result, yield_arg) in enumerate(
                            zip(scf_results, return_op.args)
                        ):
                            sub_yield_op = Op(
                                return_op.name,
                                return_op.fn_call_name,
                                [yield_arg],
                                return_op.ret,
                                sub_idx=i,
                            )
                            op_stack[parent_block_id][scf_result].append(sub_yield_op)

                else:
                    for scf_result in scf_results:
                        for return_op in return_ops:
                            op_stack[parent_block_id][scf_result].append(return_op)
            else:
                raise RuntimeError(
                    f"Unknown blocked function: {name}. Can't capture the TTIR."
                )
        else:
            callee = None
            op_int_attrs: dict[str, int] = {}
            op_list_attrs: dict[str, tuple] = {}

            # Used for symbolic analysis, see SymbolicAnalyzer for usage.
            if name == "tt.get_program_id":
                op_int_attrs["axis"] = op.get_int_attr("axis")
            elif name == "arith.constant":
                op_int_attrs["value"] = op.get_constant_value()
            elif name == "tt.make_range":
                op_int_attrs["start"] = op.get_int_attr("start")
                op_int_attrs["end"] = op.get_int_attr("end")
            elif name == "tt.call":
                callee = op.get_flat_symbol_ref_attr("callee")

            # Any op which changes shape attributed should go here.
            elif name in ["tt.broadcast", "tt.expand_dims", "tt.splat"]:
                out_shape = op.get_result(0).get_shape()
                if out_shape is not None:
                    # get_shape() returns a list
                    op_list_attrs["out_shape"] = tuple(out_shape)

            args: list[Param | Intermediate] = [
                Intermediate(operand) for operand in operand_ids
            ]
            block_ops = op_stack[parent_block_id]

            is_pure = False
            # Handle the case for tt.elementwise_inline_asm to set `is_pure` for mutation analysis
            if name == "tt.elementwise_inline_asm":
                is_pure = op.get_bool_attr("pure")

            if result_ids:
                for result_id in result_ids:
                    res = Intermediate(result_id)
                    block_ops[res].append(
                        Op(
                            name,
                            callee,
                            args,
                            res,
                            is_pure=is_pure,
                            int_attrs=op_int_attrs,
                            list_attrs=op_list_attrs,
                        )
                    )
            else:
                next_fake_intermediate -= 1
                fake_res = Intermediate(next_fake_intermediate)
                block_ops[fake_res].append(
                    Op(
                        name,
                        callee,
                        args,
                        fake_res,
                        is_pure=is_pure,
                        int_attrs=op_int_attrs,
                        list_attrs=op_list_attrs,
                    )
                )

    ttir_module.walk(mlir_to_functions)

    return functions



def _provably_le(bound: Any, k: Any) -> bool:
    # A symbolic comparison (e.g. against the Min of a super-grouped pid
    # mapping) has no truth value; leave the div/mod unsimplified then.
    # (#179149 compared directly and raised TypeError.)
    try:
        return bool(bound <= k)
    except TypeError:
        return False


class SymbolicFailure(Exception):
    def __init__(self, op_name: str):
        self.op_name = op_name
        super().__init__(f"Symbolic analysis failed at op '{op_name}'")


class SymbolicAnalyzer:
    """
    Traces pointer arithmetic to produce symbolic index expressions for each
    tensor access.

    For each access sink, this class walks the def-use chain upwards building
    a SymPy expression that represents the memory index as a function of the
    kernel's configuration. The expected form of a fully resolved expression is:
        p{idx} + <index_expr>
    where p{idx} is a placeholder symbol for the base pointer of tensor
    argument idx, and <index_expr> is extracted and stored in a SymbolicAccess.

    Symbols are only minted only for the following leaves:
      - Program IDs (tt.get_program_id): bounded by the corresponding grid dimension
      - Range variables (tt.make_range): bounded by end - start
      - Induction variables (InductionVar): derived from loop bounds and step
      - Iteration arguments (IterArg): modeled as init + iv * step

    Bounds are read and stored in the appropriate dataclass (Op, InductionVar, ...) from
    MLIR integer attributes during TTIR parsing. If a required attr is absent,
    `Op.get_int_attr` raises, and this traversal will fall back to ConservativeAnalyzer.

    Shape-context ops (tt.expand_dims, tt.broadcast, tt.splat, ...) do not mint
    symbols but update `current_shape` before recursing, so the same SSA
    node can produce different expressions depending on how its output is
    broadcast. The recursion cache therefore keys on (ssa_idx, current_shape)
    rather than ssa_idx alone.

    Redundant div/mod operations are simplified via `_get_bound`: if an
    upper bound B for an expression is known and B <= k, then
      expr % k  →  expr      (mod is identity)
      expr // k →  0         (quotient is zero)
    """

    def __init__(
        self,
        functions: dict[str, dict[Intermediate, list[Op]]],
        kwargs: dict[str, Any],
        arg_names: tuple[str, ...],
        grid: Any,
    ):
        self.kwargs = kwargs
        self.arg_names = arg_names
        self.grid = grid
        self.functions = functions
        self.sym_kinds: dict[sympy.Symbol, tuple] = {}

        self.recursion_cache: dict[tuple, sympy.Expr] = {}
        self.scalar_leaves: dict[tuple, sympy.Expr] = {}
        self.current_shape: tuple | None = None
        self._sym_counter = itertools.count()

        # See: https://docs.sympy.org/latest/explanation/best-practices
        # Avoid subclassing sympy.Symbol, Therefore, we store param attributes
        # externally.
        self.param_to_tensor: dict[sympy.Symbol, Any] = {}
        self.sym_bounds: dict[sympy.Symbol, int] = {}

        self.op_handlers: dict[str, Callable[[Op], sympy.Expr]] = {
            # Leaves
            "tt.get_program_id": self._handle_program_id,
            "tt.make_range": self._handle_make_range,
            "arith.constant": self._handle_constant,
            # Arithmetic
            "tt.addptr": self._handle_add,
            "arith.addi": self._handle_add,
            "arith.subi": self._handle_sub,
            "arith.muli": self._handle_mul,
            "arith.divsi": self._handle_div,
            "arith.remsi": self._handle_rem,
            "arith.minsi": self._handle_min,
            # Shape context handlers
            "tt.expand_dims": self._handle_shape_context,
            "tt.broadcast": self._handle_shape_context,
            "tt.splat": self._handle_shape_context,
            # Passthroughs
            "arith.extsi": self._handle_passthrough,
            "arith.bitcast": self._handle_passthrough,
            # Call
            "tt.call": self._handle_call,
        }

    def traverse(
        self,
        sink: Intermediate | Param,
        ops: dict[Intermediate, list[Op]],
        accesses: dict[int, list["SymbolicAccess"]],
    ):
        self.ops = ops
        self.accesses = accesses
        self.current_shape = None
        expr = self._build_expr(sink)

        # Separate the pointer symbol (p{idx}) from the index expression.
        # The expr should be of the form: <ptr_symbol> + <index_expr>
        # We find the single param symbol and subtract it out.
        ptr_syms = {s for s in expr.free_symbols if s in self.param_to_tensor}

        if len(ptr_syms) != 1:
            raise SymbolicFailure("expected exactly one pointer symbol in expr")

        (ptr_sym,) = ptr_syms
        tensor_name = self.param_to_tensor[ptr_sym]
        index = expr - ptr_sym
        local_syms = index.free_symbols
        var_names = tuple(s for s in self.sym_bounds if s in local_syms)
        sizes = tuple(self.sym_bounds[s] for s in var_names)

        param_idx = int(str(ptr_sym)[1:])  # strip 'p' prefix
        tensor_name = self.arg_names[param_idx]

        accesses[param_idx] = accesses.get(param_idx, [])
        accesses[param_idx].append(
            SymbolicAccess(
                name=tensor_name,
                index=index,
                var_names=var_names,
                size=sizes,
                kinds=tuple(self.sym_kinds[s] for s in var_names),
            )
        )

    def _build_expr(self, node: Intermediate | Param) -> sympy.Expr:
        if isinstance(node, Param):
            param_name = self.arg_names[node.idx]
            param_value = self.kwargs.get(param_name)

            # Handle integers and floats as parameters
            if isinstance(param_value, (int, sympy.Integer)):
                return sympy.Integer(param_value)
            elif isinstance(param_value, (float, sympy.Float)):
                return sympy.Float(param_value)

            # Else, handle a tensor
            sym = sympy.Symbol(f"p{node.idx}")
            self.param_to_tensor[sym] = param_name
            return sym

        cache_key = (node.idx, self.current_shape)
        if cache_key in self.recursion_cache:
            return self.recursion_cache[cache_key]

        if isinstance(node, IterArg):
            cache_key = (node.idx, self.current_shape)
            init = self._build_expr(node.init)
            iv = self._build_expr(node.iv)
            # The iter_arg advances once per iteration, so scale by the
            # iteration count rather than the induction variable's value.
            lb = self._build_expr(node.iv.lb)
            iv_step = self._build_expr(node.iv.step)
            iteration = sympy.simplify((iv - lb) / iv_step)

            placeholder = sympy.Dummy("iter_arg")
            self.recursion_cache[cache_key] = placeholder
            seeded = set(self.recursion_cache)
            next_expr = self._build_expr(node.next)
            step = sympy.expand(next_expr - placeholder)
            if placeholder in step.free_symbols:
                raise SymbolicFailure("scf.for: iter_arg update is not affine")

            if any(self.sym_kinds.get(s) == ("loop",) for s in step.free_symbols):
                raise SymbolicFailure("scf.for: iter_arg step varies per iteration")
            result = init + iteration * step

            for key in set(self.recursion_cache) - seeded:
                self.recursion_cache[key] = self.recursion_cache[key].subs(
                    placeholder, result
                )

        elif isinstance(node, InductionVar):
            if ("loop", node.idx) in self.scalar_leaves:
                result = self.scalar_leaves[("loop", node.idx)]
            else:
                sym = self._next_sym()
                lb = self._build_expr(node.lb)
                ub = self._build_expr(node.ub)
                step = self._build_expr(node.step)
                self.sym_bounds[sym] = sympy.ceiling((ub - lb) / step)
                self.sym_kinds[sym] = ("loop",)
                result = lb + sym * step
                self.scalar_leaves[("loop", node.idx)] = result

        elif isinstance(node, Intermediate) and not node.fake():
            op_list = self.ops.get(node)

            assert op_list is not None  # noqa: S101
            op = op_list[0]
            name = op.name

            handler = self.op_handlers.get(name)
            if handler is None:
                raise SymbolicFailure(op.name)

            result = handler(op)
        else:
            raise SymbolicFailure("")

        self.recursion_cache[cache_key] = result
        return result

    def _next_sym(self) -> sympy.Symbol:
        # Do we want prefixes correlating to origin for readability?
        sym = sympy.Symbol(f"i{next(self._sym_counter)}")
        return sym

    def _get_bound(self, expr: sympy.Expr) -> int | None:
        """Compute upper bound for expr, returns None otherwise.

        Certain expressions accumulate redundant `div`s and `rem`s
        that can be simplified away.

        An upper bound is calculated for expr, i.e. a value `B` such that
        `expr` < `B` always hold. It is then the callers responsibility to
        perform the following simplification:
          - arith.remsi(expr, k): if B <= k, expr % k == expr  (mod dropped)
          - arith.divsi(expr, k): if B <= k, expr // k == 0    (div is zero)

        Bound derivation:
          - Plain symbol s:   B = sym_bounds[s]
          - Mod(x, k):        B = k  (regardless of x)
          - Composite expr:   Substitute each symbol's maximum
                              value (sym_bounds[s] - 1) and evaluate,
                              then add 1 for B.
        """
        from torch.utils._sympy.functions import PythonMod

        if isinstance(expr, sympy.Symbol) and expr in self.sym_bounds:
            return self.sym_bounds[expr]
        elif isinstance(expr, PythonMod):
            rhs = expr.args[1]
            if isinstance(rhs, sympy.Integer):
                return int(rhs)
        substituted = expr.subs({s: b - 1 for s, b in self.sym_bounds.items()})
        if isinstance(substituted, (sympy.Integer, sympy.core.numbers.Integer)):
            return int(substituted) + 1
        return None

    def _handle_program_id(self, op: Op) -> sympy.Expr:
        axis = op.get_int_attr("axis")
        if ("pid", axis) in self.scalar_leaves:
            return self.scalar_leaves[("pid", axis)]

        # grid may be a single TritonGridTupleType or a list[TritonGridTupleType] (one per autotuner config).
        # If a list, take the first entry — all configs share the same grid structure.
        grid = self.grid[0] if isinstance(self.grid, list) else self.grid
        bound = grid[axis]
        sym = self._next_sym()
        self.sym_bounds[sym] = bound
        self.sym_kinds[sym] = ("pid", axis)
        self.scalar_leaves[("pid", axis)] = sym
        return sym

    def _handle_make_range(self, op: Op) -> sympy.Expr:
        start = op.get_int_attr("start")
        end = op.get_int_attr("end")
        sym = self._next_sym()
        self.sym_bounds[sym] = end - start
        self.sym_kinds[sym] = ("range",)
        return start + sym

    def _handle_constant(self, op: Op) -> sympy.Expr:
        return sympy.Integer(op.get_int_attr("value"))

    def _handle_add(self, op: Op) -> sympy.Expr:
        return self._build_expr(op.args[0]) + self._build_expr(op.args[1])

    def _handle_sub(self, op: Op) -> sympy.Expr:
        return self._build_expr(op.args[0]) - self._build_expr(op.args[1])

    def _handle_mul(self, op: Op) -> sympy.Expr:
        return self._build_expr(op.args[0]) * self._build_expr(op.args[1])

    def _handle_div(self, op: Op) -> sympy.Expr:
        lhs = self._build_expr(op.args[0])
        rhs = self._build_expr(op.args[1])
        return self._handle_div_exprs(lhs, rhs)

    def _handle_min(self, op: Op) -> sympy.Expr:
        lhs = self._build_expr(op.args[0])
        rhs = self._build_expr(op.args[1])
        # NOTE: min of two sympy.Integer will fold to a constant
        return sympy.Min(lhs, rhs)

    def _handle_rem(self, op: Op) -> sympy.Expr:
        from torch.utils._sympy.functions import PythonMod

        lhs = self._build_expr(op.args[0])
        rhs = self._build_expr(op.args[1])
        bound = self._get_bound(lhs)
        if bound is not None and _provably_le(bound, rhs):
            return lhs
        return PythonMod(lhs, rhs)

    def _handle_div_exprs(self, lhs: sympy.Expr, rhs: sympy.Expr) -> sympy.Expr:
        from torch.utils._sympy.functions import FloorDiv

        bound = self._get_bound(lhs)
        if bound is not None and _provably_le(bound, rhs):
            return sympy.Integer(0)
        return FloorDiv(lhs, rhs)

    def _handle_passthrough(self, op: Op) -> sympy.Expr:
        return self._build_expr(op.args[0])

    def _handle_shape_context(self, op: Op) -> sympy.Expr:
        out_shape = op.get_list_attr("out_shape")
        prev_shape = self.current_shape
        self.current_shape = out_shape
        result = self._build_expr(op.args[0])
        self.current_shape = prev_shape
        return result

    def _handle_call(self, op: Op) -> sympy.Expr:
        func_name = op.fn_call_name

        if func_name is None:
            raise SymbolicFailure("tt.call: func_name is None")

        if "triton.language.standard.cdiv" in func_name:
            fn_ops = self.functions[func_name]
            call_args = [self._build_expr(arg) for arg in op.args]

            # Calls with the same constexpr divisor share one callee, whose
            # nodes would otherwise be cached by the first call's arguments;
            # evaluate each call with its own cache.
            saved_ops, saved_arg_names, saved_kwargs, saved_cache = (
                self.ops,
                self.arg_names,
                self.kwargs,
                self.recursion_cache,
            )
            self.ops = fn_ops
            self.arg_names = tuple(f"_arg{i}" for i in range(len(call_args)))
            self.kwargs = {f"_arg{i}": v for i, v in enumerate(call_args)}
            self.recursion_cache = {}

            try:
                for op_list in fn_ops.values():
                    fn_op = op_list[0]
                    if fn_op.name in ("arith.divsi", "arith.divui"):
                        dividend = self._build_expr(fn_op.args[0])
                        divisor = self._build_expr(fn_op.args[1])
                        return self._handle_div_exprs(dividend, divisor)
            finally:
                self.ops = saved_ops
                self.arg_names = saved_arg_names
                self.kwargs = saved_kwargs
                self.recursion_cache = saved_cache

        raise SymbolicFailure(f"tt.call: unhandled func_name ({func_name})")


def extract_store_accesses(
    kernel: Any,
    kwargs: dict[str, Any],
    tma_descriptor_metadata: Any,
    grid: Any,
) -> list[SymbolicAccess]:
    """Symbolic index of every tt.store in the kernel body. Raises
    SymbolicFailure (or any exception from TTIR generation) when an index
    cannot be built."""
    ttir_module, ordered_arg_names = generate_ttir(
        kernel, kwargs, tma_descriptor_metadata
    )
    functions = ttir_to_functions(ttir_module)
    kernel_name = next(iter(functions.keys()))
    ops = functions[kernel_name]

    sinks: list[Param | Intermediate] = []
    for op_list in ops.values():
        for op in op_list:
            if op.name == "tt.store":
                sinks.append(op.args[0])
            elif op.name in (
                "tt.descriptor_store",
                "tt.experimental_descriptor_store",
                "tt.atomic_rmw",
                "tt.atomic_cas",
            ):
                raise SymbolicFailure(op.name)

    analyzer = SymbolicAnalyzer(functions, kwargs, tuple(ordered_arg_names), grid)
    accesses: dict[int, list[SymbolicAccess]] = {}
    for sink in sinks:
        analyzer.traverse(sink, ops, accesses)
    return [acc for i in sorted(accesses) for acc in accesses[i]]


def _store_layout(acc: SymbolicAccess, last_dim: int) -> tuple[str, list[int]]:
    """Read the output layout off a store index. Returns ("row", [T]),
    ("flat", [T]) or ("2d", [T_rows, T_cols]); raises ValueError otherwise.

    Only the range symbols' coefficients and the program id's coefficient
    are read. The rest of the index (the pid arithmetic of a 2D kernel) is
    only required to be free of range symbols, since pid_remap names it.
    """
    index = sympy.expand(acc.index)
    kinds = dict(zip(acc.var_names, acc.kinds))
    bounds = dict(zip(acc.var_names, acc.size))
    if any(k == ("loop",) for k in kinds.values()):
        raise ValueError("store index depends on a loop variable")
    ranges = [s for s in acc.var_names if kinds[s] == ("range",)]

    coeffs = {}
    rest = index
    for r in ranges:
        c = index.coeff(r)
        if not c.is_Integer:
            raise ValueError(f"range {r} has non-constant coefficient {c}")
        coeffs[r] = int(c)
        rest = rest - c * r
    rest = sympy.expand(rest)
    if rest.free_symbols & set(ranges):
        raise ValueError("range symbols are not affine in the store index")

    if len(ranges) == 1:
        (r,) = ranges
        tile = int(bounds[r])
        if coeffs[r] != 1:
            raise ValueError("lanes of a 1D tile are not contiguous")
        pids = [s for s in rest.free_symbols if kinds.get(s, (None,))[0] == "pid"]
        if rest.free_symbols != set(pids) or len(pids) > 1:
            raise ValueError("1D store index has more than one program id")
        if not pids:
            raise ValueError("1D store index has no program id")
        (pid,) = pids
        if kinds[pid] != ("pid", 0):
            raise ValueError("1D store index uses a program id other than axis 0")
        stride = sympy.simplify(rest / pid)
        if not stride.is_Integer:
            raise ValueError(f"program id has non-constant coefficient {stride}")
        stride = int(stride)
        if stride == last_dim and tile >= last_dim:
            return "row", [tile]
        if stride == tile:
            return "flat", [tile]
        raise ValueError(
            f"program id coefficient {stride} is neither the row length "
            f"{last_dim} nor the tile {tile}"
        )

    if len(ranges) == 2:
        col = [r for r in ranges if coeffs[r] == 1]
        row = [r for r in ranges if coeffs[r] == last_dim]
        if len(col) != 1 or len(row) != 1 or col[0] == row[0]:
            raise ValueError(
                f"2D store is not row-major over the output (coefficients {coeffs})"
            )
        return "2d", [int(bounds[row[0]]), int(bounds[col[0]])]

    raise ValueError(f"store index has {len(ranges)} range symbols")


@dataclasses.dataclass(frozen=True)
class InferredTile:
    contract: str
    values: list[list[int]]


def infer_output_tile(
    kernel: Any,
    configs: list[Any],
    kernel_args: dict[str, Any],
    tma_descriptor_metadata: Any,
    grid: list[Any],
    out_name: str,
    last_dim: int,
) -> tuple[InferredTile | None, str]:
    per_config = [c.kwargs for c in configs] or [{}]
    grids = grid if isinstance(grid, list) else [grid]
    if len(grids) != len(per_config):
        grids = [grids[0]] * len(per_config)

    layouts = []
    for cfg_kwargs, cfg_grid in zip(per_config, grids):
        kwargs = {**kernel_args, **cfg_kwargs}
        try:
            writes = extract_store_accesses(
                kernel, kwargs, tma_descriptor_metadata, cfg_grid
            )
        except SymbolicFailure as e:
            return None, f"symbolic analysis failed at {e.op_name!r}"
        except Exception as e:
            return None, f"symbolic analysis failed: {type(e).__name__}: {e}"
        stores = [w for w in writes if w.name == out_name]
        if len(stores) != 1:
            return None, f"{len(stores)} stores to the output"
        try:
            layouts.append(_store_layout(stores[0], last_dim))
        except ValueError as e:
            return None, str(e)

    contracts = {contract for contract, _ in layouts}
    if len(contracts) != 1:
        return None, f"configs disagree on the layout: {sorted(contracts)}"
    (contract,) = contracts
    return InferredTile(contract, [tiles for _, tiles in layouts]), ""
