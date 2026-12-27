# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

"""Guarded Q31 high-word lowering for scalar epilogues with offline operands."""

from math import prod

from tvm import relay, tir


def high_word(x, multiplier, shift, *, double):
    """Emit exact scaling after checking the preconditions in HighWord.

    A single rounding can drop the low product word when s >= 2. For the
    two-round case let a=floor(x*m/2**30), h=floor((a+1)/2). Combining
    h with RoundingDivideByPOT gives the second expression below. Using
    x<0 for h<0 is exact even when h rounds to zero, since s>=1.

    The casts express the signed/unsigned high multiply without a target
    builtin. In particular doubling m uses unsigned arithmetic and doubling
    a possibly negative x uses multiplication, never a signed left shift.
    """
    if double:
        # Keep a word-sized boundary before widening. Otherwise the TIR
        # simplifier distributes a 64-bit multiplication into the bias
        # and the dot, defeating RV32's signed-by-unsigned high multiply.
        two = tir.const(2, "uint32")
        doubled = tir.Cast("int32", tir.Cast("uint32", x) * two)
        lhs = tir.Cast("int64", doubled)
        rhs = tir.Cast("int64", tir.Cast("uint32", multiplier) * two)
        high = tir.Cast("int32", (lhs * rhs) >> 32)
        correction = tir.Cast("int32", x < 0) * 2
        return (high + 1 + (tir.const(1, "int32") << shift) - correction) >> (shift + 1)
    product = tir.Cast("int64", x) * tir.Cast("int64", multiplier)
    high = tir.Cast("int32", product >> 32)
    return (high + (tir.const(1, "int32") << (shift - 2))) >> (shift - 1)


class HighWord:
    """Prove a complete epilogue for every possible signed input.

    The proof concerns the original reduction and its folded bias. Neither
    observed activations nor estimates from a tuning run may enter it.
    All entries of each constant table must qualify. Matching by buffer
    identity matters because fused primitives can reuse parameter names.
    """

    def __init__(self, func, arguments, work, double):
        self.mode = None
        self.double = double
        self.tables = {
            func.buffer_map[p].data: value
            for p, value in zip(func.params, arguments)
            if isinstance(value, relay.Constant)
        }
        self.channels = work.outputs[0].shape[-1]
        self.k = prod(work.inputs[1].shape) // self.channels
        self.weight = arguments[1]

    def _range(self, value):
        if value.dtype != "int32":
            return None
        if isinstance(value, tir.IntImm):
            return int(value), int(value)
        if isinstance(value, tir.BufferLoad):
            table = self.tables.get(value.buffer.data)
            if table is not None and table.data.dtype == "int32":
                data = table.data.numpy()
                if data.size:
                    return int(data.min()), int(data.max())
        return None

    def _bounded(self, value, acc):
        if value.same_as(acc):
            bias = 0
        elif isinstance(value, tir.Add) and (value.a.same_as(acc) or value.b.same_as(acc)):
            bounds = self._range(value.b if value.a.same_as(acc) else value.a)
            if bounds is None:
                return False
            bias = max(map(abs, bounds))
        else:
            return False
        # Both signed input and kernel codes lie in [-128,127]. Real zero
        # padding is a valid input code. Padded weight columns are zero.
        if self.k * 128 * 128 + bias < 1 << 29:
            return True
        if not isinstance(self.weight, relay.Constant):
            return False
        rows = self.weight.data.numpy()
        if rows.shape == (self.channels // 16, self.k, 16, 1):
            rows = rows.transpose(0, 2, 1, 3).reshape(self.channels, self.k)
        if rows.ndim != 2 or rows.shape[0] != self.channels or rows.dtype != "int8":
            return False
        # Tighten only if needed. Widen before taking abs(-128).
        peak = int(abs(rows.astype("int64")).sum(axis=1).max())
        return 128 * peak + bias < 1 << 29

    def _parameters(self, node, acc):
        if not isinstance(node, tir.Call) or node.dtype != "int32":
            return None
        op = getattr(node.op, "name", None)
        if op == "tir.q_multiply_shift_per_axis":
            x, m, _, s, q, left, right = node.args
            if not all(isinstance(v, tir.IntImm) for v in (left, right)):
                return None
            if int(left) or not int(right):
                return None
        elif op == "tir.q_multiply_shift":
            x, m, q, exponent = node.args
            if not isinstance(exponent, tir.IntImm) or not -31 <= int(exponent) < 0:
                return None
            if not self.double and isinstance(m, tir.IntImm) and int(m) == 1 << 30:
                # The ordinary scalar lowering already uses just a shift here.
                return None
            s = tir.const(-int(exponent), "int32")
        else:
            return None
        if x.dtype != "int32" or not isinstance(q, tir.IntImm) or int(q) != 31:
            return None
        mb, sb = self._range(m), self._range(s)
        if mb is None or sb is None or mb[0] < 0:
            return None
        if self.double:
            if not 1 <= sb[0] <= sb[1] <= 21 or not self._bounded(x, acc):
                return None
        elif not 2 <= sb[0] <= sb[1] <= 31:
            return None
        self.mode = "double_mulhsu_v1" if self.double else "single_mulh_v1"
        return x, m, s

    def _rewrite(self, node, acc):
        proved = self._parameters(node, acc)
        return high_word(*proved, double=self.double) if proved else None

    def position_parameters(self, finish, rank):
        """Recognize the entire signed store, then bind only its channel axis.

        Accept scalar constants and direct per-channel loads. A proved
        multiply alone does not justify replacing the other consumers.
        """
        acc = tir.Var("sum", "int32")
        indices = tuple(tir.Var(f"axis{i}", "int32") for i in range(rank))
        channel = indices[-1]
        expr = finish(acc, indices)

        def clamp(node, kind, limit):
            if isinstance(node, kind) and isinstance(node.b, tir.IntImm) and int(node.b) == limit:
                return node.a
            raise ValueError("expected exact signed INT8 clamp")

        if not self.double or not isinstance(expr, tir.Cast) or expr.dtype != "int8":
            raise ValueError("expected exact double rounding to INT8")
        value = clamp(clamp(expr.value, tir.Max, -128), tir.Min, 127)
        offset = tir.const(0, "int32")
        if isinstance(value, tir.Add):
            value, offset = (
                (value.a, value.b) if isinstance(value.a, tir.Call) else (value.b, value.a)
            )
        proof = self._parameters(value, acc)
        bounds = self._range(offset)
        if proof is None or bounds is None or not -128 <= bounds[0] <= bounds[1] <= 127:
            raise ValueError("cannot prove exact lane requantization")
        x, m, s = proof
        bias = tir.const(0, "int32")
        if isinstance(x, tir.Add):
            bias = x.b if x.a.same_as(acc) else x.a
        params = (bias, m, s, offset)
        for param in params:
            if isinstance(param, tir.IntImm):
                continue
            # _parameters and _range require constant tables. Verify
            # the index as well, including Relay's int64 index casts.
            if isinstance(param, tir.BufferLoad):
                size = tuple(map(int, param.buffer.shape))
                if size == () and not param.indices:
                    continue
                if len(param.indices) == 1:
                    idx = param.indices[0]
                    if isinstance(idx, tir.Cast) and idx.dtype in ("int32", "int64"):
                        idx = idx.value
                    if size == (self.channels,) and idx.same_as(channel):
                        continue
                    if size == (1,) and isinstance(idx, tir.IntImm) and int(idx) == 0:
                        continue
            raise ValueError("expected invariant scalar or per-channel parameters")

        def load(oc):
            return tuple(tir.stmt_functor.substitute(v, {channel: oc}) for v in params)

        return load

    def __call__(self, expr, acc):
        return tir.stmt_functor.ir_transform(
            tir.Evaluate(expr), None, lambda node: self._rewrite(node, acc), ["tir.Call"]
        ).value
