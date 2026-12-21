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
import tvm
from tvm import relax


def weight_layout(weights, kind, column_block=None):
    """Describe the selected CPU kernel layout using compiler-visible Relax ops."""
    n,k=map(int,weights.struct_info.shape)
    nr=int(column_block) if column_block is not None else (16 if kind=='ime' else 32)
    if nr not in (16,32) or (kind=='ime' and nr!=16):
        raise ValueError('Unsupported backend weight column block')
    kp=(k+7)//8*8 if kind=='ime' else k
    npad=(n+nr-1)//nr*nr
    value=weights
    if npad!=n or kp!=k:
        value=relax.op.nn.pad(value,[0,npad-n,0,kp-k],pad_value=0)
    if kind=='ime':
        value=relax.op.reshape(value,(npad//nr,nr,kp//8,8))
        value=relax.op.permute_dims(value,[0,2,1,3])
    else:
        value=relax.op.astype(value,'int16')
        value=relax.op.reshape(value,(npad//nr,nr,kp))
        value=relax.op.permute_dims(value,[0,2,1])
    return relax.op.reshape(value,(npad//nr,nr*kp))


from tvm.relax.expr_functor import PyExprMutator, mutator


@mutator
class _InsertWeightLayouts(PyExprMutator):
    def __init__(self, mod):
        super().__init__(mod)
        self.mod=mod

    def visit_call_(self, call):
        call=super().visit_call_(call)
        if call.op != tvm.ir.Op.get("relax.call_tir"):
            return call
        callee=self.mod[call.args[0]]
        kind=callee.attrs.get("poc.cpu_weight_layout") if callee.attrs else None
        if kind is None or callee.attrs.get("poc.weights_prepared",0):
            return call
        inputs=list(call.args[1].fields)
        inputs[1]=self.builder_.emit(weight_layout(inputs[1],str(kind),callee.attrs.get('poc.cpu_weight_block')))
        return relax.Call(call.op,[call.args[0],relax.Tuple(inputs),*call.args[2:]],
                          attrs=call.attrs,sinfo_args=call.sinfo_args,span=call.span)


@tvm.transform.module_pass(opt_level=0)
def FoldCPUWeightPacking(mod, ctx):
    """Select layouts from kernel attributes and fold constant packing in TVM."""
    rewriter=_InsertWeightLayouts(mod)
    for gv,func in mod.functions_items():
        if isinstance(func,relax.Function):
            rewriter.builder_.update_func(gv,rewriter.visit_expr(func))
    packed=rewriter.builder_.get()
    for gv,func in list(packed.functions_items()):
        if isinstance(func,tvm.tir.PrimFunc) and func.attrs and func.attrs.get("poc.cpu_weight_layout"):
            packed.update_func(gv,func.with_attr("poc.weights_prepared",1))
    return tvm.transform.Sequential([
        relax.transform.LegalizeOps(),
        relax.transform.FoldConstant(),
        relax.transform.DeadCodeElimination(),
    ])(packed)
