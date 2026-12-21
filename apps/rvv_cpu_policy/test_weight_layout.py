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
import numpy as np
import pytest
import tvm
from tvm import relax
from weight_layout import weight_layout, FoldCPUWeightPacking


@pytest.mark.parametrize('kind,block',[('rvv',None),('ime',None),('rvv',16)])
@pytest.mark.parametrize('shape',[(10,27),(17,9),(64,576)])
def test_constant_weight_layout(kind,block,shape):
    n,k=shape
    weights=np.random.default_rng(42).integers(-128,128,size=shape,dtype='int16').astype('int8')
    nr=block if block is not None else (16 if kind=='ime' else 32)
    kp=(k+7)//8*8 if kind=='ime' else k
    npad=(n+nr-1)//nr*nr
    expected=np.zeros((npad//nr,nr*kp),dtype='int8' if kind=='ime' else 'int16')
    for col in range(n):
        for reduction in range(k):
            index=((reduction//8)*nr+col%nr)*8+reduction%8 if kind=='ime' else reduction*nr+col%nr
            expected[col//nr,index]=weights[col,reduction]
    bb=relax.BlockBuilder()
    with bb.function('main',[]):
        with bb.dataflow():
            result=bb.emit_output(weight_layout(relax.const(weights),kind,block))
        bb.emit_func_output(result)
    mod=FoldCPUWeightPacking(bb.get())
    constants=[]
    relax.analysis.post_order_visit(mod['main'],lambda node: constants.append(node) if isinstance(node,relax.Constant) else None)
    matching=[node.data.numpy() for node in constants if hasattr(node.data,'numpy') and tuple(node.data.shape)==expected.shape]
    assert len(matching)==1
    np.testing.assert_array_equal(matching[0],expected)
    assert 'R.call_tir' not in mod.script()
    assert 'R.permute_dims' not in mod.script()
    tvm.ir.assert_structural_equal(mod,FoldCPUWeightPacking(mod))
