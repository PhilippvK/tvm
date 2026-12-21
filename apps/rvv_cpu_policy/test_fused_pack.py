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
from fused_pack import fused_im2col_pack


@pytest.mark.parametrize('kind',['rvv','ime'])
def test_fused_pack_signed_inputs_and_padding(kind):
    function=fused_im2col_pack(kind)
    rt=tvm.build(function,target="llvm -mtriple=x86_64-linux-gnu")
    rng=np.random.default_rng(42)
    inputs=[rng.integers(-128,128,(1,8,8,64),dtype='int8'),
            np.full((1,8,8,64),127,dtype='int8'),np.full((1,8,8,64),-128,dtype='int8')]
    for x in inputs:
        image=np.pad(x.astype('int16')+128,((0,0),(1,1),(1,1),(0,0)))
        expected=np.stack([image[0,h:h+3,w:w+3,:].reshape(576) for h in range(8) for w in range(8)]).astype('uint8')
        if kind=='ime':expected=expected.reshape(8,8,72,8).transpose(0,2,1,3).reshape(8,4608)
        arg=tvm.nd.array(x)
        out=tvm.nd.array(np.full(expected.shape,77,dtype='uint8'))
        for _ in range(2):
            rt(arg,out)
            np.testing.assert_array_equal(out.numpy(),expected)
