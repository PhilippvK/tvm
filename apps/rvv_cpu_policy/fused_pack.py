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
"""Generate im2col directly in the native GEMM activation layout."""
import tvm
from tvm import te,tir


def fused_im2col_pack(kind):
    x=te.placeholder((1,8,8,64),'int8',name='input')
    shape=(8,4608) if kind=='ime' else (64,576)
    def compute(i,j):
        if kind=='ime':
            row=i*8+(j//8)%8
            reduction=(j//64)*8+j%8
        else:
            row=i
            reduction=j
        h=row//8+reduction//192-1
        w=row%8+(reduction//64)%3-1
        channel=reduction%64
        return tir.if_then_else(tir.all(h>=0,h<8,w>=0,w<8),
            (x[0,h,w,channel].astype('int32')+128).astype('uint8'),tir.const(0,'uint8'))
    packed=te.compute(shape,compute,name='fused_im2col_pack')
    func=te.create_prim_func([x,packed])
    sch=tir.Schedule(func)
    block=sch.get_block('fused_im2col_pack')
    outer,inner=sch.get_loops(block)
    if kind=='ime':
        reduction,row,channel=sch.split(inner,factors=[72,8,8])
    else:
        reduction,channel=sch.split(inner,factors=[9,64])
    sch.parallel(outer)
    sch.vectorize(channel)
    return sch.mod['main']
