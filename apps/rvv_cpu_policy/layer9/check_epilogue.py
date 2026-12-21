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
import tvm
from qnn_conv import requantize_numpy


def check_requant_boundaries(extension,device,vector=False):
    values=np.array([-(1<<31),-(1<<31)+1,-(1<<30),-(1<<30)+1,-65537,-65536,-32769,-32768,-3,-2,-1,0,1,2,3,32767,32768,65535,65536,(1<<30)-1,(1<<31)-2,(1<<31)-1],dtype='int64')
    multipliers=np.resize(np.array([1,(1<<30)-1,1<<30,(1<<31)-1],dtype='int32'),64)
    rows=[]
    implementations=['poc_test_requant','poc_test_requant_vector'] if vector else ['poc_test_requant']
    for shift in [-31,-16,-7,-1,0,1,3]:
        scale=1<<max(shift,0)
        acc=np.broadcast_to(np.clip(values,-(1<<31)//scale,((1<<31)-1)//scale)[:,None],(len(values),64)).astype('int32').copy()
        shifts=np.full(64,shift,dtype='int32');bias=np.zeros(64,dtype='int32')
        for zero,bounds in [(0,[-128,127]),(-128,[-128,127]),(-23,[-23,127]),(127,[-128,127])]:
            args=[tvm.nd.array(a,device=device) for a in [acc,bias,multipliers,shifts,np.array([zero,*bounds],dtype='int32')]]
            out=tvm.nd.array(np.full(acc.shape,77,dtype='int8'),device=device)
            expected=requantize_numpy(acc,multipliers,shifts,zero,bounds)
            for implementation in implementations:
                for call in range(2):
                    extension[implementation](*args,out)
                    np.testing.assert_array_equal(out.numpy(),expected)
            rows.append({'shift':shift,'zero_point':zero,'bounds':bounds,'exact':True,'elements':int(acc.size),'calls':2,'implementations':implementations})
    if vector:
        rng=np.random.default_rng(2026)
        shifts=np.resize(np.array([-31,-16,-7,-1,0,1,3],dtype='int32'),64)
        multipliers=rng.integers(1,1<<31,64,dtype='int32')
        bias=rng.integers(-100000,100001,64,dtype='int32')
        value=rng.integers(-(1<<27),1<<27,(64,64),dtype='int32')
        acc=(value.astype('int64')-bias).astype('int32')
        for zero,bounds in [(127,[-128,127]),(42,[-100,100]),(-37,[-37,127])]:
            args=[tvm.nd.array(a,device=device) for a in [acc,bias,multipliers,shifts,np.array([zero,*bounds],dtype='int32')]]
            out=tvm.nd.array(np.full(acc.shape,77,dtype='int8'),device=device)
            expected=requantize_numpy(value,multipliers,shifts,zero,bounds)
            for implementation in implementations:
                for call in range(2):
                    extension[implementation](*args,out)
                    np.testing.assert_array_equal(out.numpy(),expected)
            rows.append({'shift':'mixed per lane','zero_point':zero,'bounds':bounds,'exact':True,'elements':int(acc.size),'calls':2,'implementations':implementations})
    if vector:
        # Every supported shift, mixed within one vector, at the safe int32
        # left-shift endpoints. Include zero multiplier and both signs.
        shifts=np.resize(np.arange(-31,31,dtype='int32'),64)
        scales=np.left_shift(np.int64(1),np.maximum(shifts,0))
        acc=np.minimum(np.maximum(values[:,None],-(1<<31)//scales),((1<<31)-1)//scales).astype('int32')
        bias=np.zeros(64,dtype='int32')
        multipliers=np.resize(np.array([0,1,(1<<30)-1,1<<30,(1<<31)-1],dtype='int32'),64)
        zero=37;bounds=[-128,127]
        args=[tvm.nd.array(a,device=device) for a in [acc,bias,multipliers,shifts,np.array([zero,*bounds],dtype='int32')]]
        out=tvm.nd.array(np.full(acc.shape,77,dtype='int8'),device=device)
        expected=requantize_numpy(acc,multipliers,shifts,zero,bounds)
        for implementation in implementations:
            for call in range(2):
                extension[implementation](*args,out)
                np.testing.assert_array_equal(out.numpy(),expected)
        rows.append({'shift':'all -31..30 per lane','zero_point':zero,'bounds':bounds,'exact':True,'elements':int(acc.size),'calls':2,'implementations':implementations})
    return rows
