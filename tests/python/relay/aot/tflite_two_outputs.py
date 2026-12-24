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
"""Generate the named-output TFLite fixture in a process without TVM's LLVM library."""

import sys
from pathlib import Path

import numpy as np
import tensorflow as tf


def create_tflite_graph_two_outs(ifm_shape):
    """Build two quantized convolutions with independent outputs."""
    padding = "VALID"
    strides = (1, 1)
    dilation = (1, 1)
    kernel_shape = (3, 2)

    class Model(tf.Module):
        """Simple TFLite test model"""

        @tf.function
        def tf_function(self, tf_input_x):
            """Single TFLite function with two convolutions"""
            tf_strides = [1, strides[0], strides[1], 1]
            filter_shape = [kernel_shape[0], kernel_shape[1], 3, 3]
            filter1 = tf.constant(
                np.arange(np.prod(filter_shape)).reshape(filter_shape),
                dtype=tf.float32,
            )
            first_conv2d = tf.nn.conv2d(
                tf_input_x,
                filters=filter1,
                strides=tf_strides,
                padding=padding,
                dilations=dilation,
            )
            first_conv2d = tf.nn.relu(first_conv2d)

            filter2 = tf.constant(
                1000 + np.arange(np.prod(filter_shape)).reshape(filter_shape),
                dtype=tf.float32,
            )
            second_conv2d = tf.nn.conv2d(
                tf_input_x,
                filters=filter2,
                strides=strides,
                padding=padding,
                data_format="NHWC",
                dilations=dilation,
            )
            second_conv2d = tf.nn.relu(second_conv2d)
            return first_conv2d, second_conv2d

    model = Model()
    concrete_func = model.tf_function.get_concrete_function(
        tf.TensorSpec(ifm_shape, dtype=tf.float32)
    )

    # Convert the model
    def representative_dataset():
        rng = np.random.default_rng(0)
        for _ in range(100):
            data = rng.random(ifm_shape)
            yield [data.astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func])
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return converter.convert()


if __name__ == "__main__":
    Path(sys.argv[1]).write_bytes(create_tflite_graph_two_outs(tuple(map(int, sys.argv[2:]))))
