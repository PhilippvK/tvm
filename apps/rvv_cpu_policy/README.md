<!--
Licensed to the Apache Software Foundation (ASF) under one
or more contributor license agreements.  See the NOTICE file
distributed with this work for additional information
regarding copyright ownership.  The ASF licenses this file
to you under the Apache License, Version 2.0 (the
"License"); you may not use this file except in compliance
with the License.  You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing,
software distributed under the License is distributed on an
"AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
KIND, either express or implied.  See the License for the
specific language governing permissions and limitations
under the License.
-->

# RVV and IME experiments for TVM 0.18

The port targets PhilippvK/tvm develop_v0.18.0_clean at
a5733628203c20ef9fc702e281a974317f638e2f. It uses TVM 0.18 TIR, Relax,
NDArray, PackedFunc and the fork's timestamped RunnerResult. The LLVM 18
target uses generic-rv64 with explicit vector, FP16 and Zvl256b features.
Use a board supporting these features. Check the actual vector length before
using tuned artifacts. The native kernels require exactly 256 bits.

## Host setup

Start in the TVM repository root with its submodules initialized. Use a
dedicated Python environment with TVM 0.18 dependencies, NumPy, SciPy,
ml_dtypes, pytest, anytree and XGBoost. Use LLVM with host and RISC-V targets.

    cmake -S . -B build -G Ninja -DUSE_LLVM=/usr/bin/llvm-config-18 -DUSE_RPC=ON
    cmake --build build --target tvm --parallel 8
    export PYTHONPATH="$PWD/python"
    export TVM_LIBRARY_PATH="$PWD/build"
    app=apps/rvv_cpu_policy
    refs="$PWD/$app/reference/resnet8-validation32"
    python3 -c 'import tvm; print(tvm.__version__, tvm.__file__)'
    python3 -m pytest -q --confcutdir="$app" "$app"
    python3 -m pytest -q tests/python/tir-transform/test_tir_transform_vectorize.py \
        tests/python/meta_schedule/test_meta_schedule_feature_extractor_per_store_feature.py

The fork needs its default micro postprocessor registered even to construct
the LLVM postprocessor table. The other compiler fixes retain the body of
an opaque let when scalarizing, preserve A/B/C tile offsets and parent B
strides, and estimate scalable storage using LLVM width. The feature extractor
keeps the existing scalar byte estimate for unrecognized targets. Fixed
types are unchanged. The CPU policy attributes are opt-in.

## Correctness before timing

    python3 "$app/benchmark_dense.py" --prepare-only --shape 512,512,512 --dtype u8i8

Repeat with i8i8, f16 and f32. Inspect design_spaces.json, the emitted
assembly and the tensorized flag. The generic and RVV arms share a target.
The comparison uses the fork's two scheduling policies. It does not recreate
historical PR builds. Use a fresh output directory for each configuration.
The runner checks a random input twice to detect accidental accumulation.
Winners must pass extrema, zero and cancellation checks too. Failed candidates
consume budget. FP16 uses the original strict FP64 tolerance and can reject a
correct serial FP16 result. diagnose_saved.py replays 512-cubed seed 0 records
and compares separate and fused half-precision rounding. Do not reuse traces
from TVM 0.27.

For a new oracle, install the tflite schema package, flatbuffers and
ai-edge-litert or tflite-runtime. Download the MLPerf Tiny image classification
[quantized ResNet8](https://github.com/mlcommons/tiny/blob/master/benchmark/training/image_classification/trained_models/pretrainedResnet_quant.tflite).
The operator 9 scripts check model SHA256
3c002613d1b2475eb51dd78dfb85a546c8ae658dee71cf6ade43b022fe205415.

    python3 "$app/export_tflite_reference.py" --model pretrainedResnet_quant.tflite \
        --samples 32 --output "$refs"
    python3 "$app/resnet8_model.py" --references "$refs" --target host
    python3 "$app/run_policy.py" --references "$refs" --prepare-only \
        --policies mixed --offline-weights --generated-policy
    python3 "$app/layer9/run.py" --references "$refs" --vector-epilogue --prepare-only
    python3 "$app/layer9/tuning/run.py" --references "$refs" --prepare-only
    python3 "$app/layer9/layout/run.py" --references "$refs" --prepare-only
    python3 "$app/validate.py" --prepare-only
    python3 "$app/ime_slide/check_tensor_intrin.py"

The model harness checks 16 operator boundaries and the final output per
example. The random examples exercise numerical equivalence, not accuracy.
Operator 9 uses M=N=64 and K=576. The RVV default uses 4x32 tiles with
32-column constant weights. The IME default uses 8x16. The tuning driver
varies worker count and assignment order. Layout compares 4x32 and 8x16
with 16- or 32-column RVV weights. The IME slide prototype is separate.
Its guarded variant widens the declared activation region in TIR after
blockizing because 0.18 lacks ScheduleAnnotateBufferAccess. The trace after
that rewrite starts from the rewritten function.

## X60 board

Build the matching TVM 0.18 runtime with RPC, native thread pool and no
OpenMP. Use an isolated RPC session with eight workers, Linux CPUs 0 through
7 available and IME on CPUs 0 through 3. Run synchronously. Parallel barriers
inside annotated regions are unsupported. Use a vendor toolchain accepting
vmadot and vmadotus. From the board checkout root run

    export TVM_NUM_THREADS=8
    export TVM_ROOT="$PWD"
    export LD_LIBRARY_PATH="$TVM_ROOT/build:$LD_LIBRARY_PATH"
    cd apps/rvv_cpu_policy
    gcc -O3 -march=rv64gcv -fno-stack-protector -fPIC -c \
        rvv.c rvv_epilogue.c tile_adapters.c ime.S ime_packed8.S
    g++ -O3 -std=c++17 -march=rv64gcv -fPIC -shared \
        -I"$TVM_ROOT/include" -I"$TVM_ROOT/3rdparty/dlpack/include" \
        -I"$TVM_ROOT/3rdparty/dmlc-core/include" \
        -DDMLC_USE_LOGGING_LIBRARY='<tvm/runtime/logging.h>' \
        native.cc rvv.o rvv_epilogue.o tile_adapters.o ime.o ime_packed8.o \
        -L"$TVM_ROOT/build" -ltvm_runtime -o policy.so

Start the matching RPC server with the same environment. Forward its port
to localhost:9090. Copy policy.so to the host working directory, or supply
--extension. The scripts upload the extension and retain its module while
using global functions registered in that RPC session. Use one fresh server
session per driver to avoid duplicate registrations.

    python3 "$app/validate.py" --extension policy.so
    python3 "$app/run_policy.py" --references "$refs" --offline-weights --generated-policy
    python3 "$app/layer9/run.py" --references "$refs" --vector-epilogue
    python3 "$app/layer9/tuning/run.py" --references "$refs"
    python3 "$app/layer9/layout/run.py" --references "$refs"
    python3 "$app/run_campaign.py" --references "$refs" --suite resnet8
    python3 "$app/run_campaign.py" --suite dense --output artifacts/dense-campaign

validate.py intentionally moves a worker to exercise the affinity rejection
path and restores its placement. The separate ime_slide/tvm_poc.py driver
takes --board user@host, builds its own helper over SSH and forwards RPC.
It also requires vendor slide instructions. The dense and ResNet8 scheduling
campaigns use TVM-generated code and do not load policy.so.

## Validation during the port

The LLVM 18 host build produced baseline and tensorized RVV archives for all
four 512-cubed GEMMs. The untuned host graph passed 544 exact checks on the
32 saved examples. Mixed-policy ResNet8, layer 9, tile search and weight
layout archives cross-compiled. The RVV C kernels compiled for RISC-V and
native.cc passed a host syntax check. The generic assembler could not assemble
the vendor IME mnemonics. Board linking, execution, affinity and timing remain
unverified. Do not infer board performance from host results.
