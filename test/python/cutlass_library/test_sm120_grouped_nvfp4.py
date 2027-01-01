#################################################################################################
#
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
#################################################################################################

"""
Tests that cutlass_library emits grouped NVFP4 (ue4m3) block-scaled GEMM kernels on SM120
with cutlass::nv_float4_t operands and valid narrow-N epilogue tile filtering.
"""

import argparse
import os
import sys
import unittest

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
_PYTHON_DIR = os.path.join(_REPO_ROOT, "python")
if _PYTHON_DIR not in sys.path:
    sys.path.insert(0, _PYTHON_DIR)

from cutlass_library.gemm_operation import EmitGemmUniversal3xInstance
from cutlass_library.generator import (
    GenerateSM100_TensorOp_fp4_UMMA_gemm_with_block_scaled,
    GenerateSM120,
    GenerateSM120_TensorOp_fp4_UMMA_gemm_with_block_scaled,
    Manifest,
)
from cutlass_library.library import (
    DataType,
    DataTypeSize,
    GemmKind,
    KernelScheduleType,
)


def _make_manifest(architectures="120a", kernels="all"):
    args = argparse.Namespace(
        operations="gemm",
        architectures=architectures,
        kernels=kernels,
        ignore_kernels="",
        exclude_kernels="",
        kernel_filter_file=None,
        selected_kernel_list=None,
        cuda_version="13.0",
        curr_build_dir="/tmp/cutlass_library_test",
        disable_cutlass_package_imports=True,
        instantiation_level="default",
        filter_by_cc=True,
        disable_full_archs_compilation=False,
    )
    return Manifest(args)


class Sm120GroupedNvfp4GeneratorTest(unittest.TestCase):
    def test_grouped_nvfp4_emission_and_schedules(self):
        manifest = _make_manifest(architectures="120a", kernels="all")
        GenerateSM120_TensorOp_fp4_UMMA_gemm_with_block_scaled(
            manifest, "13.0", gemm_kind=GemmKind.GroupedBlockScaledUniversal3x
        )

        ops = list(manifest.operations_by_name.values())
        ue4m3_ops = [op for op in ops if op.ScaleFactorA == DataType.ue4m3]
        ue8m0_ops = [op for op in ops if op.ScaleFactorA == DataType.ue8m0]

        self.assertEqual(len(ue8m0_ops), 133)
        self.assertEqual(len(ue4m3_ops), 105)

        schedules = {op.kernel_schedule for op in ue4m3_ops}
        self.assertEqual(
            schedules,
            {
                KernelScheduleType.PtrArrayTmaWarpSpecializedCooperative,
                KernelScheduleType.PtrArrayTmaWarpSpecializedPingpong,
            },
        )

        tile_shapes = {tuple(op.tile_description.tile_shape) for op in ue4m3_ops}
        self.assertIn((128, 8, 128), tile_shapes)
        self.assertIn((128, 16, 128), tile_shapes)
        self.assertIn((128, 128, 128), tile_shapes)
        self.assertIn((256, 128, 128), tile_shapes)

    def test_grouped_nvfp4_emits_nv_float4_operands(self):
        manifest = _make_manifest(architectures="120a", kernels="all")
        GenerateSM120_TensorOp_fp4_UMMA_gemm_with_block_scaled(
            manifest, "13.0", gemm_kind=GemmKind.GroupedBlockScaledUniversal3x
        )

        emitter = EmitGemmUniversal3xInstance()
        for op in manifest.operations_by_name.values():
            emitted = emitter.emit(op)
            if op.ScaleFactorA == DataType.ue4m3:
                self.assertIn(
                    "cutlass::nv_float4_t<cutlass::float_e2m1_t>",
                    emitted,
                    msg=f"Expected nv_float4_t operands for {op.procedural_name()}",
                )
                self.assertNotIn(
                    "cute::tuple<cutlass::float_e2m1_t,cutlass::float_ue4m3_t>",
                    emitted,
                    msg=f"Unexpected 32-element tuple operand for {op.procedural_name()}",
                )
            else:
                self.assertIn(
                    "cute::tuple<cutlass::float_e2m1_t,cutlass::float_ue8m0_t>",
                    emitted,
                    msg=f"Expected MXFP4 tuple operands for {op.procedural_name()}",
                )

    def test_grouped_nvfp4_narrow_n_epilogue_constraints(self):
        manifest = _make_manifest(architectures="120a", kernels="all")
        GenerateSM120_TensorOp_fp4_UMMA_gemm_with_block_scaled(
            manifest, "13.0", gemm_kind=GemmKind.GroupedBlockScaledUniversal3x
        )

        ue4m3_ops = [
            op for op in manifest.operations_by_name.values()
            if op.ScaleFactorA == DataType.ue4m3
        ]
        for op in ue4m3_ops:
            tile_n = op.tile_description.tile_shape[1]
            min_n = 128 // DataTypeSize[op.D.element]
            if op.ScaleFactorD.element != DataType.void:
                min_n = max(min_n, op.ScaleFactorVectorSize)
            self.assertGreaterEqual(
                tile_n,
                min_n,
                msg=f"Invalid narrow-N epilogue tile emitted for {op.procedural_name()}",
            )

    def test_generate_sm120_and_sm100_compatibility(self):
        sm120_manifest = _make_manifest(architectures="120a", kernels="all")
        GenerateSM120(sm120_manifest, "13.0")
        grouped_nvfp4 = [
            op for op in sm120_manifest.operations_by_name.values()
            if op.gemm_kind == GemmKind.GroupedBlockScaledUniversal3x
            and op.ScaleFactorA == DataType.ue4m3
            and op.A.element == DataType.e2m1
        ]
        self.assertEqual(len(grouped_nvfp4), 105)

        sm100_manifest = _make_manifest(architectures="100a", kernels="all")
        GenerateSM100_TensorOp_fp4_UMMA_gemm_with_block_scaled(
            sm100_manifest, "13.0", gemm_kind=GemmKind.GroupedBlockScaledUniversal3x
        )
        sm100_ue4m3 = [
            op for op in sm100_manifest.operations_by_name.values()
            if op.ScaleFactorA == DataType.ue4m3
        ]
        self.assertGreater(len(sm100_ue4m3), 0)
        emitter = EmitGemmUniversal3xInstance()
        for op in sm100_ue4m3[:4]:
            emitted = emitter.emit(op)
            self.assertIn("cute::tuple<cutlass::float_e2m1_t,cutlass::float_ue4m3_t>", emitted)


if __name__ == "__main__":
    unittest.main()
