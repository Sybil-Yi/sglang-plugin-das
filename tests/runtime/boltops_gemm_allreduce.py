import os
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hcu_sglang.layers import boltops_allreduce_hooks as B
from hcu_sglang.layers import boltops_gemm_allreduce_manager as M
from sglang.srt.layers.layer_boundary.layout import SumGroup
from sglang.srt.layers.layer_boundary.residual.add_norm import PLAIN_ADD
from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream


class UnquantizedLinearMethod:
    pass


class BoltOpsGemmAllReduceTests(unittest.TestCase):
    def test_ffn_finish_after_context_exit_keeps_reduced_state(self):
        batch = object()
        output = torch.ones((2, 2), dtype=torch.bfloat16)
        boundary = SimpleNamespace(complete_now=Mock(return_value="completed"))
        exit_ = SimpleNamespace(boundary=boundary, _stream=object())
        original_finish = Mock(return_value="incorrect_second_sum")
        token = B._ACTIVE_EXITS.set(())
        try:
            B.around_ffn_exit_init(lambda *args: None, exit_, boundary, batch)
            B.around_ffn_exit_enter(lambda *args: exit_, exit_)
            B._ACTIVE_EXITS.get()[-1].fused = output
            B.around_ffn_exit_exit(lambda *args: None, exit_, None, None, None)
            self.assertEqual(B._ACTIVE_EXITS.get(), ())
            self.assertEqual(
                B.around_ffn_exit_finish(original_finish, exit_, output), "completed"
            )
            original_finish.assert_not_called()
            boundary.complete_now.assert_called_once_with(
                output, exit_._stream, batch, already_reduced=True
            )
            self.assertNotIn(id(exit_), B._PENDING_FINISH)
        finally:
            B._PENDING_FINISH.pop(id(exit_), None)
            B._ACTIVE_EXITS.reset(token)

    def test_switch_default_and_registration(self):
        from sglang.srt.plugins.hook_registry import HookRegistry

        with patch.dict(os.environ, {}, clear=True), patch.object(B, "is_hcu", return_value=True), patch.object(HookRegistry, "register") as register:
            self.assertFalse(B.enabled())
            B.register_hooks()
            self.assertEqual([call.args[0] for call in register.call_args_list], ["sglang.srt.model_executor.model_runner.ModelRunner.initialize"])
        with patch.dict(os.environ, {B.ENV_NAME: "1"}), patch.object(B, "is_hcu", return_value=True), patch.object(HookRegistry, "register") as register:
            B.register_hooks()
            targets = [call.args[0] for call in register.call_args_list]
            self.assertCountEqual(targets, set(targets))
            self.assertIn("sglang.srt.layers.linear.RowParallelLinear.forward", targets)
            self.assertIn("sglang.srt.layers.layer_boundary.exit.FfnExit.finish", targets)
            self.assertIn("sglang.srt.models.qwen3_5.Qwen3_5AttentionDecoderLayer.forward", targets)
            self.assertIn("sglang.srt.models.deepseek_v2.DeepseekV2DecoderLayer.forward", targets)
        with patch.dict(os.environ, {B.ENV_NAME: "yes"}), self.assertRaises(ValueError):
            B.enabled()

    def test_fused_down_projection_finishes_without_second_sum(self):
        x = torch.ones((256, 64), dtype=torch.bfloat16)
        weight = torch.ones((256, 64), dtype=torch.bfloat16)
        ipc = torch.zeros((256, 256), dtype=torch.bfloat16)
        op = Mock(return_value=ipc)
        batch = object()
        steps = SimpleNamespace(
            output=SimpleNamespace(group=SumGroup.TP),
            output_move_completes_sum=False,
            returns_over_dp=False,
            exit=SimpleNamespace(sum_left_to_next_input=None),
        )
        boundary = SimpleNamespace(
            plan=SimpleNamespace(path_for=Mock(return_value=steps)),
            complete_now=Mock(return_value="completed"),
        )
        exit_ = SimpleNamespace(boundary=boundary, _stream=object(), defer_moe_finalize=False)
        state = B._ExitState(exit_, batch)
        group = SimpleNamespace(ranks=[0, 1])
        layer = SimpleNamespace(
            _boltops_gemm_allreduce_ops={256: (op, (256, 256, 64, "bf16_nk"))},
            weight=weight,
            tp_group=group,
            reduce_results=False,
            use_dp_attention_reduce=False,
            use_decode_attn_tp=False,
            input_is_parallel=True,
            bias=None,
            skip_bias_add=False,
            quant_config=None,
            quant_method=UnquantizedLinearMethod(),
        )
        from sglang.srt import runtime_context as context

        token = B._ACTIVE_EXITS.set((state,))
        baseline = Mock(return_value=(x, None))
        try:
            with (
                patch.object(context, "get_forward", return_value=SimpleNamespace(sp_active=False)),
                patch.object(context, "get_lora", return_value=SimpleNamespace(enable_lora=False)),
                patch.object(context, "get_exec", return_value=SimpleNamespace(comm=SimpleNamespace(enable_quant_communications=False))),
                patch.object(context, "get_parallel", return_value=SimpleNamespace(tp_group=group)),
            ):
                output, bias = B.around_row_forward(baseline, layer, x)
                self.assertIsNone(bias)
                self.assertIsNot(output, ipc)
                op.assert_called_once_with(x, weight)
                baseline.assert_not_called()
                self.assertEqual(B.around_ffn_exit_finish(Mock(), exit_, output), "completed")
                boundary.complete_now.assert_called_once_with(output, exit_._stream, batch, already_reduced=True)
                self.assertIsNone(state.fused)
                self.assertEqual(B.around_row_forward(baseline, layer, x, skip_all_reduce=True), (x, None))
                baseline.assert_called_once()
                prequantized = (x.to(torch.int8), torch.ones((x.shape[0], 1)))
                self.assertEqual(B.around_row_forward(baseline, layer, x, input_quant_args=prequantized), (x, None))
                baseline.assert_called_with(layer, x, input_quant_args=prequantized)
                op.assert_called_once_with(x, weight)
        finally:
            B._ACTIVE_EXITS.reset(token)

    def test_attention_finish_records_complete_tensor(self):
        output = torch.ones((256, 256), dtype=torch.bfloat16)
        stream = ResidualStream()
        batch = SimpleNamespace(residual_stream=stream)
        produced = SimpleNamespace(update=PLAIN_ADD)
        boundary = SimpleNamespace(plan=SimpleNamespace(path_for=Mock(return_value=SimpleNamespace(output=produced))))
        layer = SimpleNamespace(attn_boundary=boundary)
        state = B._AttentionState(layer, batch, output)
        original = Mock(return_value="unfused")
        token = B._ACTIVE_ATTENTION.set(state)
        try:
            self.assertIs(B.around_attention_finish(original, boundary, output, batch), output)
            self.assertIs(stream.pending.value, output)
            self.assertIsNone(stream.pending.owed)
            self.assertIsNone(state.fused)
            original.assert_not_called()
        finally:
            B._ACTIVE_ATTENTION.reset(token)

    def test_attention_o_projection_skips_second_sum(self):
        from sglang.srt import runtime_context as context

        x = torch.ones((256, 64), dtype=torch.bfloat16)
        weight = torch.ones((256, 64), dtype=torch.bfloat16)
        ipc = torch.zeros((256, 256), dtype=torch.bfloat16)
        op = Mock(return_value=ipc)
        group = SimpleNamespace(ranks=[0, 1])
        produced = SimpleNamespace(
            group=SumGroup.ATTN_TP,
            always_partial=True,
            layout=SimpleNamespace(sharded=frozenset()),
            transform=None,
            update=PLAIN_ADD,
        )
        boundary = SimpleNamespace(plan=SimpleNamespace(finishes_directly=True, path_for=Mock(return_value=SimpleNamespace(output=produced))))
        batch = SimpleNamespace(residual_stream=ResidualStream())
        layer = SimpleNamespace(
            _boltops_gemm_allreduce_ops={256: (op, (256, 256, 64, "bf16_nk"))},
            weight=weight,
            tp_group=group,
            parallel_group="attn_tp",
            reduce_results=False,
            use_dp_attention_reduce=False,
            use_decode_attn_tp=False,
            input_is_parallel=True,
            bias=None,
            skip_bias_add=False,
            quant_config=None,
            quant_method=UnquantizedLinearMethod(),
        )
        attention = SimpleNamespace(o_proj=layer, attn_boundary=boundary)
        state = B._AttentionState(attention, batch)
        token = B._ACTIVE_ATTENTION.set(state)
        original_row = Mock(return_value=(x, None))
        original_finish = Mock(return_value="second_sum")
        try:
            with (
                patch.object(context, "get_forward", return_value=SimpleNamespace(sp_active=False)),
                patch.object(context, "get_lora", return_value=SimpleNamespace(enable_lora=False)),
                patch.object(context, "get_exec", return_value=SimpleNamespace(comm=SimpleNamespace(enable_quant_communications=False))),
                patch.object(context, "get_parallel", return_value=SimpleNamespace(tp_group=group, attn_dp_enabled=False)),
            ):
                output, bias = B.around_row_forward(original_row, layer, x)
                self.assertIsNone(bias)
                self.assertIsNot(output, ipc)
                self.assertIs(B.around_attention_finish(original_finish, boundary, output, batch), output)
                self.assertIsNone(batch.residual_stream.pending.owed)
                original_row.assert_not_called()
                original_finish.assert_not_called()
                op.assert_called_once_with(x, weight)
        finally:
            B._ACTIVE_ATTENTION.reset(token)


class Glm5BoltOpsGemmAllReduceTests(unittest.TestCase):
    def _projection(self, k, parallel_group, ranks, *, strategy, device="meta"):
        from sglang.srt.layers.linear import RowParallelLinear
        from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsLinearMethod
        from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import CompressedTensorsW8A8Int8

        layer = RowParallelLinear.__new__(RowParallelLinear)
        torch.nn.Module.__init__(layer)
        layer.scheme = CompressedTensorsW8A8Int8("channel", False, True)
        layer.scheme.w8a8_strategy = strategy
        layer.quant_method = CompressedTensorsLinearMethod(None)
        weight = torch.empty((6144, k), device=device, dtype=torch.int8)
        layer.weight = weight if strategy == 3 else weight.T
        layer.weight_scale = torch.ones((6144, 1), device=device, dtype=torch.float32)
        layer.parallel_group = parallel_group
        layer.tp_group = SimpleNamespace(ranks=ranks)
        layer.reduce_results = layer.use_dp_attention_reduce = layer.use_decode_attn_tp = False
        layer.input_is_parallel = True
        layer.bias = None
        layer.skip_bias_add = False
        return layer

    def _mock_parallel(self, ranks):
        from sglang.srt import runtime_context

        for name, value in (
            ("get_forward", SimpleNamespace(sp_active=False)),
            ("get_lora", SimpleNamespace(enable_lora=False)),
            ("get_exec", SimpleNamespace(comm=SimpleNamespace(enable_quant_communications=False))),
            ("get_parallel", SimpleNamespace(
                tp_group=SimpleNamespace(ranks=ranks), attn_dp_enabled=False, enable_prefill_cp=False,
            )),
        ):
            patcher = patch.object(runtime_context, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_manager_prebuilds_twelve_glm5_prefill_shapes(self):
        from sglang.srt import runtime_context
        from sglang.srt.layers.layer_boundary.stage import StageBoundary
        from sglang.srt.models.deepseek_v2 import DeepseekV2DecoderLayer, DeepseekV2MLP

        ranks = list(range(8))
        cpu_group, device_group = object(), object()
        group = SimpleNamespace(ranks=ranks, world_size=8, cpu_group=cpu_group, device_group=device_group)
        layer = DeepseekV2DecoderLayer.__new__(DeepseekV2DecoderLayer)
        torch.nn.Module.__init__(layer)
        layer.mlp = DeepseekV2MLP.__new__(DeepseekV2MLP)
        torch.nn.Module.__init__(layer.mlp)
        layer.mlp.down_proj = self._projection(1536, "tp", ranks, strategy=3)
        layer.self_attn = torch.nn.Module()
        layer.self_attn.o_proj = self._projection(2048, "attn_tp", ranks, strategy=1)
        layer.attn_boundary = StageBoundary.__new__(StageBoundary)
        layer.ffn_boundary = StageBoundary.__new__(StageBoundary)
        model = type("GlmMoeDsaForCausalLM", (), {})()
        model.config = SimpleNamespace(architectures=["GlmMoeDsaForCausalLM"])
        model.named_modules = lambda: [("model.layers.0", layer)]
        boltops = ModuleType("boltops")
        boltops.dist = ModuleType("boltops.dist")
        boltops.dist.GemmDequantAllReduce = Mock(side_effect=lambda *args, **kwargs: Mock())

        with (
            patch.dict(sys.modules, {"boltops": boltops, "boltops.dist": boltops.dist}),
            patch.object(M, "_SHARED_OPERATORS", {}),
            patch.object(M, "_has_module", return_value=True),
            patch.object(M, "_same_node", return_value=True),
            patch.object(runtime_context, "get_parallel", return_value=SimpleNamespace(tp_group=group, tp_rank=0)),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.distributed, "get_backend", side_effect=lambda g: "gloo" if g is cpu_group else "nccl"),
            patch.object(torch.distributed, "get_process_group_ranks", return_value=ranks),
            patch.object(torch.distributed, "all_gather_object", side_effect=lambda results, item, **kwargs: results.__setitem__(slice(None), [item] * 8)),
        ):
            manager = M.BoltOpsGemmAllReduceManager.create(model)
            try:
                calls = boltops.dist.GemmDequantAllReduce.call_args_list
                sizes = (256, 512, 1024, 2048, 4096, 8192)
                self.assertEqual(len(calls), 12)
                self.assertEqual({call.args for call in calls}, {(m, 6144, k) for m in sizes for k in (1536, 2048)})
                self.assertTrue(all(call.kwargs["variant"] == "int8_int32_fp32_bf16" for call in calls))
                for projection, k in ((layer.mlp.down_proj, 1536), (layer.self_attn.o_proj, 2048)):
                    self.assertEqual(set(projection._boltops_gemm_allreduce_ops), set(sizes))
                    self.assertEqual(projection._boltops_gemm_allreduce_ops[256][1][:3], (256, 6144, k))
            finally:
                manager.close()

    def test_glm5_attention_prefill_calls_dequant_operator_and_clears_sum(self):
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        from hcu_sglang.layers.quantization import compressed_int8

        ranks = list(range(8))
        self._mock_parallel(ranks)
        layer = self._projection(2048, "attn_tp", ranks, strategy=1, device="cpu")
        x = torch.zeros((256, 2048), dtype=torch.bfloat16)
        codes = torch.zeros_like(x, dtype=torch.int8)
        scales = torch.ones((256, 1), dtype=torch.float32)
        op = Mock(return_value=torch.zeros((256, 6144), dtype=torch.bfloat16))
        layer._boltops_gemm_allreduce_ops = {256: (op, (256, 6144, 2048, "int8_int32_fp32_bf16"))}
        produced = SimpleNamespace(
            group=SumGroup.ATTN_TP, always_partial=True, layout=SimpleNamespace(sharded=False),
            transform=None, update=PLAIN_ADD,
        )
        boundary = SimpleNamespace(plan=SimpleNamespace(finishes_directly=True, path_for=lambda batch: SimpleNamespace(output=produced)))
        decoder = SimpleNamespace(self_attn=SimpleNamespace(o_proj=layer), attn_boundary=boundary)
        baseline_row = Mock(return_value=(x, None))
        baseline_finish = Mock(return_value="baseline")

        def forward(decoder, positions, input_, forward_batch):
            y, _ = B.around_row_forward(baseline_row, layer, input_)
            return B.around_attention_finish(baseline_finish, boundary, y, forward_batch)

        with patch.object(compressed_int8, "per_token_quant_int8", return_value=(codes, scales)) as quant:
            batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND, residual_stream=ResidualStream())
            output = B.around_attention_forward(forward, decoder, None, x, batch)
            quant.assert_called_once_with(x)
            args = op.call_args.args
            self.assertIs(args[0], codes)
            self.assertEqual(args[1].shape, (6144, 2048))
            self.assertTrue(args[1].is_contiguous())
            self.assertEqual(args[1].data_ptr(), layer.weight.data_ptr())
            self.assertIs(args[2], scales)
            self.assertIs(args[3], layer.weight_scale)
            self.assertIs(batch.residual_stream.pending.value, output)
            self.assertIsNone(batch.residual_stream.pending.owed)
            baseline_row.assert_not_called()
            baseline_finish.assert_not_called()
            for mode in (ForwardMode.DECODE, ForwardMode.MIXED, ForwardMode.TARGET_VERIFY):
                batch.forward_mode = mode
                self.assertEqual(B.around_attention_forward(forward, decoder, None, x, batch), "baseline")
            self.assertEqual(op.call_count, 1)
            quant.assert_called_once_with(x)

    def test_glm5_ffn_split_prefill_reuses_prequantized_input(self):
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        from hcu_sglang.layers.quantization import compressed_int8

        ranks = list(range(8))
        self._mock_parallel(ranks)
        layer = self._projection(1536, "tp", ranks, strategy=3)
        x = torch.empty((512, 1536), dtype=torch.bfloat16, device="meta")
        codes = torch.empty_like(x, dtype=torch.int8)
        scales = torch.empty((512,), dtype=torch.float32, device="meta")
        prequantized = (codes, scales)
        op = Mock(return_value=torch.empty((512, 6144), dtype=torch.bfloat16, device="meta"))
        layer._boltops_gemm_allreduce_ops = {512: (op, (512, 6144, 1536, "int8_int32_fp32_bf16"))}
        steps = SimpleNamespace(
            output=SimpleNamespace(group=SumGroup.TP),
            output_move_completes_sum=False,
            returns_over_dp=False,
            exit=SimpleNamespace(sum_left_to_next_input=None),
        )
        boundary = SimpleNamespace(plan=SimpleNamespace(path_for=lambda batch: steps), complete_now=Mock())
        exit_ = SimpleNamespace(boundary=boundary, _stream=object(), defer_moe_finalize=False)
        self.addCleanup(B._PENDING_FINISH.pop, id(exit_), None)
        batch = SimpleNamespace(forward_mode=ForwardMode.SPLIT_PREFILL)
        baseline = Mock(return_value=(x, None))
        with patch.object(compressed_int8, "per_token_quant_int8") as quant:
            B.around_ffn_exit_init(lambda *args: None, exit_, boundary, batch)
            B.around_ffn_exit_enter(lambda self: self, exit_)
            try:
                for invalid in ((codes,), (codes, scales.half()), (codes[:, :-1], scales)):
                    result = B.around_row_forward(baseline, layer, x, input_quant_args=invalid)
                    self.assertIs(result[0], x)
                    baseline.assert_called_with(layer, x, input_quant_args=invalid)
                result = B.around_row_forward(
                    baseline, layer, x, skip_all_reduce=True, input_quant_args=prequantized,
                )
                self.assertIs(result[0], x)
                baseline.assert_called_with(layer, x, skip_all_reduce=True, input_quant_args=prequantized)
                op.assert_not_called()
                quant.assert_not_called()
                baseline.reset_mock()

                output, _ = B.around_row_forward(baseline, layer, x, input_quant_args=prequantized)
                self.assertIsNot(output, op.return_value)
                op.assert_called_once_with(codes, layer.weight, scales, layer.weight_scale)
            finally:
                B.around_ffn_exit_exit(lambda *args: None, exit_, None, None, None)
            B.around_ffn_exit_finish(baseline, exit_, output)
            boundary.complete_now.assert_called_once_with(output, exit_._stream, batch, already_reduced=True)
            baseline.assert_not_called()
            quant.assert_not_called()


if __name__ == "__main__":
    unittest.main()
