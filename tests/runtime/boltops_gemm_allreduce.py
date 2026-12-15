import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hcu_sglang.layers import boltops_gemm_allreduce as B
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
            self.assertIn("sglang.srt.layers.linear.RowParallelLinear.forward", [call.args[0] for call in register.call_args_list])
            self.assertIn("sglang.srt.layers.layer_boundary.exit.FfnExit.finish", [call.args[0] for call in register.call_args_list])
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


if __name__ == "__main__":
    unittest.main()
