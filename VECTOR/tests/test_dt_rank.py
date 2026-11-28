"""Contract tests for the rank-configurable timestep path (`dt_rank`).

The historical block spends hidden^2 parameters on the timestep map
(`dt_proj`), which is 38% of a 512-wide block. `dt_rank > 0` inserts a
bottleneck. These tests pin three properties that make that safe:

  * `dt_rank=0` is exactly the old full-rank module (no shape drift);
  * a low-rank block is numerically equivalent to its own stepwise form, so
    training and speculative decoding agree;
  * the low-rank path starts with the same softplus(dt) magnitude as the
    full-rank path, so it does not begin in a no-decay regime.
"""

import math
import unittest

import torch

from model import SSMBlock, Stream, StreamConfig


def _block(dt_rank: int, init: str = 's4d') -> SSMBlock:
    torch.manual_seed(0)
    return SSMBlock(32, ssm_d_state=8, dt_rank=dt_rank, ssm_init=init)


def _stream(dt_rank: int, init: str = 's4d') -> Stream:
    torch.manual_seed(0)
    return Stream(StreamConfig(n_embd=32, n_layer=2, ssm_d_state=8,
                               n_predict=2, block_size=16, dt_rank=dt_rank,
                               ssm_init=init))


class TestDtRank(unittest.TestCase):
    def test_full_rank_is_the_historical_module(self):
        block = _block(0)
        self.assertIsNone(block.dt_down)
        hidden = 32 * 2
        self.assertEqual(tuple(block.dt_proj.weight.shape), (hidden, hidden))
        self.assertEqual(tuple(block.dt_proj.bias.shape), (hidden,))

    def test_low_rank_parameter_saving(self):
        hidden = 32 * 2
        full = sum(p.numel() for p in _block(0).parameters())
        low = sum(p.numel() for p in _block(32).parameters())
        expected = hidden * hidden + hidden - (2 * hidden * 32 + hidden)
        self.assertEqual(full - low, expected)

    def test_low_rank_dt_magnitude_matches_full_rank(self):
        # Stream.__init__ calls init_dt_path() after _init_weights.
        full = _stream(0).blocks[0]
        low = _stream(32).blocks[0]
        x = torch.randn(4, 5, full.dt_proj.in_features) * 0.5
        with torch.no_grad():
            dt_full = torch.nn.functional.softplus(full._dt(x))
            dt_low = torch.nn.functional.softplus(low._dt(x))
        ratio = float(dt_low.mean() / dt_full.mean())
        self.assertTrue(0.2 < ratio < 5.0,
                        f'low-rank dt starts {ratio:.2f}x the full-rank scale')

    def test_chunked_step_matches_full_forward(self):
        block = _block(32)
        block.eval()
        x = torch.randn(2, 6, block.n_embd)
        with torch.no_grad():
            full, state = block(x)
            outs, carried = [], None
            for t in range(x.shape[1]):
                out, carried = block.step(x[:, t], carried)
                outs.append(out)
            stepwise = torch.stack(outs, dim=1)
        torch.testing.assert_close(full, stepwise, atol=2e-5, rtol=1e-4)
        torch.testing.assert_close(carried.ssm, state.ssm, atol=2e-5, rtol=1e-4)

    def test_forward_chunk_matches_repeated_step(self):
        block = _block(32)
        block.eval()
        x = torch.randn(2, 5, block.n_embd)
        with torch.no_grad():
            outs, carried = [], None
            for t in range(x.shape[1]):
                out, carried = block.step(x[:, t], carried)
                outs.append(out)
            stepwise = torch.stack(outs, dim=1)
            chunked, final, _ = block.forward_chunk(x, None)
        torch.testing.assert_close(chunked, stepwise, atol=2e-5, rtol=1e-4)
        torch.testing.assert_close(final.ssm, carried.ssm, atol=2e-5, rtol=1e-4)

    def test_stream_forward_backward_runs(self):
        model = _stream(32)
        idx = torch.randint(0, 256, (2, 16))
        logits, loss = model(idx, targets=idx)
        self.assertEqual(tuple(logits.shape), (2, 16, 2 * 256))
        self.assertTrue(math.isfinite(float(loss)))
        loss.backward()
        grad = model.blocks[0].dt_down.weight.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())

    def test_legacy_init_keeps_zero_dt_bias(self):
        # Legacy init must stay exactly as before: no log-uniform bias write.
        block = _stream(32, init='legacy').blocks[0]
        self.assertEqual(float(block.dt_proj.bias.detach().abs().sum()), 0.0)


if __name__ == '__main__':
    unittest.main()
