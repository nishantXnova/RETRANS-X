"""Parameter and vocabulary budget audit for a Stream/10M configuration.

At 10M parameters every percent of the budget matters. This reports where the
parameters actually go, then quantifies the two byte-level inefficiencies that
are easy to miss:

  * embedding rows and head columns for byte values the corpus never uses
  * the multi-horizon head (n_predict x the single-head cost)

    python analyze_budget.py --config config/streamr_long.py
    python analyze_budget.py --n_embd 256 --n_layer 16 --n_predict 4 \
        --patch_factor 2 --used_bytes 104

The parameter count is taken from the real `Stream` module, not a hand formula,
so architecture changes cannot silently drift from this report.
"""

from __future__ import annotations

import argparse
import json
import runpy

import torch


def _settings(config_path: str) -> dict:
    return runpy.run_path(config_path)


def build_config(settings: dict):
    from model import StreamConfig
    return StreamConfig(
        vocab_size=256,
        n_embd=settings.get('n_embd', 256),
        n_layer=settings.get('n_layer', 6),
        ssm_d_state=settings.get('ssm_d_state', 16),
        n_predict=settings.get('n_predict', 4),
        block_size=settings.get('block_size', 1024),
        bias=settings.get('bias', False),
        ssm_init=settings.get('ssm_init', 'legacy'),
        ssm_dt_min=settings.get('ssm_dt_min', 0.1),
        ssm_dt_max=settings.get('ssm_dt_max', 1.0),
        patch_factor=settings.get('patch_factor', 0),
        patch_residual=settings.get('patch_residual', True),
        ssm_d_conv=settings.get('ssm_d_conv', 4),
        ssm_expand=settings.get('ssm_expand', 2),
        dt_rank=settings.get('dt_rank', 0),
        n_retrieval=settings.get('n_retrieval', 0),
        n_attn_head=settings.get('n_attn_head', 4),
        window_size=settings.get('window_size', 128),
        n_global=settings.get('n_global', 16),
        per_head_bias=settings.get('per_head_bias', False),
        retr_stride=settings.get('retr_stride', 0),
        retr_stride_slots=settings.get('retr_stride_slots', 16),
        retr_mem_slots=settings.get('retr_mem_slots', 0),
        retr_mem_seg=settings.get('retr_mem_seg', 32),
        retr_gated=settings.get('retr_gated', False),
        n_delta=settings.get('n_delta', 0),
        delta_head=settings.get('delta_head', 4),
        delta_window=settings.get('delta_window', 0),
    )


def audit(settings: dict, used_bytes: int = 256) -> dict:
    from model import Stream, SSMBlock, RetrievalBlock, DeltaMemoryBlock
    config = build_config(settings)
    model = Stream(config)

    groups = {'embedding': 0, 'head': 0, 'ssm_blocks': 0,
              'retrieval_blocks': 0, 'delta_blocks': 0, 'norm_and_other': 0}
    for name, param in model.named_parameters():
        n = param.numel()
        if name.startswith('byte_embed'):
            groups['embedding'] += n
        elif name.startswith('head'):
            groups['head'] += n
        elif name.startswith('patcher'):
            groups.setdefault('patcher', 0)
            groups['patcher'] += n
        elif name.startswith('blocks.'):
            idx = int(name.split('.')[1])
            block = model.blocks[idx]
            if isinstance(block, SSMBlock):
                groups['ssm_blocks'] += n
            elif isinstance(block, RetrievalBlock):
                groups['retrieval_blocks'] += n
            elif isinstance(block, DeltaMemoryBlock):
                groups['delta_blocks'] += n
        else:
            groups['norm_and_other'] += n

    total = model.get_num_params()
    head_params = groups['head']
    single_head = head_params // max(config.n_predict, 1)
    dead_head = single_head * max(config.n_predict, 1) * (256 - used_bytes) // 256
    dead_embed = max(256 - used_bytes, 0) * config.n_embd

    def pct(n):
        return round(100.0 * n / total, 3)

    return {
        'total_params': total,
        'total_params_millions': round(total / 1e6, 4),
        'n_embd': config.n_embd,
        'n_layer': config.n_layer,
        'n_ssm_blocks': max(0, config.n_layer - config.n_retrieval - config.n_delta),
        'n_retrieval_blocks': config.n_retrieval,
        'n_delta_blocks': config.n_delta,
        'n_predict': config.n_predict,
        'patch_factor': config.patch_factor,
        'groups': groups,
        'group_pct': {k: pct(v) for k, v in groups.items()},
        'params_per_ssm_block': (groups['ssm_blocks'] // max(1, max(
            0, config.n_layer - config.n_retrieval - config.n_delta))),
        'head': {
            'total': head_params,
            'single_horizon': single_head,
            'cost_of_extra_horizons': head_params - single_head,
            'cost_of_extra_horizons_pct': pct(head_params - single_head),
        },
        'vocabulary': {
            'used_byte_values': used_bytes,
            'unused_byte_values': max(256 - used_bytes, 0),
            'dead_embedding_params': dead_embed,
            'dead_head_params': dead_head,
            'dead_total': dead_embed + dead_head,
            'dead_pct': pct(dead_embed + dead_head),
            'head_logits_per_position': 256 * config.n_predict,
            'head_logits_if_compacted': used_bytes * config.n_predict,
        },
        'sequence_efficiency': {
            'bytes_per_latent_position': config.patch_factor or 1,
            'relative_ssm_work': round(1.0 / (config.patch_factor or 1), 4),
            'patcher_params': groups.get('patcher', 0),
            'patcher_pct': pct(groups.get('patcher', 0)),
        },
        'timestep_path': _timestep_path(config, groups['ssm_blocks']),
    }


def _timestep_path(config, ssm_params: int) -> dict:
    """How much of the block budget the timestep map owns.

    The historical full-rank map is hidden -> hidden, i.e. hidden^2 parameters
    per layer, to produce a per-channel scalar. A rank-r bottleneck costs
    2 * hidden * r and frees the rest for depth or state width.
    """
    hidden = config.n_embd * config.ssm_expand
    n_ssm = max(1, max(0, config.n_layer - config.n_retrieval - config.n_delta))
    full = hidden * hidden + hidden
    rank = config.dt_rank
    low = (2 * hidden * rank + hidden) if rank else full
    per_layer = ssm_params // n_ssm
    return {
        'dt_rank': rank,
        'hidden_width': hidden,
        'full_rank_params_per_layer': full,
        'actual_params_per_layer': low,
        'saved_per_layer': full - low,
        'saved_total': (full - low) * n_ssm,
        'pct_of_ssm_blocks': (round(100.0 * (full - low) * n_ssm / ssm_params, 3)
                              if ssm_params else 0.0),
        'pct_of_block': round(100.0 * low / per_layer, 3) if per_layer else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default='')
    parser.add_argument('--n_embd', type=int, default=256)
    parser.add_argument('--n_layer', type=int, default=16)
    parser.add_argument('--ssm_d_state', type=int, default=16)
    parser.add_argument('--n_predict', type=int, default=4)
    parser.add_argument('--patch_factor', type=int, default=0)
    parser.add_argument('--dt_rank', type=int, default=0)
    parser.add_argument('--n_retrieval', type=int, default=0)
    parser.add_argument('--n_delta', type=int, default=0)
    parser.add_argument('--used_bytes', type=int, default=256,
                        help='distinct byte values the corpus actually uses')
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()

    settings = _settings(args.config) if args.config else {}
    if not args.config:
        settings = dict(n_embd=args.n_embd, n_layer=args.n_layer,
                        ssm_d_state=args.ssm_d_state, n_predict=args.n_predict,
                        patch_factor=args.patch_factor, dt_rank=args.dt_rank,
                        n_retrieval=args.n_retrieval, n_delta=args.n_delta)
    result = audit(settings, used_bytes=args.used_bytes)
    if args.json:
        print(json.dumps(result, indent=2))
        return

    print(f"total: {result['total_params']:,} params "
          f"({result['total_params_millions']:.2f}M)")
    print(f"layers: {result['n_ssm_blocks']} SSM + "
          f"{result['n_retrieval_blocks']} retrieval + {result['n_delta_blocks']} delta")
    print(f"patch_factor: {result['patch_factor'] or 'off (byte-rate)'}")
    print("\nparameter groups:")
    for name, value in result['groups'].items():
        print(f"  {name:20s} {value:>10,}  {result['group_pct'][name]:6.2f}%")
    print("\nhead:")
    for name, value in result['head'].items():
        print(f"  {name:32s} {value:>10,}")
    print("\nvocabulary:")
    for name, value in result['vocabulary'].items():
        print(f"  {name:32s} {value:>10,}")
    print("\nsequence efficiency:")
    for name, value in result['sequence_efficiency'].items():
        print(f"  {name:32s} {value:>10,}")
    print("\ntimestep path:")
    for name, value in result['timestep_path'].items():
        print(f"  {name:32s} {value:>10,}")


if __name__ == '__main__':
    main()
