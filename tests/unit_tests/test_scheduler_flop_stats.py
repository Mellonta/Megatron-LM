# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""FLOP accounting uses each original sequence once, excluding alignment padding."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.datasets.data_schedule_utils import get_global_real_seqlen_stats


@pytest.mark.parametrize("lengths", [[100, 150], [], [0, 17]])
def test_real_stats_exclude_padding_and_use_explicit_dp_group(lengths, monkeypatch):
    group = SimpleNamespace(size=lambda: 2)
    batch = [
        {"original_seq_len": torch.tensor([length]), "padded_seq_len": torch.tensor([256])}
        for length in lengths
    ]

    def sum_with_peer(stats, *, group):
        assert group is expected_group
        assert stats.tolist() == [sum(lengths), sum(x * x for x in lengths)]
        stats += torch.tensor([200, 40000], dtype=stats.dtype, device=stats.device)

    expected_group = group
    monkeypatch.setattr(torch.distributed, "all_reduce", sum_with_peer)
    assert get_global_real_seqlen_stats(batch, group, "cpu") == (
        sum(lengths) + 200,
        sum(x * x for x in lengths) + 40000,
    )


def test_global_real_stats_distributed():
    from tests.unit_tests.test_utilities import Utils

    if Utils.world_size < 2:
        pytest.skip("requires at least two ranks")
    rank = torch.distributed.get_rank()
    device = torch.device("cuda", torch.cuda.current_device())
    # Rank zero has no data; all ranks still participate in the metadata reduction.
    lengths = [] if rank == 0 else [100 + rank, 151 + rank]
    batch = [
        {
            "original_seq_len": torch.tensor([length], device=device),
            "padded_seq_len": torch.tensor([512], device=device),
        }
        for length in lengths
    ]
    expected = [length for r in range(1, Utils.world_size) for length in (100 + r, 151 + r)]
    assert get_global_real_seqlen_stats(batch, torch.distributed.group.WORLD, device) == (
        sum(expected),
        sum(x * x for x in expected),
    )
