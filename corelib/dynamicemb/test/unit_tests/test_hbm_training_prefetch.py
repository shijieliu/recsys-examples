# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from dynamicemb import (
    DynamicEmbInitializerArgs,
    DynamicEmbInitializerMode,
    DynamicEmbPoolingMode,
    DynamicEmbScoreStrategy,
    DynamicEmbTableOptions,
    EmbOptimType,
)
from dynamicemb.batched_dynamicemb_tables import BatchedDynamicEmbeddingTablesV2
from dynamicemb_extensions import (
    CurandStateContext,
    normal_init_hbm_rows,
    normal_init_table_params,
    table_resolve_rows,
)


@pytest.mark.parametrize("width_factor", [1, 3])
@pytest.mark.parametrize("dim,live", [(33, 0), (33, 113), (128, 1051)])
def test_initialize_hbm_rows_preserves_rng_order(dim, live, width_factor):
    count = torch.tensor([live], device="cuda")
    positions = torch.arange(1600, device="cuda")
    tids = positions % 2
    rows = (len(positions) - 1 - positions).masked_fill(positions % 11 == 0, -1)
    rows[live:] = 1 << 56
    values = [torch.full((len(rows), dim * width_factor), -199.0, device="cuda") for _ in range(2)]
    expected = [v.clone() for v in values]
    pointers = torch.tensor([v.data_ptr() for v in values], device="cuda")
    params = torch.tensor([[0.33, 0.55], [-0.75, 0.42]], device="cuda")

    rng = CurandStateContext()
    before = rng.state.clone()
    staged = torch.empty((len(rows), dim), device="cuda")
    normal_init_table_params(staged, None, rng, params, tids, num_valid=count)
    after = rng.state.clone()
    for tid, table in enumerate(expected):
        accepted = (positions < live) & (tids == tid) & (rows >= 0)
        table[rows[accepted], :dim] = staged[accepted]
        table[rows[accepted], dim:] = 0.0

    rng.state.copy_(before)
    normal_init_hbm_rows(pointers, rows, tids, count, dim, dim * width_factor,
                         [0.33, 0.55], params, rng.state)
    assert torch.equal(rng.state, after)
    for actual, reference in zip(values, expected):
        assert torch.equal(actual, reference)


def test_row_reservations_mix_tables_reused_slots_and_refusals():
    offsets = torch.arange(4, device="cuda")
    rows = torch.full((3 * 128,), -1, device="cuda")
    counters = torch.tensor([1, 1, 1], device="cuda")
    limits = torch.full_like(counters, 128)
    rows[::128] = 0  # Each table's slot zero already owns a physical row.
    ordinals = torch.arange(194, device="cuda")
    tids, slots = ordinals % 3, ordinals // 3
    slots[7:11] = -ordinals[7:11] - 1
    live = len(slots) - 9
    slots[live:] = 1 << 55
    count = torch.tensor([live + 4], device="cuda")
    args = (rows, counters, limits, offsets, 128, slots, tids)
    out = table_resolve_rows(*args, True, num_valid=count, host_num_valid=live)
    reread = table_resolve_rows(*args, False, num_valid=count, host_num_valid=live)
    assert torch.equal(out[:live], reread[:live])
    refused = (ordinals < live) & (slots < 0)
    assert torch.equal(out[refused], slots[refused])
    for tid in range(3):
        accepted = (ordinals < live) & (tids == tid) & (slots >= 0)
        expected_rows = torch.arange(int(accepted.sum()), device="cuda")
        assert torch.equal(out[accepted].sort().values, expected_rows)
        assert torch.equal(rows[tid * 128 + slots[accepted]], out[accepted])
        assert int(counters[tid]) == len(expected_rows)
        assert int(rows[tid * 128]) == 0


def test_duplicate_hbm_prefetches_pin_each_distinct_key_until_backward():
    device = torch.cuda.current_device()
    options = DynamicEmbTableOptions(
        index_type=torch.int64, embedding_dtype=torch.float32, device_id=device,
        dim=8, max_capacity=32768, init_capacity=32768, bucket_capacity=128,
        local_hbm_for_values=1024**3, caching=False,
        score_strategy=DynamicEmbScoreStrategy.TIMESTAMP,
        initializer_args=DynamicEmbInitializerArgs(mode=DynamicEmbInitializerMode.DEBUG),
    )
    model = BatchedDynamicEmbeddingTablesV2(
        table_options=[options], table_names=["table"], feature_table_map=[0],
        pooling_mode=DynamicEmbPoolingMode.SUM, output_dtype=torch.float32,
        optimizer=EmbOptimType.SGD, learning_rate=0.0, use_index_dedup=False,
    )
    keys = torch.arange(4608, device=device).repeat(2)
    offsets = torch.arange(len(keys) + 1, device=device)
    output = model(keys, offsets)
    output.backward(torch.zeros_like(output))

    main = torch.cuda.current_stream()
    first, second, erase = (torch.cuda.Stream() for _ in range(3))
    for stream in (first, second, erase):
        stream.wait_stream(main)
    with torch.cuda.stream(first):
        model.prefetch(keys, offsets, forward_stream=main)
    handle = model.erase_by_score_async(DynamicEmbScoreStrategy.TIMESTAMP, 1 << 62,
                                        stream=erase, chunk_slots=2048)
    with torch.cuda.stream(second):
        model.prefetch(keys, offsets, forward_stream=main)
    main.wait_stream(first)
    main.wait_stream(second)
    assert handle.result() == (0, 4608)
    pins = model._storage._state.key_index_map._ref_counter
    assert int(pins.sum()) == 9216 and int(pins.max()) == 2
    for remaining in (4608, 0):
        output = model(keys, offsets)
        assert torch.equal(output, keys.float()[:, None].expand_as(output))
        output.backward(torch.zeros_like(output))
        assert int(pins.sum()) == remaining
    assert model.erase_by_score_async(DynamicEmbScoreStrategy.TIMESTAMP, 1 << 62,
                                      stream=erase).result() == (4608, 0)
