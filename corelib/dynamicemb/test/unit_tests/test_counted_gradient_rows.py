# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import dynamicemb_extensions as ops


@pytest.mark.parametrize("capacity,dim", [(73, 7), (65536, 128)])
@pytest.mark.parametrize("length", ["empty", "partial", "full"])
@pytest.mark.parametrize("mapped", [False, True])
def test_sequence_gradient_uses_only_live_occurrences(capacity, dim, length, mapped):
    live = {"empty": 0, "partial": capacity - 35, "full": capacity}[length]
    i = torch.arange(capacity, device="cuda")
    inverse = (i * 5) % 17
    rows = (i * 7) % capacity if mapped else i
    grads = ((i[:, None] % 5) - (torch.arange(dim, device="cuda") % 7)).float()
    expected = torch.zeros(17, dim, device="cuda")
    expected.index_add_(0, inverse[:live], grads[rows[:live]])
    inverse[live:] = 1 << 47
    grad_rows = rows.int().masked_fill(i >= live, -(1 << 29)) if mapped else None

    actual = ops.reduce_grads(inverse, grads, 17, 0, dim, grad_rows=grad_rows,
                              num_input=torch.tensor([live], device="cuda"))
    torch.cuda.synchronize()
    assert actual.shape == expected.shape
    # Rows without any input gradient have unspecified contents.
    active = torch.unique(inverse[:live])
    torch.testing.assert_close(actual[active], expected[active], rtol=0, atol=0)


@pytest.mark.parametrize("mode", [ops.PoolingMode.KSum, ops.PoolingMode.KMean])
@pytest.mark.parametrize("live", [0, 37, 64])
def test_pooled_gradient_uses_jagged_end(mode, live):
    n, dim = 64, 8
    indices = torch.arange(n, device="cuda")
    inverse = indices % 7
    weights = (indices % 3).float() if mode == ops.PoolingMode.KSum else None
    offsets = torch.tensor([0, 0, 12, 35, n], device="cuda").clamp_max(live)
    grads = torch.arange(4 * dim, dtype=torch.float32, device="cuda").reshape(2, 2 * dim)
    expected = torch.zeros(7, dim, device="cuda")
    for bag, (start, end) in enumerate(zip(offsets[:-1].tolist(), offsets[1:].tolist())):
        table, sample = divmod(bag, 2)
        contribution = grads[sample, table * dim:(table + 1) * dim].expand(end - start, dim)
        if weights is not None:
            contribution = contribution * weights[start:end, None]
        elif end > start:
            contribution = contribution / (end - start)
        expected.index_add_(0, inverse[start:end], contribution)
    inverse[live:] = -(1 << 47)
    if weights is not None:
        weights[live:] = float("nan")

    actual = ops.reduce_grads(inverse, grads, 7, 2, dim, offsets, None, mode, 2 * dim, weights)
    torch.cuda.synchronize()
    active = torch.unique(inverse[:live])
    torch.testing.assert_close(actual[active], expected[active])


def test_hbm_backward_matches_unpadded_sequence():
    from dynamicemb import (
        DynamicEmbInitializerArgs, DynamicEmbInitializerMode, DynamicEmbPoolingMode,
        DynamicEmbScoreStrategy, DynamicEmbTableOptions, EmbOptimType,
    )
    from dynamicemb.batched_dynamicemb_tables import BatchedDynamicEmbeddingTablesV2

    dim = 8
    options = DynamicEmbTableOptions(
        index_type=torch.long, embedding_dtype=torch.float32, device_id=torch.cuda.current_device(),
        dim=dim, max_capacity=32768, init_capacity=32768, bucket_capacity=128,
        local_hbm_for_values=1 << 30, caching=False, score_strategy=DynamicEmbScoreStrategy.TIMESTAMP,
        initializer_args=DynamicEmbInitializerArgs(mode=DynamicEmbInitializerMode.DEBUG),
    )
    model = BatchedDynamicEmbeddingTablesV2(
        table_options=[options], table_names=["test"], feature_table_map=[0],
        pooling_mode=DynamicEmbPoolingMode.NONE, output_dtype=torch.float32,
        optimizer=EmbOptimType.SGD, learning_rate=0.25, use_index_dedup=False,
    )
    capacity = 65536
    source = torch.arange(capacity, device="cuda") % 17
    expected = torch.arange(17, device="cuda", dtype=torch.float32)
    for live in (0, 113, capacity):
        keys = source.clone()
        keys[live:] = 125
        output = model(keys, torch.tensor([0, live], device="cuda"))
        grad = torch.ones_like(output)
        grad[live:] = 100
        output.backward(grad)
        expected -= 0.25 * torch.bincount(keys[:live], minlength=17)
    model.eval()
    with torch.no_grad():
        actual = model(torch.arange(17, device="cuda"), torch.tensor([0, 17], device="cuda"))
    torch.testing.assert_close(actual, expected[:, None].expand_as(actual), rtol=0, atol=0)
