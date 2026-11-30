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
from dynamicemb.key_value_table import _expand_tables_impl, _lookup_keys
import dynamicemb.batched_dynamicemb_function as lookup


def fixed_module(optimizer):
    def table():
        return DynamicEmbTableOptions(
            index_type=torch.long,
            embedding_dtype=torch.float32,
            device_id=torch.cuda.current_device(),
            dim=128,
            max_capacity=32768,
            init_capacity=32768,
            bucket_capacity=128,
            local_hbm_for_values=1 << 30,
            caching=False,
            score_strategy=DynamicEmbScoreStrategy.TIMESTAMP,
            initializer_args=DynamicEmbInitializerArgs(
                mode=DynamicEmbInitializerMode.NORMAL
            ),
        )

    return BatchedDynamicEmbeddingTablesV2(
        table_options=[table(), table()],
        table_names=["a", "b"],
        feature_table_map=[0, 1],
        pooling_mode=DynamicEmbPoolingMode.NONE,
        output_dtype=torch.float32,
        optimizer=optimizer,
        learning_rate=0.0625,
        use_index_dedup=False,
    )


@pytest.mark.parametrize("optimizer", [EmbOptimType.SGD, EmbOptimType.ADAM])
def test_claimed_sequence_matches_ordinary_prefetch(optimizer, monkeypatch):
    module, reference = fixed_module(optimizer), fixed_module(optimizer)
    baseline = reference.prefetch
    monkeypatch.setattr(reference, "prefetch", lambda *a, **kw: baseline(*a, **kw))
    rng = module._initializer._curand_state.state
    ref_rng = reference._initializer._curand_state.state
    ref_rng.copy_(rng)

    claims, skipped = [], []
    claim = lookup.claim_hbm_sequence

    def observe(*args):
        result = claim(*args)
        claims.append(result[2])
        skipped.append(result[5])
        return result

    monkeypatch.setattr(lookup, "claim_hbm_sequence", observe)

    n = 65536
    keys = torch.full((n,), 19, dtype=torch.long, device="cuda")
    offsets = torch.arange(n + 1, device="cuda")
    gradient = (
        (offsets[:-1, None] % 5 - 2) * (torch.arange(128, device="cuda") % 3 - 1) / 32
    ).float()

    def words(model, table, wanted):
        state = model._storage._state
        tids = torch.full_like(wanted, table)
        _, _, found, rows, _ = _lookup_keys(state, wanted, tids, const_lookup=True)
        assert bool(found.all())
        return state.tables[table].tensor()[rows]

    for step in range(30):
        # With one new key per table the random initializer order is unambiguous.
        if step == 13:
            keys[7] = 31
        if step == 26:
            keys.fill_(43)
        actual, expected = module(keys, offsets), reference(keys, offsets)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert torch.equal(rng, ref_rng)
        pins = module._storage._state.key_index_map._ref_counter
        assert int(pins.sum()) == sum(torch.unique(x).numel() for x in keys.chunk(2))
        actual.backward(gradient)
        expected.backward(gradient)
        assert int(pins.sum()) == 0
        for table, features in enumerate(keys.chunk(2)):
            wanted = torch.unique(features)
            torch.testing.assert_close(
                words(module, table, wanted),
                words(reference, table, wanted),
                atol=0,
                rtol=0,
            )
    assert False in claims and True in claims and True in skipped
    # A zero live prefix must leave table values and pins alone, including
    # when the caller supplies nonzero gradients across the allocated suffix.
    for _ in range(12):
        for model in (module, reference):
            output = model(keys, offsets)
            output.backward(torch.zeros_like(output))
        torch.cuda.synchronize()
    empty_offsets = torch.zeros_like(offsets)
    actual, expected = module(keys, empty_offsets), reference(keys, empty_offsets)
    assert actual.shape == expected.shape and int(pins.sum()) == 0
    actual.backward(gradient)
    expected.backward(gradient)
    assert int(pins.sum()) == 0
    for table, features in enumerate(keys.chunk(2)):
        wanted = torch.unique(features)
        torch.testing.assert_close(
            words(module, table, wanted), words(reference, table, wanted), atol=0, rtol=0
        )

    # Outstanding hit-only forwards keep independent pins across a real rehash.
    a = module(keys, offsets)
    b = module(keys, offsets)
    assert int(module._storage._state.key_index_map._ref_counter.max()) == 2
    keys.fill_(65537)
    with module._table_gate():
        _expand_tables_impl(module._storage._state, [True, True])
    for result, remaining in ((b, 1), (a, 0)):
        result.backward(gradient)
        assert int(module._storage._state.key_index_map._ref_counter.max()) == remaining
