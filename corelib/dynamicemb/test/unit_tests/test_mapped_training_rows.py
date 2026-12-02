# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import dynamicemb.key_value_table as kv
from dynamicemb import (
    DynamicEmbInitializerArgs,
    DynamicEmbInitializerMode,
    DynamicEmbPoolingMode,
    DynamicEmbScoreStrategy,
    DynamicEmbTableOptions,
    EmbOptimType,
)
from dynamicemb.batched_dynamicemb_tables import BatchedDynamicEmbeddingTablesV2
from dynamicemb.types import CopyMode
from dynamicemb_extensions import gather_mapped_training_rows


@pytest.mark.parametrize("width,offset", [(7, 0), (128, 0), (128, 1), (384, 1)])
@pytest.mark.parametrize(
    "capacity,host,live",
    [
        (19, None, None),
        (19, 15, 0),
        (4095, None, 4093),  # Unsorted holes must be skipped individually.
        (4096, None, 4093),  # Sorted misses follow all live sources.
        (4103, 4099, 4093),
        (4103, 4096, 4102),
    ],
)
def test_mapped_rows_bounds_and_unaligned_storage(width, offset, capacity, host, live):
    # Offset both the mapped source and GPU destination by one float to cover
    # unaligned reads and the fixed 512-byte row's aligned-store dispatch.
    table = torch.empty(23 * width + offset, pin_memory=True)[offset:].view(23, width)
    table.copy_(torch.arange(table.numel()).view_as(table))
    active = min(
        capacity,
        host if host is not None else capacity,
        live if live is not None else capacity,
    )
    indices = (torch.arange(capacity) * 17) % 23
    indices[::5] = -1
    tids = torch.zeros(capacity, device="cuda", dtype=torch.long)
    tids[active:] = 9000
    out = torch.full((capacity * width + offset,), -1.0, device="cuda")[offset:].view(
        capacity, width
    )
    expected = out.cpu()
    hits = indices[:active] >= 0
    expected[:active][hits] = table[indices[:active][hits]]
    gather_mapped_training_rows(
        torch.tensor([table.data_ptr()], device="cuda"),
        indices.cuda(),
        tids,
        out,
        torch.tensor([live], device="cuda") if live is not None else None,
        host,
    )
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def make_model(dims, optimizer, placement="host", dtype=torch.float32):
    hbm_bytes = {"hbm": 1 << 23, "cache": 1 << 16, "hybrid": 1 << 19}.get(placement, 0)
    options = [
        DynamicEmbTableOptions(
            dim=d,
            index_type=torch.int64,
            embedding_dtype=dtype,
            device_id=torch.cuda.current_device(),
            max_capacity=16384,
            bucket_capacity=128,
            local_hbm_for_values=hbm_bytes,
            caching=placement == "cache",
            score_strategy=DynamicEmbScoreStrategy.TIMESTAMP,
            initializer_args=DynamicEmbInitializerArgs(
                mode=DynamicEmbInitializerMode.CONSTANT, value=float(t + 1)
            ),
        )
        for t, d in enumerate(dims)
    ]
    pooling = (
        DynamicEmbPoolingMode.NONE if len(set(dims)) == 1 else DynamicEmbPoolingMode.SUM
    )
    return BatchedDynamicEmbeddingTablesV2(
        table_options=options,
        table_names=["a", "b"],
        feature_table_map=[0, 1],
        pooling_mode=pooling,
        output_dtype=torch.float32,
        optimizer=optimizer,
    ).train()


@pytest.mark.parametrize("optimizer", [EmbOptimType.SGD, EmbOptimType.ADAM])
@pytest.mark.parametrize("dim", [17, 128])
def test_host_training_matches_original_values_and_optimizer_state(
    monkeypatch, optimizer, dim
):
    n = 65536
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(37)

    old, new = make_model([dim, dim], optimizer), make_model([dim, dim], optimizer)
    a, b = old._storage._state, new._storage._state
    orig = kv.gather_mapped_training_rows
    calls = [0, 0]

    def compare(bases, rows, tids, out, num_valid, host_valid):
        if bases.data_ptr() == a.table_ptrs_dev.data_ptr():
            calls[0] += 1
            return kv._load_value(
                bases,
                rows,
                tids,
                out,
                a.table_value_dims,
                a.table_emb_dims,
                a.emb_dim,
                a.all_dims_vec4,
                num_valid=num_valid,
                host_num_valid=host_valid,
            )
        calls[1] += 1
        return orig(bases, rows, tids, out, num_valid, host_valid)

    monkeypatch.setattr(kv, "gather_mapped_training_rows", compare)
    store = kv.store_to_flat

    def compare_store(state, *args, **kwargs):
        if state is a:
            kwargs["ordered_writeback"] = False
        return store(state, *args, **kwargs)

    monkeypatch.setattr(kv, "store_to_flat", compare_store)
    offs = torch.tensor([0, n, 2 * n], device=device)
    # Both modules see identical empty, partially populated and fully populated tables.
    used = set()
    for step, shift in enumerate([0, 2048, 2048]):
        # First batch starts empty; the second overlaps by half and the third is warm.
        q = torch.randint(0, 4096, (2 * n,), generator=gen, device=device) + shift
        grad = torch.randint(-2, 3, (2 * n, dim), generator=gen, device=device).float()
        ref, out = old(q, offs), new(q, offs)
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
        ref.backward(grad)
        out.backward(grad)
        used.update(range(shift, shift + 4096))
        keys = torch.tensor(sorted(used), device=device).repeat(2)
        tids = torch.arange(2, device=device).repeat_interleave(len(used))
        rows_a = old._storage.find(keys, tids, CopyMode.VALUE)
        rows_b = new._storage.find(keys, tids, CopyMode.VALUE)
        torch.testing.assert_close(rows_a[5], rows_b[5], atol=0, rtol=0)
        hit = rows_a[5]
        torch.testing.assert_close(rows_a[-1][hit], rows_b[-1][hit], atol=0, rtol=0)
    assert calls == [3, 3]


@pytest.mark.parametrize(
    "placement", ["small", "short_host_count", "unequal", "hbm", "cache"]
)
def test_other_layouts_and_short_workloads_keep_their_gather(monkeypatch, placement):
    dims = [13, 17] if placement == "unequal" else [16, 16]
    model = make_model(dims, EmbOptimType.SGD, placement)

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected ordered mapped training gather")

    monkeypatch.setattr(kv, "gather_mapped_training_rows", unexpected)
    n = 8 if placement == "small" else 65536
    q = torch.arange(2 * n, device="cuda") % 37
    if placement == "short_host_count":
        # The capacity is large, but the known host bound makes the sort unprofitable.
        ids = torch.zeros_like(q)
        result = model._storage.find(q, ids, CopyMode.VALUE, host_num_valid=8)
        assert int(result[0]) == 8
    else:
        out = model(q, torch.tensor([0, n, 2 * n], device="cuda"))
        assert torch.isfinite(out).all()
        out.backward(torch.ones_like(out))


@pytest.mark.parametrize("capacity,width", [(37, 128), (4101, 384)])
def test_mapped_training_scatter_keeps_primary_rows_and_score(capacity, width):
    # The offset tests the unaligned mapped source, including Adam's two state vectors.
    pinned = torch.arange(31 * width + 1, dtype=torch.float32).pin_memory()
    payload = pinned[1:].view(31, width)
    i = torch.arange(capacity, device="cuda")
    rows, tids, positions = i % 31, torch.zeros_like(i), capacity - i - 1
    found, scores = (i % 3 != 1), i + 100
    live = capacity - 9
    rows[live:], tids[live:], positions[live:] = 2**45, 2**45, 2**45
    values = torch.full((capacity, width), -13.0, device="cuda")
    output_found, output_scores = i % 5 == 0, torch.full_like(i, -7)
    wanted_values, wanted_found, wanted_scores = (
        values.clone(),
        output_found.clone(),
        output_scores.clone(),
    )
    hits = i[:live][found[:live]]
    wanted_values[positions[hits]] = payload.cuda()[rows[hits]]
    wanted_found[positions[hits]] = True
    wanted_scores[positions[hits]] = scores[hits]
    gather_mapped_training_rows(
        i.new_tensor([payload.data_ptr()]),
        rows,
        tids,
        values,
        i.new_tensor([live]),
        capacity - 2,
        (positions, found, scores, output_found, output_scores),
    )
    torch.testing.assert_close(values, wanted_values, rtol=0, atol=0)
    assert torch.equal(output_found, wanted_found)
    assert torch.equal(output_scores, wanted_scores)


@pytest.mark.parametrize("width", [128, 384])
def test_hybrid_scatter_with_mixed_table_alignment(width):
    # All CTAs must pick the same grid stride when a later table is unaligned.
    aligned = torch.arange(37 * width, dtype=torch.float32).pin_memory().view(37, width)
    other = torch.arange(37 * width + 1, dtype=torch.float32).pin_memory()
    unaligned = other[1:].view(37, width)
    i = torch.arange(8193, device="cuda")
    tids = (i % 2) * 271
    bases = i.new_tensor([aligned.data_ptr()] * 271 + [unaligned.data_ptr()])
    rows = i % 37
    dest = i.flip(0)
    out = torch.full((i.numel(), width), -1.0, device="cuda")
    found = i % 5 != 0
    out_found, out_scores = torch.zeros_like(found), torch.full_like(i, -1)
    live = i.numel() - 7
    gather_mapped_training_rows(
        bases, rows, tids, out, i.new_tensor([live]), None,
        (dest, found, i, out_found, out_scores),
    )
    hit = found & (i < live)
    expected = torch.full_like(out, -1)
    for tid, table in [(0, aligned), (271, unaligned)]:
        selected = hit & (tids == tid)
        expected[dest[selected]] = table.cuda()[rows[selected]]
    assert torch.equal(out, expected)
    assert torch.equal(out_found[dest], hit)
    assert torch.equal(out_scores[dest[hit]], i[hit])


@pytest.mark.parametrize("width,offset", [(128, 0), (128, 1), (384, 1), (13, 1)])
@pytest.mark.parametrize(
    "cap,live,bound",
    [(39, 0, None), (37, None, 29), (4101, 3911, None), (4109, 4080, 3900)],
)
def test_finalized_mapped_store(width, offset, cap, live, bound):
    # Each physical row is written at most once. Several keys may deliberately
    # select the same finalized source row. Invalid rows and the tail stay untouched.
    n = min(cap, live if live is not None else cap, bound if bound is not None else cap)
    table = torch.full((cap * width + offset,), -1, dtype=torch.int32, pin_memory=True)[
        offset:
    ].view(cap, width)
    values = torch.arange(cap * width + offset, dtype=torch.int32, device="cuda")[
        offset:
    ].view(cap, width)
    i = torch.arange(cap)
    rows = cap - 1 - i
    rows[::5] = -1
    tids = torch.zeros_like(i)
    tids[n:] = 99991
    inputs = (i // 2 + 3) % cap
    inputs[1::7] = -1
    inputs[2::31] = cap
    good = (i < n) & (rows >= 0) & (inputs >= 0) & (inputs < cap)
    expected = table.clone()
    expected[rows[good]] = values.cpu()[inputs[good]]
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        kv.store_mapped_training_rows(
            torch.tensor([table.data_ptr()], device="cuda"),
            rows.cuda(),
            tids.cuda(),
            values,
            None if live is None else torch.tensor([live], device="cuda"),
            bound,
            inputs.cuda(),
        )
    side.synchronize()
    assert torch.equal(table, expected)


@pytest.mark.skipif(not kv._supports_hybrid_host_writes, reason="requires AVX-512F")
def test_hybrid_sgd_cpu_write_visible_to_other_stream_and_retained_graph(monkeypatch):
    old = make_model([128, 128], EmbOptimType.SGD, "hybrid")
    new = make_model([128, 128], EmbOptimType.SGD, "hybrid")
    scatter = kv._scatter_hybrid_host_rows
    try_write = kv.HybridStorage._try_host_write
    calls = []

    def choose(storage, *args):
        return storage is new._storage and try_write(storage, *args)

    def record(*args):
        success = scatter(*args)
        calls.append(success)
        return success

    monkeypatch.setattr(kv.HybridStorage, "_try_host_write", choose)
    monkeypatch.setattr(kv, "_scatter_hybrid_host_rows", record)
    keys = torch.arange(12000, device="cuda").repeat(2)
    table_ids = torch.arange(2, device="cuda").repeat_interleave(12000)
    value_rows = (keys + 3 * table_ids).float()[:, None].expand(-1, 128).contiguous()
    for model in (old, new):
        model._storage.insert(keys, table_ids, value_rows)

    # Different bags and features revisit the same keys. The live count and
    # the number of host-tier rows are smaller than the backing capacity.
    gen = torch.Generator(device="cuda").manual_seed(73)
    ids = torch.randint(12000, (2 * 65536,), device="cuda", generator=gen)
    offsets = ids.new_tensor([0, 65536, ids.numel()])
    grad = torch.randint(-2, 3, (ids.numel(), 128), device="cuda", generator=gen).float()
    other = torch.cuda.Stream()
    old_out, new_out = old(ids, offsets), new(ids, offsets)
    assert torch.equal(old_out, new_out)
    for keep in (True, False):
        old_out.backward(grad, retain_graph=keep)
        new_out.backward(grad, retain_graph=keep)
        other.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(other):
            ref = old._storage.find(keys, table_ids, CopyMode.VALUE)
            got = new._storage.find(keys, table_ids, CopyMode.VALUE)
            assert torch.equal(ref[5], got[5])
            assert torch.equal(ref[-1][ref[5]], got[-1][got[5]])
        torch.cuda.current_stream().wait_stream(other)
    assert calls == [True, True]


def test_hybrid_sgd_refresh_casts_f32_values_for_f16_tables(monkeypatch):
    model = make_model([128, 128], EmbOptimType.SGD, "hybrid", torch.float16)
    hit = []
    try_write = kv.HybridStorage._try_host_write

    def record(*args):
        used_cpu_path = try_write(*args)
        hit.append(used_cpu_path)
        return used_cpu_path

    monkeypatch.setattr(kv.HybridStorage, "_try_host_write", record)
    keys = torch.arange(12000, device="cuda").repeat(2)
    tids = torch.arange(2, device="cuda").repeat_interleave(12000)
    rows = (keys + tids).float()[:, None].expand(-1, 128).contiguous()
    model._storage.insert(keys, tids, rows)
    # Lower the size threshold so the capacity satisfies the dispatch predicate.
    monkeypatch.setattr(kv, "_MIN_ORDERED_HOST_WRITES", keys.numel())
    values = rows * 0.1234
    model._storage.insert(keys, tids, values, preserve_existing=True, ordered_writeback=True)
    found = model._storage.find(keys, tids, CopyMode.VALUE)
    assert hit == [False]
    assert found[5].all()
    assert torch.equal(found[-1].half(), values.half())
