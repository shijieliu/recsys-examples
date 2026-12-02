# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from dynamicemb.extendable_tensor import HostExtendableBuffer
from dynamicemb.scored_hashtable import (
    ScoreArg,
    ScorePolicy,
    ScoreSpec,
    get_scored_table,
)
from dynamicemb.utils import decode_table_values
from dynamicemb_extensions import (
    CurandStateContext,
    PoolingMode,
    exchange_cache_storage,
    gather_embedding_pooled,
    prepare_cache_lookup,
)


def _ids(values):
    return torch.tensor(values, dtype=torch.int64, device="cuda")


def _maps(cache, backing):
    cache_map = (
        cache.table_storage_,
        cache.table_bucket_offsets_,
        cache.bucket_capacity_,
        cache._ref_counter,
        cache.overflow_table_storage_,
        cache.overflow_bucket_capacity_,
        cache.overflow_output_offsets_,
        cache.num_scores_,
        cache.table_global_capacities_,
    )
    backing_map = (
        backing.table_storage_,
        backing.table_bucket_offsets_,
        backing.bucket_capacity_,
        backing.rows_,
        backing.num_scores_,
        backing.table_global_capacities_,
    )
    return cache_map, backing_map


def _fixture(dtype):
    def table(**layout):
        return get_scored_table(
            capacity=[256, 128],
            bucket_capacity=128,
            key_type=torch.int64,
            score_specs=[ScoreSpec(name="score", policy=ScorePolicy.ACCUMULATE)],
            **layout,
        )

    cache = table(enable_overflow=True)
    backing = table(use_rows=True)
    const = ScoreArg("score", None, ScorePolicy.CONST)
    cache.insert(_ids([11, 12]), _ids([0, 1]), const)
    keys = _ids([11, 12, 13, 10, 11, 12, 11, 12])
    tids = _ids([0, 0, 0, 1, 1, 1])
    held = _ids([0, 1, 3, 5])
    rows = backing.insert(
        keys[held],
        tids[held],
        ScoreArg("score", torch.zeros_like(held), ScorePolicy.ASSIGN),
    )
    # Keep distinct raw values per table, row and coordinate. The second
    # table has wider embeddings; optimizer state starts at max_emb_dim in
    # the staged output, and at its table's own width in the backing buffer.
    widths = [9, 12]
    buffers = [
        (torch.arange(2 * width, device="cuda").reshape(2, width) + t * 16).to(dtype)
        for t, width in enumerate(widths)
    ]
    cache_map, backing_map = _maps(cache, backing)
    layout = (
        _ids([b.data_ptr() for b in buffers]),
        _ids([3, 4]),
        _ids(widths),
        4,
        12,
        dtype,
    )
    scores = torch.arange(1, keys.numel() + 1, device="cuda")
    args = (
        keys,
        _ids([0, 3, 6]),
        cache_map,
        backing_map,
        layout,
        (None, ScorePolicy.CONST),
        (scores, ScorePolicy.ACCUMULATE),
    )
    return args, buffers, rows, backing, (held, tids)


@pytest.mark.parametrize(
    "mode,dtype,words,ftrl",
    [
        ("constant", torch.float16, True, False),
        ("debug", torch.float32, False, True),
        ("constant", torch.float8_e4m3fn, True, False),
        ("uniform", torch.float32, False, False),
        ("normal", torch.bfloat16, False, False),
        ("truncated_normal", torch.float16, False, False),
    ],
)
def test_prepare_cache_rows(mode, dtype, words, ftrl):
    args, buffers, source_rows, backing, (held, tids) = _fixture(dtype)
    keys, _, cache_map, _, _, _, (scores, _) = args
    weights = scores + 10
    scalars = {
        "debug": [],
        "constant": [1.0],
        "uniform": [0.5, 1.5],
        "normal": [1.0, 0.25],
        "truncated_normal": [0.0, 1.0, -1.0, 1.0],
    }[mode]
    params = torch.tensor([[0.5], [1.0]], device="cuda") if mode == "constant" else None
    rng = (
        CurandStateContext().state
        if mode in {"uniform", "normal", "truncated_normal"}
        else None
    )
    init = (mode, scalars, params, rng, 0.75, words, ftrl)
    mask, slots, result_ids, n, pos, staged, new = prepare_cache_lookup(
        *args, init, weights, scores
    )
    mk, mt, values, mw, ms, absent = staged
    new_keys, new_ids, num_new, new_rows, new_pos, new_weights, new_scores = new
    assert mask[:6].tolist() == [False, True, True, True, True, False]
    assert torch.equal(mask[:6], slots[:6] == -1)
    assert int(cache_map[3].sum()) == 2
    assert result_ids[:6].tolist() == tids.tolist()
    assert int(n) == 4 and pos[:4].tolist() == [1, 2, 3, 4]
    assert mk[:4].tolist() == [12, 13, 10, 11] and mt[:4].tolist() == [0, 0, 1, 1]
    assert mw[:4].tolist() == weights[pos[:4]].tolist()
    assert ms[:4].tolist() == scores[pos[:4]].tolist()
    assert absent[:4].tolist() == [False, True, False, True]
    assert int(num_new) == 2 and new_rows[:2].tolist() == [1, 3]
    assert new_keys[:2].tolist() == [13, 11] and new_ids[:2].tolist() == [0, 1]
    assert new_pos[:2].tolist() == [2, 4]
    assert new_weights[:2].tolist() == weights[new_pos[:2]].tolist()
    assert new_scores[:2].tolist() == scores[new_pos[:2]].tolist()
    looked_up, *_ = backing.lookup(
        keys[held], tids[held], ScoreArg("score", None, ScorePolicy.CONST)
    )
    assert looked_up.tolist() == scores[held].tolist()

    for m, t, src, dim in [(0, 0, 1, 3), (2, 1, 2, 4)]:
        raw = buffers[t][int(source_rows[src])].view(torch.uint8)
        row = values[m].view(torch.uint8)
        word = values.element_size()
        assert torch.equal(row[: dim * word], raw[: dim * word])
        assert torch.equal(row[4 * word : (4 + 2 * dim) * word], raw[dim * word :])
    for m, dim in [(1, 3), (3, 4)]:
        emb = decode_table_values(values[m, :4], torch.float32)
        if mode == "constant":
            assert bool((emb == (0.5 if m == 1 else 1.0)).all())
        elif mode == "debug":
            assert bool((emb == mk[m]).all())
        elif mode == "uniform":
            assert bool(((emb >= 0.5) & (emb <= 1.5)).all())
        elif mode == "truncated_normal":
            assert bool((emb.abs() <= 1).all())
        else:
            assert bool(emb.isfinite().all()) and emb.unique().numel() > 1
        state = values[m, 4:]
        if words:
            state = state.view(torch.uint8).view(torch.float32)
        if ftrl:
            assert bool((state[:dim] == 0).all()) and bool(
                (state[dim : 2 * dim] == 0.75).all()
            )
        else:
            assert bool((state == 0.75).all())


def test_prepare_releases_hits_on_failure():
    args, buffers, _, _, _ = _fixture(torch.float32)
    init = ("constant", [0.0], None, None, 0.0, False, False)
    # The invalid compacted field is discovered after lookup pinned cache hits.
    with pytest.raises(RuntimeError, match="8-byte"):
        prepare_cache_lookup(
            *args, init, torch.zeros_like(args[0], dtype=torch.float32)
        )
    assert buffers and not bool(args[2][3].any())


@pytest.mark.parametrize("mode,params", [
    ("normal", [0.0, 0.75]),
    ("uniform", [-0.75, 0.75]),
    ("truncated_normal", [0.0, 0.4, -0.5, 0.5]),
])
@pytest.mark.parametrize("row_bytes,defer", [(256, False), (512, True), (1536, True)])
def test_dense_copy_retains_rng_sequence(mode, params, row_bytes, defer):
    # Use the same initialized curandStateXORWOW workers for both preparations.
    # Four warps repeatedly process interleaved backing hits and new rows.
    initialized = CurandStateContext().state
    props = torch.cuda.get_device_properties(initialized.device)
    workers = props.multi_processor_count * props.max_threads_per_multi_processor
    state = initialized.reshape(workers, -1)[:128].flatten().clone()
    uniform_state = state.clone()
    n, dim, width = 149, 64, row_bytes // 2
    cache = get_scored_table([512], bucket_capacity=128, enable_overflow=True)
    backing = get_scored_table([512], bucket_capacity=128, use_rows=True)
    keys = torch.arange(1, n + 1, device="cuda")
    held = torch.nonzero(keys % 11 < 8).flatten()
    physical = backing.insert(
        keys[held], torch.zeros_like(held), ScoreArg("timestamp", None, ScorePolicy.CONST)
    )
    buffer = torch.empty((n, width), device="cuda", dtype=torch.float16)
    buffer[physical] = keys[held, None].expand(-1, width).to(buffer.dtype)
    cache_map, backing_map = _maps(cache, backing)

    def prepare(widths, rng, sources=None):
        layout = (_ids([buffer.data_ptr()]), *widths, dim, width, buffer.dtype)
        const = (None, ScorePolicy.CONST)
        return prepare_cache_lookup(
            keys, _ids([0, n]), cache_map, backing_map, layout, const, const,
            (mode, params, None, rng, 0.625, False, False), deferred_sources=sources)
    generic = prepare((_ids([dim]), _ids([width])), state)
    sources = _ids([]) if defer else None
    dense = prepare((None, None), uniform_state, sources)
    assert int(generic[3]) == int(dense[3]) == n
    assert int(dense[6][2]) == n - held.numel()
    assert torch.equal(dense[5][2], generic[5][2])
    assert torch.equal(dense[5][5], generic[5][5])
    assert torch.equal(dense[5][2][held], buffer[physical])
    assert torch.equal(state, uniform_state)

    # Once every row exists, dense preparation only copies. The raw-copy
    # branch must leave all random workers at the same position.
    rest = torch.nonzero(keys % 11 >= 8).flatten()
    added = backing.insert(
        keys[rest], torch.zeros_like(rest), ScoreArg("timestamp", None, ScorePolicy.CONST)
    )
    buffer[added] = keys[rest, None].expand(-1, width).to(buffer.dtype)
    before = state.clone()
    generic = prepare((_ids([dim]), _ids([width])), state)
    sources = _ids([]) if defer else None
    dense = prepare((None, None), uniform_state, sources)
    assert int(dense[6][2]) == 0 and not bool(dense[5][5].any())
    if defer:
        row_for_key = torch.empty_like(keys)
        row_for_key[held] = physical
        row_for_key[rest] = added
        assert torch.equal(sources, buffer.data_ptr() + row_for_key * row_bytes)
    else:
        assert torch.equal(dense[5][2], generic[5][2])
        assert torch.equal(dense[5][2], keys[:, None].expand(-1, width).to(buffer.dtype))
    assert torch.equal(before, state) and torch.equal(before, uniform_state)


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("gated", [False, True])
def test_joint_timestamped_cache_probe(mixed, gated):
    live = 4101
    keys = torch.arange(1, live + 8, device="cuda", dtype=torch.long)
    ids = (keys > 2049).long() * 2
    cache = get_scored_table([4096, 1024, 4096], bucket_capacity=1024, enable_overflow=True)
    backing = get_scored_table([4096, 128, 4096], bucket_capacity=128, use_rows=True)
    score = ScoreArg("timestamp", None, ScorePolicy.CONST)
    cache_hits = keys % 3 == 0
    back_hits = (keys % 7 != 0) | cache_hits if mixed else torch.ones_like(keys, dtype=torch.bool)
    cache.insert(keys[cache_hits], ids[cache_hits], score)
    physical = backing.insert(keys[back_hits], ids[back_hits], score)
    values = [torch.empty((4096, 128), device="cuda") for _ in range(3)]
    for table in (0, 2):
        owned = ids[back_hits] == table
        values[table][physical[owned]] = keys[back_hits][owned, None].float()
    maps = _maps(cache, backing)
    initial = [a.clone() for a in (cache.table_storage_, backing.table_storage_, cache._ref_counter)]
    layout = (_ids([v.data_ptr() for v in values]), None, None, 128, 128, torch.float32)
    clock = (None, ScorePolicy.GLOBAL_TIMER)
    def run(sources):
        return prepare_cache_lookup(
            keys, _ids([0, 2049, 2049, live]), *maps, layout, clock, clock,
            ("constant", [2.5], None, None, 0.0, False, False), deferred_sources=sources, gated=gated)
    ref = run(None)
    def stamped(table):
        # CONST insertion left timestamp words zero. Compare which resident
        # keys had a timestamp updated; the two calls read different clocks.
        return table.lookup(keys, ids, score)[0].ne(0)
    stamps = [stamped(t) for t in (cache, backing)]
    pins = cache._ref_counter.clone()
    for tensor, saved in zip((cache.table_storage_, backing.table_storage_, cache._ref_counter), initial):
        tensor.copy_(saved)
    sources = _ids([])
    actual = run(sources)
    bound = int(ref[3])
    assert int(actual[3]) == bound and int(actual[6][2]) == int(ref[6][2])
    for expected, result in zip(ref[:3], actual[:3]):
        assert torch.equal(expected[:live], result[:live])
    for j in (0, 1, 5):
        assert torch.equal(ref[5][j][:bound], actual[5][j][:bound])
    assert torch.equal(ref[4][:bound], actual[4][:bound])
    assert torch.equal(cache._ref_counter, pins)
    for t, expected in zip((cache, backing), stamps):
        assert torch.equal(stamped(t), expected)
    if mixed:
        assert torch.equal(actual[5][2][:bound], ref[5][2][:bound])
    else:
        rows = torch.empty_like(keys)
        rows[back_hits] = physical
        bases = layout[0][ids]
        positions = actual[4][:bound]
        assert torch.equal(sources[:bound], (bases + rows * 512)[positions])


@pytest.mark.parametrize("width", [128, 384])
@pytest.mark.parametrize("reserve,has_victims", [(False, True), (True, False), (True, True)])
def test_deferred_cache_exchange(width, reserve, has_victims):
    # A single cache bucket gives one victim per new entry. Padding the input
    # buffer exercises ranked placement, whose report includes the backing count.
    n = 1024
    cache = get_scored_table([n], bucket_capacity=n, enable_overflow=True)
    backing = get_scored_table([8 * n], bucket_capacity=n, use_rows=True)
    const = (None, ScorePolicy.CONST)
    score = ScoreArg("timestamp", *const)
    keys = torch.arange(1, 2 * n + 1, device="cuda")
    physical = backing.insert(keys, torch.zeros_like(keys), score)
    backing_rows = torch.arange(2 * n * width, device="cuda", dtype=torch.float32).view(-1, width)
    expected = backing_rows[physical[n:]].clone()
    cache_rows = torch.full((n + cache.overflow_bucket_capacity_, width), -1.0, device="cuda")
    dirty = backing_rows[physical[:n]] + 3.5
    if has_victims:
        resident = cache.insert(keys[:n], torch.zeros_like(keys[:n]), score)
        cache_rows[resident] = dirty
    incoming = torch.empty(4 * n if reserve else n, dtype=keys.dtype, device="cuda")
    incoming[:n] = keys[n:]
    cache_map, backing_map = _maps(cache, backing)
    def layout(rows):
        return _ids([rows.data_ptr()]), None, None, 128, width, rows.dtype
    source = _ids([])
    _, slots, _, count, positions, staged, new = prepare_cache_lookup(
        incoming, _ids([0, n]), cache_map, backing_map, layout(backing_rows), const, const,
        ("constant", [1.0], None, None, 0.0, False, False), deferred_sources=source)
    mutation = (cache.bucket_sizes, cache.overflow_bucket_sizes, cache.score_fn_key_,
                backing.bucket_sizes, backing.row_counters_, backing.row_limits_, backing.score_fn_key_)
    result = exchange_cache_storage(
        cache_map, backing_map, layout(cache_rows), layout(backing_rows), mutation,
        (None, ScorePolicy.GLOBAL_TIMER), const,
        (staged[0], staged[1], None, positions, count), (new[0], new[1], new[3], new[2]),
        staged[2], slots, False, False, deferred_sources=source)
    assert result[:3] == (n, n if has_victims else 0, 0)
    assert torch.equal(staged[2][:n], expected)
    assert torch.equal(cache_rows[slots[:n]], expected)
    assert slots[:n].unique().numel() == n
    assert torch.all(cache._ref_counter[slots[:n]] == 1)
    if has_victims:
        assert torch.equal(backing_rows[physical[:n]], dirty)


@pytest.mark.parametrize("width,offset_word,n,empty,missing,bounded", [
    (128, 0, 32768, 0, 0, False), (128, 1, 33792, 1, 0, False), (384, 1, 132096, 0, 0, False),
    (128, 1, 148480, 1, 0, False),
    (128, 0, 65536, 1, 1, False), (128, 0, 65536, 65536, 0, False),
    (128, 0, 65536, 65536, 0, True),
    (384, 0, 68608, 0, 0, False), (384, 1, 68608, 1, 1, False),
    (384, 0, 68608, 68608, 0, True), (384, 1, 68608, 49152, 0, False),
])
def test_ordered_duplex_preserves_staging_and_dirty_destinations(width, offset_word, n, empty, missing, bounded):
    _check_ordered_duplex(width, offset_word, n, empty, missing, bounded, False)


@pytest.mark.parametrize("offset_word,n,empty,missing", [
    (0, 132096, 0, 0), (1, 132096, 1, 0), (0, 68608, 0, 0), (1, 132096, 1, 1),
])
def test_deferred_adam_exchange(offset_word, n, empty, missing):
    _check_ordered_duplex(384, offset_word, n, empty, missing, False, True)


@pytest.mark.parametrize("offset_word,n,empty,missing", [
    (0, 196608, 0, 0), (1, 196608, 1, 0), (0, 68608, 0, 0), (1, 196608, 1, 1),
])
def test_deferred_sgd_exchange(offset_word, n, empty, missing):
    _check_ordered_duplex(128, offset_word, n, empty, missing, False, True)


def _check_ordered_duplex(width, offset_word, n, empty, missing, bounded, defer_adam):
    bucket = 1024
    cache = get_scored_table([n], bucket_capacity=bucket, enable_overflow=True)
    backing = get_scored_table([4 * n], bucket_capacity=bucket, use_rows=True)
    candidates = torch.arange(5 * n, device="cuda") + 1
    by_bucket, offsets, _ = cache.bucketize_keys(candidates, torch.zeros_like(candidates))
    assert int(offsets.diff().min()) >= 2 * bucket
    tile = offsets[:-1, None] + torch.arange(bucket, device="cuda")
    old = by_bucket[tile.flatten()]
    # Mix home buckets so contiguous staging rows have different source pages.
    incoming = by_bucket[(tile + bucket).T.flatten()]
    keys = torch.cat((old, incoming))
    const = (None, ScorePolicy.CONST)
    score = ScoreArg("timestamp", *const)
    stored = keys[:2 * n - missing]
    physical = backing.insert(stored, torch.zeros_like(stored), score)
    # With an empty slot, the two directions have unequal lengths and the
    # last tile of the mixed worklist has an odd number of rows.
    resident = old[:n - empty]
    old_slots = cache.insert(resident, torch.zeros_like(resident), score) if resident.numel() else resident

    device = keys.device
    # The one-word offset exercises raw table pointers that cannot use a
    # 16-byte vector or bulk store. The three stripes represent weights and moments.
    owner = HostExtendableBuffer((2 * n * width + offset_word,), torch.float32, device)
    words = owner.tensor()
    backing_rows = words[offset_word:].view(-1, width)
    indices = torch.arange(2 * n * width, device=device, dtype=torch.int32)
    truth = (indices % (1 << 23)).float().view(-1, width)
    # Keep rows identifiable even across repeated exact-FP32 word patterns.
    truth[:, 0] = torch.arange(2 * n, device=device)
    backing_rows[physical.to(backing_rows.device)] = truth[:stored.numel()].to(backing_rows.device)
    dirty = -truth[:n - empty] - 1
    cached = torch.empty((n + cache.overflow_bucket_capacity_, width), device=device)
    cached[old_slots] = dirty

    def layout(rows):
        return _ids([rows.data_ptr()]), None, None, 128, width, rows.dtype

    cache_map, backing_map = _maps(cache, backing)
    deferred = _ids([])
    misses, slots, tids, count, pos, staged, new = prepare_cache_lookup(
        incoming, _ids([0, n]), cache_map, backing_map, layout(backing_rows), const, const,
        ("constant", [13.25], None, None, 0.0, False, False), deferred_sources=deferred)
    mutation = (cache.bucket_sizes, cache.overflow_bucket_sizes, cache.score_fn_key_,
                backing.bucket_sizes, backing.row_counters_, backing.row_limits_, backing.score_fn_key_)
    live = n
    new_count = new[2]
    if bounded:
        # A negative backing count means zero admissions. Check both ends of
        # the live range by giving the padded tail valid, recognizable rows.
        live = 32769
        count.fill_(live)
        new_count = torch.full_like(new_count, -1)
        deferred[live:] = deferred[:1].clone()
        staged[2].fill_(-4321)
    # Exercise the public operator on a non-default caller stream. A mixed batch must finish ordinary initialization before
    # any backing row is reassigned.
    completion = [] if defer_adam else None
    caller = torch.cuda.Stream()
    caller.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(caller):
        # Repeat each live occurrence in reverse order, then poison the suffix.
        reverse = torch.arange(live - 1, -1, -1, device=device).repeat(2)
        reverse = torch.cat((reverse, _ids([-1, n + 1])))
        sequence = (reverse, _ids([2 * live]), tids, misses)
        result = exchange_cache_storage(
            cache_map, backing_map, layout(cached), layout(backing_rows), mutation,
            (None, ScorePolicy.GLOBAL_TIMER), const, (staged[0], staged[1], None, pos, count),
            (new[0], new[1], new[3], new_count), staged[2], slots, False, False,
            deferred_sources=deferred, backing_on_host=True, sequence=sequence,
            deferred_adam=completion)
    torch.cuda.current_stream().wait_stream(caller)
    expect_pending = defer_adam and not missing and (
        (width == 384 and live > 98304 and n - empty >= 32768)
        or (width == 128 and live - 49152 >= 98304 and n - empty >= 98304)
    )
    if defer_adam:
        assert len(completion) == int(expect_pending)
    if expect_pending:
        # Forward returns the exact occurrence weights, owns a pin for each new
        # slot, and leaves the old rows intact until the full transfer commits.
        assert torch.equal(result[4][:2 * live], truth[n:, :128][sequence[0][:2 * live]])
        assert torch.equal(cached[old_slots], dirty)
        prior = backing_rows.to(device)[physical[:n - empty]]
        if width == 128:
            # Exactly the bounded tail still awaits writeback. The actual
            # victim order follows the reservation and may differ from key order.
            clean = (prior == truth[:n - empty]).all(dim=1)
            updated = (prior == dirty).all(dim=1)
            assert int(clean.sum()) == min((n - empty) // 8, 12 * 2048)
            assert (clean | updated).all()
        else:
            assert torch.equal(prior, truth[:n - empty])
        assert torch.all(cache._ref_counter[slots[:live]] == 1)
        from dynamicemb_extensions import _finish_cache_adam_exchange

        worker = torch.cuda.Stream()
        worker.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(worker):
            _finish_cache_adam_exchange(completion[0])
        torch.cuda.current_stream().wait_stream(worker)
        with pytest.raises(RuntimeError, match="already been consumed"):
            _finish_cache_adam_exchange(completion[0])
    assert int(new[2]) == missing
    if missing:
        truth[-missing:, :128] = 13.25
        truth[-missing:, 128:] = 0  # Initial Adam moments.
        _, found, row = backing.lookup(keys[-missing:], torch.zeros_like(keys[-missing:]), score)
        assert bool(found.all())
        assert torch.equal(backing_rows.to(device)[row], truth[-missing:])
    assert result[:3] == (live, n - empty, 0)
    if expect_pending or ((width == 128 or live <= 98304) and not missing and n - empty >= 32768):
        assert result[4] is not None
        assert torch.equal(result[4][:2 * live], truth[n:, :128][sequence[0][:2 * live]])
    else:
        assert result[4] is None
    if bounded:
        assert (staged[2][live:] == -4321).all()
    slots = slots[:live]
    assert slots.unique().numel() == live
    assert torch.equal(staged[2][:live], truth[n:n + live])
    assert torch.equal(cached[slots], truth[n:n + live])
    backing_result = backing_rows.to(device)[physical[:n]]
    assert torch.equal(backing_result[:n - empty], dirty)
    assert torch.equal(backing_result[n - empty:], truth[n - empty:n])
    assert int(cache._ref_counter.sum()) == live and torch.all(cache._ref_counter[slots] == 1)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float8_e4m3fn])
def test_unaligned_dense_cache_moves_raw_words(dtype):
    def buffer(rows):
        element = torch.empty((), dtype=dtype).element_size()
        raw = torch.full((rows * 256 + 2 * element,), 91, device="cuda", dtype=torch.uint8)
        payload = raw[element:-element].view(rows, 256)
        values = payload.view(dtype)
        assert values.data_ptr() % 16 != 0
        layout = (_ids([values.data_ptr()]), None, None, values.shape[1], values.shape[1], dtype)
        return raw, payload, values, layout

    cache = get_scored_table([128], bucket_capacity=128, enable_overflow=True)
    backing = get_scored_table([1024], bucket_capacity=128, use_rows=True)
    cache_map, backing_map = _maps(cache, backing)
    keys = torch.arange(1, 130, device="cuda")
    tids = torch.zeros_like(keys)
    score = ScoreArg("timestamp", None, ScorePolicy.CONST)
    held = cache.insert(keys[:-1], tids[:-1], score)
    physical = backing.insert(keys, tids, score)
    cache_owner, cache_raw, _, cache_values = buffer(128 + cache.overflow_bucket_capacity_)
    back_owner, back_raw, _, backing_values = buffer(keys.numel())
    col = torch.arange(256, device="cuda")
    newest = (keys[:-1, None] + col).to(torch.uint8)
    cache_raw[held] = newest
    back_raw[physical[-1]] = (3 * col).to(torch.uint8)

    const = (None, ScorePolicy.CONST)
    _, slots, _, count, positions, staged, new = prepare_cache_lookup(
        keys[-1:], _ids([0, 1]), cache_map, backing_map, backing_values, const, const,
        ("constant", [0.0], None, None, 0.0, False, False))
    assert int(count) == 1 and int(new[2]) == 0
    assert torch.equal(staged[2][0].view(torch.uint8), back_raw[physical[-1]])
    stage_owner, stage_raw, stage_values, _ = buffer(1)
    stage_raw.copy_(staged[2].view(torch.uint8))
    mutation = (cache.bucket_sizes, cache.overflow_bucket_sizes, cache.score_fn_key_,
                backing.bucket_sizes, backing.row_counters_, backing.row_limits_, backing.score_fn_key_)
    attempted, evicted, refused, _, _ = exchange_cache_storage(
        cache_map, backing_map, cache_values, backing_values, mutation,
        (None, ScorePolicy.GLOBAL_TIMER), const, (staged[0], staged[1], None, positions, count),
        (new[0], new[1], new[3], new[2]), stage_values, slots, False, False)
    assert (attempted, evicted, refused) == (1, 1, 0)
    _, found, _ = cache.lookup(keys[:-1], tids[:-1], score)
    gone = torch.nonzero(~found).flatten()
    assert gone.numel() == 1
    assert torch.equal(back_raw[physical[gone]], newest[gone])
    assert torch.equal(cache_raw[slots[0]], stage_raw[0])
    for owner in (cache_owner, back_owner, stage_owner):
        assert int(owner[0]) == int(owner[-1]) == 91


@pytest.mark.parametrize("dim", [32, 64, 256, 512])
@pytest.mark.parametrize("mode, weighted", [
    (PoolingMode.KSum, False), (PoolingMode.KMean, False), (PoolingMode.KSum, True)
])
def test_pinned_pool_rows(dim, mode, weighted):
    # Two physical tables with unequal row strides. Some inputs point to a missing slot.
    # The input includes empty bags, repeated keys, partial thread blocks and long bags.
    device = "cuda"
    strides = [dim + 4, dim + 8]
    tables = [
        torch.arange(7 * stride + offset, dtype=torch.float, device=device)[offset:].view(7, stride)
        for offset, stride in enumerate(strides)
    ]
    counts = [0, 1, 4, 19, 33, 65, 2, 0, 17, 32]
    offsets = torch.tensor([0] + counts, device=device, dtype=torch.long).cumsum(0)
    n = sum(counts)
    tids = [1, 1, 0, 1, 0, 0, 1]
    slots = [3, -1, 3, 0, -1, 5, 1]
    positions = torch.arange(n, device=device) % len(tids)
    weights = (torch.arange(n, device=device, dtype=torch.float32) % 9 - 4) / 4 if weighted else None
    # A sliced output also exercises the scalar fallback for unaligned stores.
    offset = int(dim == 32 and weighted)
    output = torch.full((10 * dim + offset,), float("nan"), device=device)[offset:].view(5, 2 * dim)
    source = (
        torch.tensor([t.data_ptr() for t in tables], device=device), torch.tensor(strides, device=device),
        torch.tensor(slots, device=device), torch.tensor(tids, device=device), torch.float32,
    )
    gather_embedding_pooled(source, output, positions, offsets, mode, 2 * dim, 5,
                            None, dim, weights, True)
    zeros = torch.zeros(dim, device=device)
    values = torch.stack([tables[t][s, :dim] if s >= 0 else zeros for t, s in zip(tids, slots)])[positions]
    if weights is not None:
        values *= weights.unsqueeze(1)
    expected = torch.empty_like(output)
    start = 0
    for i, count in enumerate(counts):
        table, batch = divmod(i, 5)
        summed = values[start:start + count].sum(0)
        if mode == PoolingMode.KMean and count:
            summed /= count
        expected[batch, table * dim:(table + 1) * dim] = summed
        start += count
    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize(
    "dtype,host_n,device_n",
    [(torch.float32, None, 8), (torch.float16, 8, 9), (torch.uint8, 9, 8)],
)
@pytest.mark.parametrize("cache_width,offset_map", [(128, None), (1024, None), (1024, "cache"), (1024, "backing")])
def test_eval_lookup_copies_final_rows(dtype, host_n, device_n, cache_width, offset_map):
    from dynamicemb_extensions import flagged_compact, lookup_embedding_rows

    args, backing_buffers, _, backing, _ = _fixture(dtype)
    _, _, _, backing_map, backing_layout, _, _ = args
    # Fill and pin a whole main bucket, then place another key in overflow.
    cache = get_scored_table(
        capacity=[cache_width] * 2, bucket_capacity=cache_width, key_type=torch.int64,
        score_specs=[ScoreSpec(name="score", policy=ScorePolicy.ACCUMULATE)],
        enable_overflow=True,
    )
    const = ScoreArg("score", None, ScorePolicy.CONST)
    resident = torch.arange(1, cache_width + 1, device="cuda")
    # Key 10 already has a backing value. Its pinned-cache overflow value
    # must win, just as a primary hit wins over both lower tiers.
    resident[9] = cache_width + 1
    second = torch.ones_like(resident)
    cache.increment_counter(cache.insert(resident, second, const), second)
    overflow_slot, *_ = cache.insert_and_evict_with_counter_and_overflow(
        _ids([10]), _ids([1]), ScoreArg("score", _ids([1]), ScorePolicy.ASSIGN)
    )
    assert overflow_slot.item() >= cache_width
    counts_before = cache._ref_counter.clone()
    widths = [9, 12]
    cache_buffers = [
        torch.arange(4 * cache_width * w, device="cuda").reshape(-1, w).to(dtype) for w in widths
    ]
    cache_layout = (_ids([b.data_ptr() for b in cache_buffers]), *backing_layout[1:])
    cache_map = (
        cache.table_storage_, cache.table_bucket_offsets_, cache.bucket_capacity_,
        None, cache.num_scores_, cache.table_global_capacities_,
    )
    if offset_map is not None:
        # Eight-byte alignment supports atomic keys and the four-byte digest
        # path. A packed sixteen-byte digest read would be misaligned.
        mapping = cache_map if offset_map == "cache" else backing_map
        raw = mapping[0]
        shifted = torch.empty(raw.numel() + 8, device=raw.device, dtype=raw.dtype)[8:]
        shifted.copy_(raw)
        assert shifted.data_ptr() % 16 == 8
        if offset_map == "cache":
            cache_map = (shifted, *mapping[1:])
        else:
            backing_map = (shifted, *mapping[1:])
    overflow = (
        cache.overflow_table_storage_, cache.overflow_bucket_capacity_,
        cache.overflow_output_offsets_,
    )
    keys = _ids([12, 10, 12, 12, 13, 11, 8999, 10, 999])
    # The last table ID is deliberately invalid and outside the live prefix.
    tids = _ids([0, 1, 1, 1, 0, 0, 1, 1, 99999])
    values, missing, hits = lookup_embedding_rows(
        keys, tids, (cache_map, cache_layout), overflow, (backing_map, backing_layout),
        _ids([device_n]), host_n, True,
    )
    defaults = torch.arange(8, device="cuda").view(2, 4).to(dtype)
    filled, no_mask, filled_hits = lookup_embedding_rows(
        keys, tids, (cache_map, cache_layout), overflow, (backing_map, backing_layout),
        _ids([device_n]), host_n, True, defaults,
    )
    assert no_mask is None
    assert torch.equal(filled_hits[:8], hits[:8])
    order = torch.argsort(tids[:8], stable=True)
    grouped = torch.cat((keys[order], keys[8:]))
    ranges = _ids([0, -5, 3, -7, 8])[::2]
    ranged, mask, ranged_hits = lookup_embedding_rows(
        grouped, None, (cache_map, cache_layout), overflow, (backing_map, backing_layout),
        _ids([device_n]), host_n, True, defaults, ranges,
    )
    assert mask is None
    assert torch.equal(ranged_hits[:8], hits[order])
    for j, i in enumerate(order.tolist()):
        width = 4 if missing[i] else [3, 4][tids[i].item()]
        assert torch.equal(ranged[j, :width], filled[i, :width])
    for i in range(8):
        tid = tids[i].item()
        if missing[i]:
            assert torch.equal(filled[i], defaults[tid])
        else:
            width = [3, 4][tid]
            assert torch.equal(filled[i, :width], values[i, :width])
    ck = cache.lookup_with_overflow(keys[:8], tids[:8], const)
    _, back_hits, back_rows = backing.lookup(keys[:8], tids[:8], const)
    assert torch.equal(hits[:8], ck[1])
    assert torch.equal(missing[:8], ~(ck[1] | back_hits))
    assert torch.equal(counts_before, cache._ref_counter)
    count, positions, _ = flagged_compact(missing, [], _ids([device_n]), host_num_valid=host_n)
    assert positions[:count.item()].tolist() == [4, 6]
    for i in range(8):
        t = tids[i].item()
        dim = [3, 4][t]
        if ck[1][i]:
            expected = cache_buffers[t][ck[2][i]]
        elif back_hits[i]:
            expected = backing_buffers[t][back_rows[i]]
        else:
            continue
        assert torch.equal(values[i, :dim], expected[:dim])


@pytest.mark.parametrize("main,overflow,erase", [
    (512, 0, 0), (1024, 0, 0), (1024, 37, 0), (1024, 37, 11),
])
def test_gated_probe_with_bucket_sizes(main, overflow, erase):
    live = 4101
    keys = torch.arange(1, live + 9, device="cuda", dtype=torch.int64)
    tids = torch.zeros_like(keys)
    cache = get_scored_table([1024], bucket_capacity=1024, enable_overflow=True)
    backing = get_scored_table([16384], bucket_capacity=128, use_rows=True)
    score = ScoreArg("timestamp", None, ScorePolicy.CONST)
    cache.insert(keys[:main], tids[:main], score)
    if overflow:
        # Pin every main slot so the extra keys land in overflow.
        cache._ref_counter[:main].fill_(1)
        cache.insert_and_evict_with_counter_and_overflow(
            keys[main:main + overflow], tids[main:main + overflow], score,
        )
    if erase:
        cache._ref_counter[:main].zero_()
        cache.erase(keys[:erase], tids[:erase])
    assert cache.bucket_sizes.tolist() == [main - erase]
    assert cache.overflow_bucket_sizes.tolist() == [overflow]

    backing.insert(keys[:live], tids[:live], score)
    values = torch.zeros((16384, 128), device="cuda")
    layout = (_ids([values.data_ptr()]), None, None, 128, 128, torch.float32)
    clock = (None, ScorePolicy.GLOBAL_TIMER)
    def run(sizes):
        return prepare_cache_lookup(
            keys, _ids([0, live]), *_maps(cache, backing), layout, clock, clock,
            ("constant", [0.0], None, None, 0.0, False, False),
            deferred_sources=torch.empty(0, device="cuda", dtype=torch.long),
            gated=True, cache_sizes=sizes,
        )
    initial_pins = cache._ref_counter.clone()
    reference = run(None)
    reference_pins = cache._ref_counter.clone()
    cache._ref_counter.copy_(initial_pins)
    result = run((cache.bucket_sizes, cache.overflow_bucket_sizes))
    expected_misses = (keys[:live] <= erase) | (keys[:live] > main + overflow)
    assert torch.equal(result[0][:live], expected_misses)
    assert torch.equal(result[1][:live], reference[1][:live])
    assert torch.equal(cache._ref_counter, reference_pins)
    assert int(result[3]) == int(expected_misses.sum())


def test_ranked_cache_misses_remain_reachable_in_partially_full_buckets():
    bucket_width = 1024
    arrivals_per_bucket = 96
    buckets = 1024
    capacity = buckets * bucket_width
    cache = get_scored_table([capacity], bucket_capacity=bucket_width, enable_overflow=True)
    backing = get_scored_table([bucket_width], bucket_capacity=bucket_width, use_rows=True)
    key_pool = torch.arange(1, 2 * capacity + 1, device="cuda")
    ordered, offsets, _ = cache.bucketize_keys(key_pool, torch.zeros_like(key_pool))
    assert offsets.diff().min() >= bucket_width + arrivals_per_bucket
    # Mix already-full buckets with buckets that fill during the batch and
    # buckets that must still have empty slots after the entire exchange.
    ids = torch.arange(buckets, device="cuda")
    occupied = _ids([1024, 948, 909, 880, 985, 976, 967, 1000])[ids % 8]
    cols = torch.arange(bucket_width, device="cuda")
    resident = ordered[(offsets[:-1, None] + cols)[cols < occupied[:, None]]]
    incoming = ordered[(offsets[:-1, None] + occupied[:, None] + cols[:arrivals_per_bucket]).T.flatten()]
    const = (None, ScorePolicy.CONST)
    score = ScoreArg("timestamp", *const)
    gen = torch.Generator(device="cuda").manual_seed(1729)
    resident = resident[torch.randperm(len(resident), device="cuda", generator=gen)]
    resident_slots = cache.insert(
        resident, torch.zeros_like(resident), ScoreArg("timestamp", None, ScorePolicy.GLOBAL_TIMER)
    )
    assert (resident_slots >= 0).all()
    cached = torch.zeros((capacity + cache.overflow_bucket_capacity_, 4), device="cuda")
    backed = torch.zeros((bucket_width, 4), device="cuda")

    def layout(rows):
        return _ids([rows.data_ptr()]), None, None, 4, 4, rows.dtype

    cache_map, back_map = _maps(cache, backing)
    mutation = (
        cache.bucket_sizes, cache.overflow_bucket_sizes, cache.score_fn_key_,
        backing.bucket_sizes, backing.row_counters_, backing.row_limits_, backing.score_fn_key_,
    )
    n = incoming.numel()
    # A placement warp visits different bucket occupancies on successive
    # grid-stride iterations. An eviction before a true vacancy may install
    # a key beyond the first hole where every later lookup stops.
    keys = incoming[torch.randperm(n, device="cuda", generator=gen)]
    tids = torch.zeros_like(keys)
    slots = torch.full_like(keys, -1)
    empty = keys[:0]
    exchange_cache_storage(
        cache_map, back_map, layout(cached), layout(backed), mutation,
        (None, ScorePolicy.GLOBAL_TIMER), const,
        (keys, tids, None, torch.arange(n, device="cuda"), _ids([n])),
        (empty, empty, empty, _ids([0])), torch.ones((n, 4), device="cuda"), slots,
        False, False,
    )
    assert torch.equal(cache.bucket_sizes, (occupied + arrivals_per_bucket).clamp_max(bucket_width).int())
    _, found, physical = cache.lookup_with_overflow(keys, tids, score)
    assert bool(found.all())
    assert torch.equal(physical, slots)
