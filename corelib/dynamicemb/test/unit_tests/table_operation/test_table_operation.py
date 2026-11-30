# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import random
from typing import List

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torchrec
from dynamicemb.key_ownership import murmur3_fmix64
from dynamicemb.scored_hashtable import ScoreArg, ScoreSpec, get_scored_table
from dynamicemb_extensions import (
    InsertResult,
    ScorePolicy,
    bucketize_keys,
    lookup_in_cache,
    table_insert_collect_evicted,
    table_lookup,
    table_partition,
)


@pytest.fixture
def current_device():
    assert torch.cuda.is_available()
    return torch.cuda.current_device()


def random_indices(batch, min_index, max_index):
    result = set({})
    while len(result) < batch:
        result.add(random.randint(min_index, max_index))
    return result


def generate_sparse_feature(
    feature_names: List[str],
    multi_hot_sizes: List[int],
    local_batch_size: int,
    unique_indices_list: List[set],
    use_dynamicembs: List[bool],
    num_embeddings: List[int],
):
    feature_num = len(feature_names)
    feature_batch = feature_num * local_batch_size

    indices = []
    lengths = []

    for i in range(feature_batch):
        f = i // local_batch_size
        cur_bag_size = random.randint(0, multi_hot_sizes[f])
        cur_bag = set({})
        while len(cur_bag) < cur_bag_size:
            if use_dynamicembs[f]:
                cur_bag.add(random.randint(0, (1 << 63) - 1))
            else:
                cur_bag.add(random.randint(0, num_embeddings[f] - 1))

        unique_indices_list[f].update(cur_bag)
        indices.extend(list(cur_bag))
        lengths.append(cur_bag_size)

    return torchrec.KeyedJaggedTensor(
        keys=feature_names,
        values=torch.tensor(indices, dtype=torch.int64).cuda(),
        lengths=torch.tensor(lengths, dtype=torch.int64).cuda(),
    )


score_step = 0


def get_scores(score_policy, keys):
    batch = keys.numel()
    device = keys.device

    global score_step

    score_step += 1

    if score_policy == ScorePolicy.ASSIGN:
        return torch.empty(batch, dtype=torch.uint64, device=device).fill_(score_step)
    elif score_policy == ScorePolicy.ACCUMULATE:
        return torch.ones(batch, dtype=torch.uint64, device=device)
    else:
        return torch.zeros(batch, dtype=torch.uint64, device=device)


@pytest.fixture(scope="session")
def backend_session():
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    yield
    # dist.barrier()
    dist.destroy_process_group()


@pytest.mark.parametrize("key_type", [torch.int64, torch.uint64])
@pytest.mark.parametrize("digest_type", [torch.uint8])
@pytest.mark.parametrize("score_type", [torch.uint64])
@pytest.mark.parametrize("bucket_capacity", [128, 1024])
@pytest.mark.parametrize("num_buckets", [1, 13, 1024])
def test_table_partition(
    key_type,
    digest_type,
    score_type,
    bucket_capacity,
    num_buckets,
):
    print("--------------------------------------------------------")
    assert torch.cuda.is_available()
    device = torch.cuda.current_device()

    dtypes = [key_type, digest_type, score_type]
    dtypes_byte = [dtype.itemsize for dtype in dtypes]
    storage = torch.empty(
        sum(dtypes_byte) * bucket_capacity * num_buckets,
        dtype=torch.uint8,
        device=device,
    )

    keys, digests, scores = table_partition(
        storage,
        dtypes,
        bucket_capacity,
        num_buckets,
    )

    # dtype
    assert keys.dtype == key_type
    assert digests.dtype == digest_type
    assert scores.dtype == score_type

    # size
    assert keys.size() == (num_buckets, bucket_capacity)
    assert digests.size() == (num_buckets, bucket_capacity)
    assert scores.size() == (num_buckets, bucket_capacity)

    # stride
    bucket_bytes = sum(dtypes_byte) * bucket_capacity
    assert keys.stride() == (bucket_bytes // key_type.itemsize, 1)
    assert digests.stride() == (bucket_bytes // digest_type.itemsize, 1)
    assert scores.stride() == (bucket_bytes // score_type.itemsize, 1)

    # no overlap
    ascend_keys = (
        torch.arange(0, num_buckets * bucket_capacity, dtype=torch.int64, device=device)
        .view(num_buckets, bucket_capacity)
        .to(key_type)
    )
    zero_digests = torch.zeros(
        num_buckets * bucket_capacity, dtype=digest_type, device=device
    ).view(num_buckets, bucket_capacity)
    descend_scores = (
        torch.arange(
            num_buckets * bucket_capacity - 1, -1, -1, dtype=torch.int64, device=device
        )
        .view(num_buckets, bucket_capacity)
        .to(score_type)
    )
    keys[:] = ascend_keys
    digests[:] = zero_digests
    scores[:] = descend_scores
    assert torch.equal(keys, ascend_keys)
    assert torch.equal(digests, zero_digests)
    assert torch.equal(scores, descend_scores)

    table = get_scored_table(
        capacity=[num_buckets * bucket_capacity - 1],  # corner case
        bucket_capacity=bucket_capacity - 1,  # corner case
        key_type=key_type,
        score_specs=[ScoreSpec(name="score1", policy=ScorePolicy.CONST)],
    )

    assert table.capacity() == num_buckets * bucket_capacity
    assert table.key_type == key_type
    assert len(table.score_specs) == 1

    print(
        "Table partition passed: table capacity and bucket capacity rounded as expected."
    )
    print("Table partition passed: sizes, strides and dtype all matched.")
    print(
        "Table partition passed: there was no overlap across keys, digests and scores in memory address."
    )


@pytest.mark.parametrize("key_type", [torch.int64, torch.uint64])
@pytest.mark.parametrize("bucket_capacity", [128, 1024])
@pytest.mark.parametrize("batch_size", [1, 32, 128, 1024])
@pytest.mark.parametrize(
    "capacity_multipliers",
    [
        pytest.param([1], id="1table"),
        pytest.param([1, 2], id="2tables"),
        pytest.param([2, 0, 3], id="3tables-with-zero"),
        pytest.param([1, 2, 3, 4], id="4tables"),
    ],
)
def test_bucketize_keys(
    key_type,
    bucket_capacity,
    batch_size,
    capacity_multipliers,
):
    assert torch.cuda.is_available()
    device = torch.cuda.current_device()

    num_tables = len(capacity_multipliers)
    num_buckets_per_table = [m * 13 for m in capacity_multipliers]
    table_bucket_offsets = torch.tensor(
        [0] + [sum(num_buckets_per_table[: i + 1]) for i in range(num_tables)],
        dtype=torch.int64,
        device=device,
    )
    num_buckets = sum(num_buckets_per_table)
    keys = torch.randint(
        1, batch_size * 10, (batch_size,), device=device, dtype=torch.int64
    ).to(key_type)
    table_ids = torch.randint(
        num_tables, (batch_size,), dtype=torch.int64, device=device
    )

    bkt_keys, offsets, inverse = bucketize_keys(
        keys, table_ids, table_bucket_offsets, num_buckets, bucket_capacity
    )

    assert bkt_keys.numel() == batch_size
    assert inverse.numel() == batch_size

    # inverse should be a valid permutation: bkt_keys == keys[inverse]
    assert torch.equal(bkt_keys.to(torch.int64), keys.to(torch.int64)[inverse])

    # offsets should be monotonically non-decreasing
    assert (offsets[1:] >= offsets[:-1]).all()

    # The last offset value should equal the batch size
    assert offsets[-1].item() == batch_size

    # offsets defines contiguous segments; verify segment sizes are positive
    num_active_buckets = offsets.numel() - 1
    for b in range(num_active_buckets):
        start = offsets[b].item()
        end = offsets[b + 1].item()
        assert end > start, f"Active bucket {b} has empty segment [{start}, {end})"

    # Randomly permute input and verify the sorted output is identical
    perm = torch.randperm(batch_size, device=device)
    perm_keys = keys.to(torch.int64)[perm].to(key_type)
    perm_table_ids = table_ids[perm]

    bkt_keys2, offsets2, inverse2 = bucketize_keys(
        perm_keys, perm_table_ids, table_bucket_offsets, num_buckets, bucket_capacity
    )

    # The sorted keys and offsets should be the same regardless of input order
    assert torch.equal(bkt_keys.to(torch.int64), bkt_keys2.to(torch.int64))
    assert torch.equal(offsets, offsets2)

    # inverse2 should map from sorted positions back into the permuted input
    assert torch.equal(bkt_keys2.to(torch.int64), perm_keys.to(torch.int64)[inverse2])


@pytest.mark.parametrize("key_type", [torch.int64, torch.uint64])
@pytest.mark.parametrize("bucket_capacity", [128, 1024])
@pytest.mark.parametrize("num_buckets", [13, 512])
@pytest.mark.parametrize("batch_size", [1, 32, 128])
@pytest.mark.parametrize(
    "score_policy",
    [ScorePolicy.ASSIGN, ScorePolicy.ACCUMULATE, ScorePolicy.GLOBAL_TIMER],
)
@pytest.mark.parametrize(
    "capacity_multipliers",
    [
        pytest.param([1], id="1table"),
        pytest.param([1, 2], id="2tables"),
        pytest.param([1, 2, 3, 4], id="4tables"),
        pytest.param([2, 0], id="2tables-zero-last"),
        pytest.param([0, 3], id="2tables-zero-first"),
        pytest.param([2, 0, 3, 0], id="4tables-mixed"),
    ],
)
def test_table_basic(
    key_type,
    num_buckets,
    bucket_capacity,
    batch_size,
    score_policy,
    capacity_multipliers,
):
    print("--------------------------------------------------------")
    assert torch.cuda.is_available()
    device = torch.cuda.current_device()

    num_tables = len(capacity_multipliers)
    capacity = [m * num_buckets * bucket_capacity for m in capacity_multipliers]

    table = get_scored_table(
        capacity=capacity,
        bucket_capacity=bucket_capacity,
        key_type=key_type,
        score_specs=[ScoreSpec(name="score1", policy=score_policy)],
    )

    # Verify construction metadata
    assert table.num_tables_ == num_tables
    for t in range(num_tables):
        if capacity_multipliers[t] == 0:
            assert table.capacity(table_id=t) == 0

    keys_per_table = batch_size // num_tables
    if keys_per_table > 0 and num_tables > 1:
        base_keys = torch.randperm(keys_per_table, device=device, dtype=torch.int64)
        keys = base_keys.repeat(num_tables)
        table_ids = torch.arange(
            num_tables, device=device, dtype=torch.int64
        ).repeat_interleave(keys_per_table)
        perm = torch.randperm(keys.numel(), device=device)
        keys = keys[perm].to(key_type)
        table_ids = table_ids[perm]
    else:
        keys = torch.randperm(batch_size, device=device, dtype=torch.int64).to(key_type)
        table_ids = torch.randint(
            num_tables, (batch_size,), dtype=torch.int64, device=device
        )

    score_arg = ScoreArg(name="score1", value=get_scores(score_policy, keys))
    score_copy_0 = score_arg.value.clone()
    insert_results = torch.empty(batch_size, dtype=table.result_type, device=device)

    indices = table.insert(
        keys, table_ids, score_arg, insert_results
    )

    assert (
        (insert_results == InsertResult.INSERT.value)
        | (insert_results == InsertResult.ILLEGAL.value)
    ).all()

    valid_mask = insert_results != InsertResult.ILLEGAL.value
    has_zero_capacity = any(m == 0 for m in capacity_multipliers)
    if not has_zero_capacity:
        assert valid_mask.sum().item() == batch_size

    # Re-insert same keys with same table_ids
    score_arg_reinsert = ScoreArg(name="score1", value=get_scores(score_policy, keys))
    score_copy_1 = score_arg_reinsert.value.clone()
    insert_results = torch.zeros(batch_size, dtype=table.result_type, device=device)

    scores_reinsert = torch.empty(keys.numel(), dtype=torch.int64, device=keys.device)
    indices_reinsert = table.insert(
        keys, table_ids, score_arg_reinsert, insert_results, score_out=scores_reinsert,
    )

    assert (
        (insert_results == InsertResult.ASSIGN.value)
        | (insert_results == InsertResult.ILLEGAL.value)
    ).all()
    assert torch.equal(indices[valid_mask], indices_reinsert[valid_mask])

    score_arg_lookup = ScoreArg(
        name="score1",
        value=get_scores(score_policy, keys),
        policy=ScorePolicy.CONST,
    )
    score_out, founds, indices_lookup = table.lookup(
        keys, table_ids, score_arg_lookup
    )

    assert founds[valid_mask].all()
    if (~valid_mask).any():
        assert not founds[~valid_mask].any()
    assert torch.equal(indices_lookup[valid_mask], indices[valid_mask])

    if table.score_specs[0].policy == ScorePolicy.ASSIGN:
        assert torch.equal(
            score_out[valid_mask],
            score_arg_reinsert.value.to(torch.int64)[valid_mask],
        )
    elif table.score_specs[0].policy == ScorePolicy.ACCUMULATE:
        assert torch.equal(
            score_out[valid_mask],
            (
                score_copy_0.to(torch.int64)[valid_mask]
                + score_copy_1.to(torch.int64)[valid_mask]
            ),
        )
    else:
        assert torch.equal(score_out[valid_mask], scores_reinsert[valid_mask])
        assert (
            score_arg.value.to(torch.int64)[valid_mask] < scores_reinsert[valid_mask]
        ).all()

    # Verify cross-table isolation: same key in different tables is found independently.
    # With local indices, the same key in different tables may map to the same
    # local index, so we only check that lookup in the wrong table still finds
    # the key (it was inserted into every table).
    if num_tables > 1 and valid_mask.any():
        wrong_table_ids = (table_ids + 1) % num_tables
        _, wrong_founds, wrong_indices = table.lookup(
            keys, wrong_table_ids, score_arg_lookup,
        )
        both_valid = valid_mask & wrong_founds
        if both_valid.any():
            assert (
                wrong_indices[both_valid] >= 0
            ).all(), "Cross-table lookup should return valid local indices"

    table.erase(keys, table_ids)
    _, founds, _ = table.lookup(keys, table_ids, score_arg_lookup)
    assert not founds.any()

    num_valid = valid_mask.sum().item()
    max_num_reclaim = num_valid
    accum_num_reclaim = 0

    print(
        "Basic table operation(insert, lookup, erase) passed during the filling stage."
    )
    torch.cuda.synchronize()

    offset = 0
    max_step = 20
    fill_batch = max(bucket_capacity, table.capacity() // (max_step // 2) + 1)
    step = 1
    while table.size() < table.capacity() and step < max_step:
        keys = torch.randperm(fill_batch, device=device, dtype=torch.int64) + offset
        keys = keys.to(key_type)
        tid = torch.randint(
            num_tables, (keys.numel(),), dtype=torch.int64, device=device
        )

        score_arg = ScoreArg(name="score1", value=get_scores(score_policy, keys))

        insert_results = torch.empty(
            keys.numel(), dtype=table.result_type, device=device
        ).fill_(InsertResult.INIT.value)

        indices = table.insert(
            keys, tid, score_arg, insert_results
        )

        num_inserted = (insert_results == InsertResult.INSERT.value).sum()
        num_reclaimed = (insert_results == InsertResult.RECLAIM.value).sum()
        num_eviction = (insert_results == InsertResult.EVICT.value).sum()
        num_assign = (insert_results == InsertResult.ASSIGN.value).sum()
        num_illegal = (insert_results == InsertResult.ILLEGAL.value).sum()

        assert (
            keys.numel() == num_inserted + num_reclaimed + num_eviction + num_illegal
        ), (
            f"keys.numel() = {keys.numel()}, num_inserted = {num_inserted}, "
            f"num_reclaimed = {num_reclaimed}, num_eviction = {num_eviction}, "
            f"num_illegal = {num_illegal}"
        )
        assert num_assign == 0, f"num_assign = {num_assign}"

        accum_num_reclaim += num_reclaimed

        print(
            f"Table insert passed when load factor({table.load_factor():.3f}) with: "
            f"insert({num_inserted}), reclaim({num_reclaimed}), evict({num_eviction}), "
            f"illegal({num_illegal})"
        )

        offset += fill_batch
        step += 1

    if table.size() == table.capacity():
        # Reclaim count check only valid for single-table (with multi-table,
        # random table_ids mean fill keys may not land in the same table as
        # the erased slots)
        if num_tables == 1:
            assert (
                accum_num_reclaim == max_num_reclaim
            ), f"Occupied({accum_num_reclaim}/{max_num_reclaim}) reclaimed slots when table is full."

        keys = torch.randperm(batch_size, device=device, dtype=torch.int64) + offset
        keys = keys.to(key_type)
        tid = torch.randint(
            num_tables, (keys.numel(),), dtype=torch.int64, device=device
        )

        score_arg = ScoreArg(name="score1", value=get_scores(score_policy, keys))

        insert_results = torch.empty(
            batch_size, dtype=table.result_type, device=device
        ).fill_(InsertResult.INIT.value)

        indices = table.insert(
            keys, tid, score_arg, insert_results
        )

        assert (
            (insert_results == InsertResult.EVICT.value)
            | (insert_results == InsertResult.ILLEGAL.value)
        ).all()

        table.erase(keys, tid)
        _, founds, _ = table.lookup(keys, tid, score_arg)
        assert not founds.any()

        insert_results2 = torch.empty(
            batch_size, dtype=table.result_type, device=device
        ).fill_(InsertResult.INIT.value)
        indices_reinsert = table.insert(
            keys, tid, score_arg, insert_results2
        )

        assert (
            (insert_results2 == InsertResult.RECLAIM.value)
            | (insert_results2 == InsertResult.ILLEGAL.value)
        ).all()

        reclaim_mask = insert_results2 == InsertResult.RECLAIM.value
        assert torch.equal(
            torch.sort(indices[reclaim_mask]).values,
            torch.sort(indices_reinsert[reclaim_mask]).values,
        )

        print("Table operation(insert, erase, lookup) passed when table is full.")


@pytest.mark.parametrize("key_type", [torch.int64])
@pytest.mark.parametrize("bucket_capacity", [128, 1024])
@pytest.mark.parametrize("num_buckets", [8192])
@pytest.mark.parametrize("batch_size", [65536, 1048576])
@pytest.mark.parametrize(
    "score_policy",
    [ScorePolicy.ASSIGN, ScorePolicy.ACCUMULATE, ScorePolicy.GLOBAL_TIMER],
)
@pytest.mark.parametrize(
    "capacity_multipliers",
    [
        pytest.param([1], id="1table"),
        pytest.param([1, 2], id="2tables"),
        pytest.param([1, 2, 3, 4], id="4tables"),
        pytest.param([2, 0], id="2tables-zero-last"),
        pytest.param([0, 3], id="2tables-zero-first"),
        pytest.param([2, 0, 3, 0], id="4tables-mixed"),
    ],
)
def test_table_evict(
    key_type,
    num_buckets,
    bucket_capacity,
    batch_size,
    score_policy,
    capacity_multipliers,
):
    print("--------------------------------------------------------")
    assert torch.cuda.is_available()
    device = torch.cuda.current_device()

    num_tables = len(capacity_multipliers)
    capacity = [m * num_buckets * bucket_capacity for m in capacity_multipliers]

    table = get_scored_table(
        capacity=capacity,
        bucket_capacity=bucket_capacity,
        key_type=key_type,
        score_specs=[ScoreSpec(name="score1", policy=score_policy)],
    )

    score_arg = ScoreArg(name="score1")
    score_arg_lookup = ScoreArg(
        name="score1",
        policy=ScorePolicy.CONST,
    )

    offset = 0

    while table.size() < table.capacity():
        keys = torch.randperm(batch_size, device=device, dtype=torch.int64) + offset
        offset += batch_size
        keys = keys.to(key_type)
        table_ids = torch.randint(
            num_tables, (batch_size,), dtype=torch.int64, device=device
        )

        score_arg.value = get_scores(score_policy, keys)
        score_arg_lookup.value = torch.zeros(
            batch_size, dtype=torch.uint64, device=device
        )

        insert_results = torch.empty(
            batch_size, dtype=table.result_type, device=device
        ).fill_(InsertResult.INIT.value)

        insert_scores_out = torch.empty(
            keys.numel(), dtype=torch.int64, device=keys.device
        )
        (
            indices,
            num_evicted,
            evicted_keys,
            evicted_indices,
            evicted_scores,
            evicted_table_ids,
        ) = table.insert_and_evict(
            keys, table_ids, score_arg, insert_results, score_out=insert_scores_out,
        )

        score_out, founds, indices_lookup = table.lookup(
            keys, table_ids, score_arg_lookup,
        )

        num_existed = founds.sum()

        num_inserted = (insert_results == InsertResult.INSERT.value).sum()
        num_reclaim = (insert_results == InsertResult.RECLAIM.value).sum()
        num_assign = (insert_results == InsertResult.ASSIGN.value).sum()
        num_inserted_by_eviction = (insert_results == InsertResult.EVICT.value).sum()
        num_insert_failed = (insert_results == InsertResult.BUSY.value).sum()
        num_illegal = (insert_results == InsertResult.ILLEGAL.value).sum()

        assert (
            num_reclaim == 0
        ), f"There is no erase operation, but got {num_reclaim} reclaimed slots when insert."
        assert (
            num_assign == 0
        ), f"There is no duplicated keys, but got {num_assign} duplicated keys when insert."

        assert (
            batch_size
            == num_inserted + num_inserted_by_eviction + num_insert_failed + num_illegal
        )
        assert num_existed == num_inserted + num_inserted_by_eviction
        assert int(num_evicted) == num_inserted_by_eviction + num_insert_failed

        assert torch.equal(indices[founds], indices_lookup[founds])

        if table.score_specs[0].policy == ScorePolicy.ASSIGN:
            assert torch.equal(
                score_out[founds],
                insert_scores_out[founds],
            )
            global score_step
            assert (score_out[founds] == score_step).all()
        elif table.score_specs[0].policy == ScorePolicy.ACCUMULATE:
            assert (score_out[founds] == 1).all()
        else:
            assert torch.equal(
                score_out[founds],
                insert_scores_out[founds],
            )

        print(
            f"Table insert_and_evict passed when load factor:({table.load_factor():.3f}) with: "
            f"insert({num_inserted}), evict({num_inserted_by_eviction}), "
            f"failed({num_insert_failed}), illegal({num_illegal})"
        )


@pytest.mark.parametrize("key_type", [torch.int64])
@pytest.mark.parametrize(
    "table_config",
    [
        pytest.param(
            {"num_buckets": [1], "bucket_capacity": 128},
            id="1table_1bkt_cap128",
        ),
        pytest.param(
            {"num_buckets": [1, 3], "bucket_capacity": 128},
            id="2tables_asym_cap128",
        ),
        pytest.param(
            {"num_buckets": [1, 2, 4], "bucket_capacity": 64},
            id="3tables_mixed_cap64",
        ),
    ],
)
def test_overflow_with_counter(key_type, table_config):
    """Unified test: construction, fill, counter lock, overflow insertion,
    lookup, counter release, eviction, and reset."""
    assert torch.cuda.is_available()
    device = torch.cuda.current_device()

    num_buckets_list = table_config["num_buckets"]
    bucket_capacity = table_config["bucket_capacity"]
    num_tables = len(num_buckets_list)
    capacity = [nb * bucket_capacity for nb in num_buckets_list]
    total_main_cap = sum(capacity)
    ovf_cap_per_table = 3 * bucket_capacity
    num_rounds = 10

    # ------------------------------------------------------------------
    # Phase 1: Construction verification
    # ------------------------------------------------------------------
    table = get_scored_table(
        capacity=capacity,
        bucket_capacity=bucket_capacity,
        key_type=key_type,
        score_specs=[ScoreSpec(name="score1", policy=ScorePolicy.ASSIGN)],
        enable_overflow=True,
    )

    assert table.enable_overflow_ is True
    assert table.overflow_bucket_capacity_ == ovf_cap_per_table

    expected_total = total_main_cap + ovf_cap_per_table * num_tables
    assert table.capacity() == expected_total
    assert table._ref_counter is not None
    assert table._ref_counter.numel() == expected_total
    assert (table._ref_counter == 0).all()

    for t in range(num_tables):
        assert table.main_capacity(table_id=t) == capacity[t]
        assert table.capacity(table_id=t) == capacity[t] + ovf_cap_per_table

    print(f"Phase 1 passed: {num_tables} tables, bucket_capacity={bucket_capacity}")

    # ------------------------------------------------------------------
    # Phase 2: Fill main table using counter + insert (no overflow)
    # ------------------------------------------------------------------
    key_offset = 1
    fill_keys_list = []
    fill_tids_list = []
    fill_indices_list = []

    batch_per_table = total_main_cap
    max_iters = 100

    for _iter in range(max_iters):
        all_full = all(table.size(table_id=t) == capacity[t] for t in range(num_tables))
        if all_full:
            break

        iter_keys, iter_tids = [], []
        for t in range(num_tables):
            k = torch.arange(
                key_offset,
                key_offset + batch_per_table,
                device=device,
                dtype=torch.int64,
            ).to(key_type)
            iter_keys.append(k)
            iter_tids.append(
                torch.full((batch_per_table,), t, dtype=torch.int64, device=device)
            )
            key_offset += batch_per_table

        batch_keys = torch.cat(iter_keys)
        batch_tids = torch.cat(iter_tids)
        batch_n = batch_keys.numel()
        batch_scores = ScoreArg(
            name="score1",
            value=torch.full((batch_n,), 100, dtype=torch.uint64, device=device),
        )
        batch_results = torch.empty(batch_n, dtype=table.result_type, device=device)

        indices = table.insert(
            batch_keys,
            batch_tids,
            batch_scores,
            batch_results,
        )

        success_mask = (
            (batch_results == InsertResult.INSERT.value)
            | (batch_results == InsertResult.RECLAIM.value)
            | (batch_results == InsertResult.ASSIGN.value)
        )

        if not success_mask.any():
            break

        succ_indices = indices[success_mask]
        succ_tids = batch_tids[success_mask]
        table.increment_counter(succ_indices, succ_tids)
        fill_keys_list.append(batch_keys[success_mask])
        fill_tids_list.append(batch_tids[success_mask])
        fill_indices_list.append(succ_indices)

    for t in range(num_tables):
        assert (
            table.size(table_id=t) == capacity[t]
        ), f"Table {t}: expected size {capacity[t]}, got {table.size(table_id=t)}"

    fill_keys = torch.cat(fill_keys_list)
    fill_tids = torch.cat(fill_tids_list)
    fill_indices = torch.cat(fill_indices_list)

    per_table_main_caps = torch.tensor(capacity, dtype=torch.int64, device=device)

    print(f"Phase 2 passed: {fill_keys.numel()}/{total_main_cap} keys in main")

    # ------------------------------------------------------------------
    # Phase 3: Verify counters on filled slots (already locked in Phase 2)
    # ------------------------------------------------------------------
    # fill_indices are per-table; _ref_counter is flat (table0 slots, table1, ...)
    flat_indices = (
        table.table_bucket_offsets_[fill_tids] * table.bucket_capacity_ + fill_indices
    )
    counter_cpu = table._ref_counter.cpu()
    for flat in flat_indices.cpu().tolist():
        assert (
            counter_cpu[flat].item() >= 1
        ), f"Counter at flat slot {flat} should be >= 1 after increment"

    print("Phase 3 passed: all filled slots locked")

    def to_counter_indices(indices, tids):
        per_key_main = per_table_main_caps[tids]
        is_ovf = indices >= per_key_main
        return torch.where(
            is_ovf,
            total_main_cap + (indices - per_key_main),
            indices,
        )

    # ------------------------------------------------------------------
    # Phase 4: Iterative overflow insertion (10 rounds)
    # ------------------------------------------------------------------
    ovf_keys_per_table = ovf_cap_per_table
    batch_per_table = ovf_keys_per_table // num_rounds

    ovf_key_pools = []
    for t in range(num_tables):
        k = torch.arange(
            key_offset,
            key_offset + ovf_keys_per_table,
            device=device,
            dtype=torch.int64,
        ).to(key_type)
        ovf_key_pools.append(k)
        key_offset += ovf_keys_per_table

    all_ovf_indices = []
    all_ovf_keys = []
    all_ovf_tids = []
    all_ovf_results = []

    for r in range(num_rounds):
        round_keys_list = []
        round_tids_list = []
        for t in range(num_tables):
            start = r * batch_per_table
            end = start + batch_per_table
            round_keys_list.append(ovf_key_pools[t][start:end])
            round_tids_list.append(
                torch.full((batch_per_table,), t, dtype=torch.int64, device=device)
            )
        round_keys = torch.cat(round_keys_list)
        round_tids = torch.cat(round_tids_list)
        round_batch = round_keys.numel()

        round_scores = ScoreArg(
            name="score1",
            value=torch.full((round_batch,), 1, dtype=torch.uint64, device=device),
        )
        round_results = torch.empty(round_batch, dtype=table.result_type, device=device)

        round_indices, _, *_ = table.insert_and_evict_with_counter_and_overflow(
            round_keys,
            round_tids,
            round_scores,
            round_results,
        )

        success_mask = (
            (round_results == InsertResult.INSERT.value)
            | (round_results == InsertResult.EVICT.value)
            | (round_results == InsertResult.ASSIGN.value)
        )

        per_key_main = per_table_main_caps[round_tids]
        ovf_mask = round_indices >= per_key_main

        successful_indices = round_indices[success_mask]
        successful_tids = round_tids[success_mask]
        if successful_indices.numel() > 0:
            table.increment_counter(
                successful_indices,
                successful_tids,
            )

        all_ovf_indices.append(round_indices)
        all_ovf_keys.append(round_keys)
        all_ovf_tids.append(round_tids)
        all_ovf_results.append(round_results)

        round_ovf_count = ovf_mask[success_mask].sum().item()
        print(
            f"  Round {r}: {success_mask.sum().item()}/{round_batch} succeeded, "
            f"{round_ovf_count} in overflow"
        )

    print("Phase 4 passed: iterative overflow insertion complete")

    # ------------------------------------------------------------------
    # Phase 5: Lookup all inserted keys
    # ------------------------------------------------------------------
    all_ovf_keys_cat = torch.cat(all_ovf_keys)
    all_ovf_tids_cat = torch.cat(all_ovf_tids)
    all_ovf_results_cat = torch.cat(all_ovf_results)
    all_ovf_indices_cat = torch.cat(all_ovf_indices)
    ovf_success_mask = (
        (all_ovf_results_cat == InsertResult.INSERT.value)
        | (all_ovf_results_cat == InsertResult.EVICT.value)
        | (all_ovf_results_cat == InsertResult.ASSIGN.value)
    )

    per_key_main_p4 = per_table_main_caps[all_ovf_tids_cat]
    p4_in_ovf = (
        all_ovf_indices_cat[ovf_success_mask] >= per_key_main_p4[ovf_success_mask]
    )
    assert p4_in_ovf.any(), "At least some Phase 4 keys should land in overflow"

    lookup_score = ScoreArg(
        name="score1",
        value=torch.zeros(total_main_cap, dtype=torch.uint64, device=device),
        policy=ScorePolicy.CONST,
    )
    _, fill_founds, fill_lookup_indices = table.lookup_with_overflow(
        fill_keys,
        fill_tids,
        lookup_score,
    )
    assert fill_founds.all(), "All fill keys should still be found"
    assert torch.equal(
        fill_indices, fill_lookup_indices
    ), "Fill lookup indices should match original insert indices"

    ovf_success_keys = all_ovf_keys_cat[ovf_success_mask]
    ovf_success_tids = all_ovf_tids_cat[ovf_success_mask]
    ovf_success_indices = all_ovf_indices_cat[ovf_success_mask]

    if ovf_success_keys.numel() > 0:
        ovf_lookup_score = ScoreArg(
            name="score1",
            value=torch.zeros(
                ovf_success_keys.numel(), dtype=torch.uint64, device=device
            ),
            policy=ScorePolicy.CONST,
        )
        _, ovf_founds, ovf_lookup_indices = table.lookup_with_overflow(
            ovf_success_keys,
            ovf_success_tids,
            ovf_lookup_score,
        )
        assert (
            ovf_founds.all()
        ), "All successfully inserted overflow keys should be found"
        assert torch.equal(ovf_success_indices, ovf_lookup_indices)

    ghost_keys = torch.arange(
        key_offset, key_offset + 50, device=device, dtype=torch.int64
    ).to(key_type)
    ghost_tids = torch.zeros(50, dtype=torch.int64, device=device)
    ghost_score = ScoreArg(
        name="score1",
        value=torch.zeros(50, dtype=torch.uint64, device=device),
        policy=ScorePolicy.CONST,
    )
    _, ghost_founds, _ = table.lookup_with_overflow(
        ghost_keys,
        ghost_tids,
        ghost_score,
    )
    assert not ghost_founds.any(), "Never-inserted keys should not be found"

    print("Phase 5 passed: all lookups verified")

    # ------------------------------------------------------------------
    # Phase 6: Decrement counters + verify eviction is possible
    # ------------------------------------------------------------------
    table.decrement_counter(fill_indices, fill_tids)

    ovf_success_indices_list = []
    ovf_success_tids_list = []
    for r_idx, r_tids, r_results in zip(all_ovf_indices, all_ovf_tids, all_ovf_results):
        r_success = (
            (r_results == InsertResult.INSERT.value)
            | (r_results == InsertResult.EVICT.value)
            | (r_results == InsertResult.ASSIGN.value)
        )
        if r_success.any():
            ovf_success_indices_list.append(r_idx[r_success])
            ovf_success_tids_list.append(r_tids[r_success])
    if ovf_success_indices_list:
        held_slots = torch.cat(ovf_success_indices_list)
        table.decrement_counter(
            held_slots,
            torch.cat(ovf_success_tids_list),
        )

    assert (
        table._ref_counter == 0
    ).all(), "All counters should be 0 after decrementing"

    evict_batch = min(32, total_main_cap)
    evict_keys = torch.arange(
        key_offset, key_offset + evict_batch, device=device, dtype=torch.int64
    ).to(key_type)
    key_offset += evict_batch
    evict_tids = torch.zeros(evict_batch, dtype=torch.int64, device=device)
    evict_scores = ScoreArg(
        name="score1",
        value=torch.full((evict_batch,), 200, dtype=torch.uint64, device=device),
    )
    evict_results = torch.empty(evict_batch, dtype=table.result_type, device=device)
    _, num_evicted, evicted_keys, *_ = table.insert_and_evict_with_counter_and_overflow(
        evict_keys,
        evict_tids,
        evict_scores,
        evict_results,
    )

    has_evict = (evict_results == InsertResult.EVICT.value).any().item()
    print(f"Phase 6: evictions={int(num_evicted)}, " f"has_evict_result={has_evict}")
    assert (
        int(num_evicted) > 0 or has_evict
    ), "With counters at 0 and higher scores, some eviction should occur"

    print("Phase 6 passed: counter release and eviction verified")

    # ------------------------------------------------------------------
    # Phase 7: Reset
    # ------------------------------------------------------------------
    table.reset()
    for t in range(num_tables):
        assert table.size(table_id=t) == 0, f"Table {t} should have size 0 after reset"
    assert (table._ref_counter == 0).all(), "Counters should be 0 after reset"
    assert (
        table.overflow_bucket_sizes == 0
    ).all(), "Overflow bucket sizes should be 0 after reset"

    print("Phase 7 passed: reset verified")
    print("test_overflow_with_counter PASSED")


@pytest.mark.parametrize("key_type", [torch.int64, torch.uint64])
@pytest.mark.parametrize(
    "score_name, score_policy",
    [
        ("score1", ScorePolicy.ASSIGN),
        ("score1", ScorePolicy.GLOBAL_TIMER),
        ("score1", ScorePolicy.ACCUMULATE),
        # Two score words: victims are picked by ``reduce_ranked``, not ``reduce``.
        ("frequency", ScorePolicy.LRU_LFU),
    ],
)
def test_table_without_ref_counter(key_type, score_name, score_policy):
    """A table built with ``use_ref_counter=False`` keeps no counter, evicts like
    any other (the evict kernels must not read a counter that is not there), and
    refuses to pin a slot."""
    assert torch.cuda.is_available()
    device = torch.cuda.current_device()

    bucket_capacity, num_buckets, num_tables = 128, 16, 2
    capacity = [num_buckets * bucket_capacity] * num_tables
    table = get_scored_table(
        capacity=capacity,
        bucket_capacity=bucket_capacity,
        key_type=key_type,
        score_specs=[ScoreSpec(name=score_name, policy=score_policy)],
        use_ref_counter=False,
    )
    assert table.use_ref_counter_ is False
    assert table._ref_counter is None

    slots = torch.arange(4, dtype=torch.int64, device=device)
    tids = torch.zeros(4, dtype=torch.int64, device=device)
    with pytest.raises(RuntimeError, match="use_ref_counter=False"):
        table.increment_counter(slots, tids)
    with pytest.raises(RuntimeError, match="use_ref_counter=False"):
        table.decrement_counter(slots, tids)

    # Keep inserting new keys. Once every bucket is full each insert has to evict
    # a resident key, and with no counter nothing is pinned, so any key can go.
    batch, offset = 4096, 0
    score_arg = ScoreArg(name=score_name, policy=score_policy)
    sizes = []
    max_rounds = 4 * sum(capacity) // batch + 4
    for _ in range(max_rounds):
        keys = (torch.randperm(batch, device=device, dtype=torch.int64) + offset).to(
            key_type
        )
        offset += batch
        table_ids = torch.randint(
            num_tables, (batch,), dtype=torch.int64, device=device
        )
        score_arg.value = torch.full((batch,), 7, dtype=torch.uint64, device=device)
        insert_results = torch.empty(
            batch, dtype=table.result_type, device=device
        ).fill_(InsertResult.INIT.value)
        (_, num_evicted, *_rest) = table.insert_and_evict(
            keys, table_ids, score_arg, insert_results,
        )
        evicted = (insert_results == InsertResult.EVICT.value).sum()
        failed = (insert_results == InsertResult.BUSY.value).sum()
        assert int(num_evicted) == int(evicted + failed)
        assert table.size() <= table.capacity()
        sizes.append(table.size())
        # Full: the size stopped growing for two rounds, and evictions happened.
        if len(sizes) >= 3 and sizes[-1] == sizes[-2] == sizes[-3] and int(evicted) > 0:
            break
    else:
        pytest.fail(f"the table never filled up: sizes {sizes[-4:]}")

    table.reset()
    assert table.size() == 0
    assert table._ref_counter is None


# Table ops with a device count: ``num_valid``, a one-element int64 device tensor, says
# how many leading entries of the per-key arrays are live; the rest is garbage that no
# kernel reads or writes. The reference for n is the same call on the exact slice [:n].

CAP = 64
COUNTS = [0, 1, CAP // 2, CAP - 1, CAP]
BIG = 1 << 22  # more entries than a capped grid has threads: the kernels must stride
ASSIGN, CONST, LRU_LFU = ScorePolicy.ASSIGN, ScorePolicy.CONST, ScorePolicy.LRU_LFU
INSERT, EVICT = InsertResult.INSERT.value, InsertResult.EVICT.value
UNSET, UNSET_SCORE = 255, -(1 << 62)  # what the caller's output buffers start with

COUNT = pytest.mark.parametrize("n", COUNTS)
FEW = pytest.mark.parametrize("n", [0, CAP // 2, CAP])  # none, some, all
BIG_COUNTS = pytest.mark.parametrize("n", [1, BIG // 2 + 1, BIG])
ROWS = pytest.mark.parametrize("use_rows", [False, True], ids=["slots", "rows"])


def _nv(n):
    """The count as a view into a longer tensor, as ``table_offsets[T:T + 1]`` is."""
    return torch.tensor([-7, n, -7], dtype=torch.int64, device="cuda")[1:2]


@pytest.mark.parametrize("dtype", [torch.int64, torch.uint64])
@pytest.mark.parametrize("width", [128, 1024])
@pytest.mark.parametrize("offset", [0, 8])
def test_insert_probe_raw_bucket_alignment(dtype, width, offset):
    table = get_scored_table([width], bucket_capacity=width, key_type=dtype)
    # Put every key's home in the final digest block so a second probe wraps.
    candidates = np.arange(8192, dtype=np.uint64)
    if dtype == torch.uint64:
        candidates += np.uint64(1 << 63)
    homes = murmur3_fmix64(candidates) % np.uint64(width)
    keys = torch.from_numpy(candidates[homes >= width - 16][:21]).cuda().view(dtype)
    tids = torch.zeros(keys.numel(), dtype=torch.int64, device=keys.device)
    score = ScoreArg("timestamp", None, ScorePolicy.CONST)
    slots = table.insert(keys[:20], tids[:20], score)
    wrapped = (slots < 4).nonzero().flatten()
    assert wrapped.numel() == 4

    storage = table.table_storage_
    guarded = storage.new_full((offset + storage.numel() + 16,), 0xA5)
    table.table_storage_ = guarded.narrow(0, offset, storage.numel())
    table.table_storage_.copy_(storage)
    assert table.table_storage_.data_ptr() % 16 == offset

    # Query a wrapped resident, then a new key, with a poisoned capacity tail.
    idx = int(wrapped[0])
    request = torch.cat([keys[idx : idx + 1], keys[20:21], keys[:1]])
    tids[2] = 1 << 50
    out = table.insert(request, tids[:3], score, num_valid=_nv(2))
    assert out[0] == slots[idx]
    assert 0 <= out[1] < width and (out[1] != slots).all()
    stored_keys = table.table_storage_[: width * 8].view(torch.int64)
    assert stored_keys[out[1]] == keys[20].view(torch.int64)
    assert int(table.bucket_sizes.sum()) == 21
    assert (guarded[:offset] == 0xA5).all()
    assert (guarded[offset + storage.numel() :] == 0xA5).all()


def _unset(m, dtype=torch.uint8, value=UNSET):
    return torch.full((m,), value, dtype=dtype, device="cuda")


def _table(policy=ASSIGN, caps=(1024,), **kw):
    return get_scored_table(
        capacity=list(caps),
        bucket_capacity=128,
        key_type=torch.int64,
        score_specs=[ScoreSpec(name="score", policy=policy)],
        **kw,
    )


def _arg(value, policy=ASSIGN):
    return ScoreArg(name="score", value=value, policy=policy)


def _found(table, keys, ids):
    return table.lookup(keys, ids, _arg(None, CONST))[1]


def _junk_keys(m):
    """Random keys (taken, they would be inserted), the reserved ones among them."""
    k = torch.randint(1 << 40, 1 << 60, (m,), dtype=torch.int64, device="cuda")
    k[::4], k[1::8], k[3::8] = -1, -2, -3  # empty, reclaimed, locked
    return k


def _junk_ids(m, num_tables=1):
    """Table ids, every other one far out of range (a read of it would fault)."""
    t = torch.randint(0, num_tables, (m,), dtype=torch.int64, device="cuda")
    wild = torch.randint(1 << 30, 1 << 40, (m,), dtype=torch.int64, device="cuda")
    wild[1::4] *= -1
    t[1::2] = wild[1::2]
    return t


def _junk_scores(m):
    k = torch.randint(1 << 40, 1 << 60, (m,), dtype=torch.int64, device="cuda")
    return k.to(torch.uint64)


def _dirty(x, n, junk):
    """``x`` with the entries from ``n`` on replaced by ``junk(count)``."""
    y = x.clone()
    y[n:] = junk(x.numel() - n)
    return y


def _dirty_batch(keys, scores, n, policy=ASSIGN):
    """(keys, table_ids, score) of a batch whose entries from ``n`` on are garbage."""
    return (
        _dirty(keys, n, _junk_keys),
        _dirty(torch.zeros_like(keys), n, _junk_ids),
        _arg(_dirty(scores, n, _junk_scores), policy),
    )


def _resident(policy, use_rows=False):
    """Twin tables of one 128-slot bucket holding keys 1..100, scored by themselves."""
    tables = [_table(policy, (128,), use_rows=use_rows) for _ in range(2)]
    old = torch.arange(1, 101, device="cuda")
    for t in tables:
        t.insert(
            old,
            torch.zeros_like(old),
            _arg(old.to(torch.uint64), policy),
        )
    return tables


def _newcomers():
    """CAP keys that outscore every resident: each one past the 28 free slots evicts
    the lowest-scored resident, so the victims are exactly the lowest keys."""
    new = torch.arange(1000, 1000 + CAP, device="cuda")
    return new, torch.full((CAP,), 10**6, dtype=torch.uint64, device="cuda")


def _check_lookup(size, n, use_rows):
    table = _table(caps=(max(1024, 2 * size),), use_rows=use_rows)
    keys = torch.arange(1, size + 1, device="cuda")
    ids = torch.zeros_like(keys)
    scores = (keys * 10).to(torch.uint64)
    present = keys[::2].contiguous()  # the table holds every other key
    pids = ids[: present.numel()]
    table.insert(present, pids, _arg(scores[::2].contiguous()))

    def present_keys(m):  # the tail asks for keys the table has, ...
        return present[torch.randint(0, present.numel(), (m,), device="cuda")]

    args = (_dirty(keys, n, present_keys), _dirty(ids, n, _junk_ids))
    junk = _arg(_dirty(scores, n, _junk_scores))  # ... with scores to replace theirs
    got = table.lookup(*args, junk, return_slots=True, num_valid=_nv(n))
    want = table.lookup(
        keys[:n],
        ids[:n],
        _arg(scores[:n]),
        return_slots=True,
    )
    for g, w in zip(got, want):
        assert g.numel() == size and torch.equal(g[:n], w)
    # An ASSIGN lookup rewrites the score of a key it finds; the tail's did not.
    score_out, founds, _ = table.lookup(
        present, pids, _arg(None, CONST)
    )
    assert founds.all() and torch.equal(score_out, present * 10)


@COUNT
@ROWS
def test_lookup(n, use_rows):
    _check_lookup(CAP, n, use_rows)


@BIG_COUNTS
def test_lookup_big_batch(n):
    _check_lookup(BIG, n, False)


def _check_insert(size, n, use_rows, policy):
    caps = (max(1024, 2 * size),)
    a, b = (_table(policy, caps, use_rows=use_rows) for _ in range(2))
    keys = torch.arange(1, size + 1, device="cuda")
    ids = torch.zeros_like(keys)
    scores = (keys * 3).to(torch.uint64)
    results, score_out = _unset(size), _unset(size, torch.int64, UNSET_SCORE)
    rows, slots = a.insert(
        *_dirty_batch(keys, scores, n, policy),
        results,
        score_out,
        return_slots=True,
        num_valid=_nv(n),
    )
    results_b, score_b = _unset(n), _unset(n, torch.int64, UNSET_SCORE)
    b.insert(
        keys[:n],
        ids[:n],
        _arg(scores[:n], policy),
        results_b,
        score_b,
    )
    # The outputs match the exact-slice run, and are untouched past n.
    assert rows.numel() == slots.numel() == size
    assert torch.equal(results[:n], results_b) and (results[:n] == INSERT).all()
    assert torch.equal(score_out[:n], score_b)
    assert torch.equal(score_out[:n], scores[:n].to(torch.int64))
    assert (results[n:] == UNSET).all() and (score_out[n:] == UNSET_SCORE).all()
    # So is the table: the tail inserted nothing.
    assert torch.equal(a.bucket_sizes, b.bucket_sizes)
    assert int(a.bucket_sizes.sum()) == n
    found = _found(a, keys, ids)
    assert torch.equal(found, _found(b, keys, ids))
    assert found[:n].all() and not found[n:].any()
    # The indices reported are where the keys are found.
    assert torch.equal(
        rows[:n],
        a.lookup(keys[:n], ids[:n], _arg(None, CONST))[
            2
        ],
    )
    assert torch.equal(
        slots[:n], a.slots_of(keys[:n], ids[:n])
    )
    if use_rows:  # the rows are dense: the tail took none
        assert torch.equal(torch.sort(rows[:n]).values, torch.arange(n, device="cuda"))
        assert a.num_rows(0) == n


@pytest.mark.parametrize("offset", [0, 8])
@pytest.mark.parametrize("policy", [ScorePolicy.ASSIGN, ScorePolicy.LRU_LFU])
def test_evict_from_raw_bucket_preserves_minimum_score(offset, policy):
    width = 128
    spec = ScoreSpec("score", policy)
    table = get_scored_table([width], bucket_capacity=width, score_specs=[spec])
    keys = torch.arange(1, width + 1, device="cuda")
    ids = torch.zeros_like(keys)
    scores = ScoreArg("score", torch.ones_like(keys, dtype=torch.uint64), ScorePolicy.ASSIGN)
    table.insert(keys, ids, scores)

    raw = table.table_storage_
    owner = raw.new_full((offset + raw.numel() + 16,), 0xA5)
    table.table_storage_ = owner.narrow(0, offset, raw.numel())
    table.table_storage_.copy_(raw)
    # Keys and tags occupy the first nine bytes per slot. Both the scalar
    # policy and the two-word comparator should evict the same unique minimum.
    words = table.table_storage_[width * 9:].view(torch.int64).reshape(width, -1)
    words.fill_(500)
    victim = 55
    words[victim, -1] = 1
    incoming = keys.new_tensor([99999])
    score = ScoreArg("score", torch.full_like(incoming, 900, dtype=torch.uint64), ScorePolicy.ASSIGN)
    slot = table.insert(incoming, ids[:1], score)
    assert slot.item() == victim
    assert table.table_storage_[:width * 8].view(torch.int64)[victim].item() == incoming.item()
    assert (owner[:offset] == 0xA5).all() and (owner[-16:] == 0xA5).all()

@pytest.mark.parametrize(
    "n, use_rows, policy",
    [(n, rows, ASSIGN) for n in COUNTS for rows in (False, True)]
    + [(CAP // 2, False, LRU_LFU)],
    ids=str,
)
def test_insert(n, use_rows, policy):
    _check_insert(CAP, n, use_rows, policy)


@BIG_COUNTS
def test_insert_big_batch(n):
    _check_insert(BIG, n, False, ASSIGN)


@pytest.mark.parametrize(
    "host_n,device_n,live",
    [(None, None, 8), (3, None, 3), (0, 9, 0), (3, 7, 3), (7, 2, 2)],
)
@pytest.mark.parametrize("policy", [ASSIGN, LRU_LFU], ids=["assign", "lru_lfu"])
def test_native_table_prefix_bounds(host_n, device_n, live, policy):
    table = _table(policy)
    keys = torch.arange(1, 9, device="cuda")
    table_ids = torch.zeros_like(keys)
    results = _unset(keys.numel())
    num_valid = None if device_n is None else _nv(device_n)
    storage = (table.table_storage_, table.table_bucket_offsets_, table.bucket_capacity_)
    slots, evicted_count, evicted_keys, evicted_ids = table_insert_collect_evicted(
        *storage,
        table.bucket_sizes,
        keys,
        table_ids,
        keys.to(torch.uint64),
        policy,
        None,
        results,
        num_scores=table.num_scores_,
        num_valid=num_valid,
        host_num_valid=host_n,
    )
    assert slots.shape == evicted_keys.shape == evicted_ids.shape == keys.shape
    assert int(evicted_count) == 0
    assert (results[:live] == INSERT).all() and (results[live:] == UNSET).all()
    _, found, _ = table_lookup(
        *storage, keys, table_ids, None, CONST, num_scores=table.num_scores_
    )
    assert torch.equal(found, torch.arange(len(keys), device="cuda") < live)


@pytest.mark.parametrize(
    "host_n,device_n,policy,n",
    [
        (None, None, ASSIGN, 8),
        (None, None, CONST, 8),
        (5, None, ASSIGN, 5),
        (9, 6, ASSIGN, 6),
        (6, 9, ASSIGN, 6),
        (0, 8, ASSIGN, 0),
        (8, 0, ASSIGN, 0),
    ],
)
def test_lookup_in_cache_matches_lookup_and_pin(host_n, device_n, policy, n):
    table = _table(caps=(256, 128, 128), enable_overflow=True)
    # Fill and pin the last table's single bucket so that key 900 lands in
    # overflow. Key 1 is resident in both the first and the last tables.
    resident = torch.arange(1, 129, device="cuda")
    last_table = torch.full_like(resident, 2)
    scores = _arg(resident.to(torch.uint64))
    slots = table.insert(resident, last_table, scores)
    table.increment_counter(slots, last_table)
    table.insert(resident[:1], torch.zeros_like(resident[:1]), _arg(None, CONST))
    overflow_key = torch.tensor([900], device="cuda")
    overflow_slots, *_ = table.insert_and_evict_with_counter_and_overflow(
        overflow_key, last_table[:1], _arg(overflow_key.to(torch.uint64))
    )
    assert overflow_slots.item() >= 128

    # An empty middle segment skips table 1. Two extra resident keys in the
    # physical tail would acquire extra pins if the final offset were ignored.
    keys = torch.tensor([1, 9999, -1, 2, 900, 9999, -2, 1, 3, 4], device="cuda")
    offsets = torch.tensor([0, 3, 3, 8], device="cuda")
    ids = torch.tensor([0, 0, 0, 2, 2, 2, 2, 2], device="cuda")
    score_input = None
    if policy == ASSIGN:
        score_input = torch.arange(1000, 1000 + len(keys), device="cuda").to(torch.uint64)
    reference_score = _arg(None if score_input is None else score_input[:n], policy)

    # Use the same physical hash tables on both paths so that their slot
    # numbers, score updates and complete counter buffers can be compared.
    state = (table.table_storage_, table.overflow_table_storage_, table._ref_counter)
    before = [tensor.clone() for tensor in state]
    _, hits, expected_slots = table.lookup_with_overflow(
        keys[:n], ids[:n], reference_score
    )
    table.increment_counter(expected_slots, ids[:n])
    expected_state = [tensor.clone() for tensor in state]
    for tensor, saved in zip(state, before):
        tensor.copy_(saved)

    misses, slots, table_ids = lookup_in_cache(
        keys,
        offsets,
        table.table_storage_,
        table.table_bucket_offsets_,
        table.bucket_capacity_,
        table._ref_counter,
        table.overflow_table_storage_,
        table.overflow_bucket_capacity_,
        table.overflow_output_offsets_,
        score_input,
        policy,
        num_scores=table.num_scores_,
        table_global_capacities=table.table_global_capacities_,
        num_valid=None if device_n is None else _nv(device_n),
        host_num_valid=host_n,
    )
    assert misses.shape == slots.shape == table_ids.shape == keys.shape
    torch.testing.assert_close(misses[:n], ~hits)
    torch.testing.assert_close(slots[:n], expected_slots)
    torch.testing.assert_close(table_ids[:n], ids[:n])
    for tensor, expected in zip(state, expected_state):
        torch.testing.assert_close(tensor, expected)


def test_cache_training_subgroups_match_scored_lookup_across_table_boundaries():
    table = get_scored_table([4096, 1024, 4096], bucket_capacity=1024, enable_overflow=True,
                             score_specs=[ScoreSpec(name="score", policy=ScorePolicy.ACCUMULATE)])
    n = 8189
    keys = torch.arange(n + 5, device="cuda", dtype=torch.long)
    ids = (keys >= 4093).long() * 2
    scores = (keys % 13) + 1
    # Neighboring keys take different probe paths, including across the
    # unaligned boundary between the first and last nonempty segments.
    held = keys % 5 < 3
    table.insert(keys[held], ids[held], _arg(scores[held]))
    state = (table.table_storage_, table.overflow_table_storage_, table._ref_counter)
    initial = [tensor.clone() for tensor in state]
    score = _arg(scores[:n], ScorePolicy.ACCUMULATE)
    _, hits, expected = table.lookup_with_overflow(keys[:n], ids[:n], score)
    table.increment_counter(expected, ids[:n])
    updated = [tensor.clone() for tensor in state]
    for tensor, saved in zip(state, initial):
        tensor.copy_(saved)
    missed, slots, tids = lookup_in_cache(
        keys, keys.new_tensor([0, 4093, 4093, len(keys)]),
        table.table_storage_, table.table_bucket_offsets_, 1024,
        table._ref_counter, table.overflow_table_storage_, table.overflow_bucket_capacity_,
        table.overflow_output_offsets_, scores, ScorePolicy.ACCUMULATE,
        num_scores=table.num_scores_, num_valid=keys.new_tensor([n]), host_num_valid=n + 2,
    )
    assert torch.equal(slots[:n], expected) and torch.equal(missed[:n], ~hits)
    assert torch.equal(tids[:n], ids[:n])
    for tensor, reference in zip(state, updated):
        assert torch.equal(tensor, reference)


@pytest.mark.parametrize("early_empty,overflow", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("empty_tag,second_wave", [(False, False), (False, True), (True, True)])
@pytest.mark.parametrize("policy", [ScorePolicy.CONST, ScorePolicy.ASSIGN, ScorePolicy.ACCUMULATE])
@pytest.mark.parametrize("capacity,byte_offset", [(5, 0), (4097, 0), (4097, 8)])
def test_cache_lookup_packed_probe_order(early_empty, overflow, empty_tag, second_wave, policy,
                                        capacity, byte_offset):
    from dynamicemb.key_ownership import murmur3_fmix64

    def digest(key):
        return (int(murmur3_fmix64(key)) >> 32) & 255

    # Start at the last digest vector. A false tag match precedes the
    # wraparound. Either an empty earlier word stops the main probe, or a
    # matching key wins over the empty slot within its own four-slot word.
    target = next(
        k for k in range(1, 1_000_000)
        if int(murmur3_fmix64(k)) & 1008 == 1008
        and (digest(k) == digest(-1)) == empty_tag and digest(k) != digest(-2)
    )
    collision = next(k for k in range(target + 1, target + 100000) if digest(k) == digest(target))
    table = get_scored_table([1024], bucket_capacity=1024, enable_overflow=True)
    main = table.table_storage_
    if byte_offset:
        storage = main.new_empty(main.numel() + byte_offset)
        main = storage[byte_offset:].copy_(main)
    slot = 515 if second_wave else 3
    contents = [-2] * 1024
    contents[slot - 3], contents[slot], contents[1008] = -1, target, collision
    if early_empty:
        contents[1012] = -1
    main[:8192].view(torch.int64).copy_(torch.tensor(contents, device="cuda"))
    main[8192:9216].copy_(torch.tensor([digest(k) for k in contents], device="cuda", dtype=torch.uint8))
    main_scores = main[9216:17408].view(torch.int64)
    main_scores.fill_(17)

    cap = table.overflow_bucket_capacity_
    backing = table.overflow_table_storage_
    ovf_slot = (int(murmur3_fmix64(target)) & ((1 << 63) - 1)) % cap
    ovf_scores = backing[9 * cap:17 * cap].view(torch.int64)
    ovf_scores.fill_(17)
    if overflow:
        backing[:8 * cap].view(torch.int64)[ovf_slot] = target
        backing[8 * cap + ovf_slot] = digest(target)

    # Four adjacent groups take different paths. The large allocation also
    # exercises the subwarp launch with a short live prefix on the device.
    keys = torch.full((capacity,), target, device="cuda", dtype=torch.int64)
    keys[:4] = keys.new_tensor([-1, -2, -3, target])
    value = None if policy == ScorePolicy.CONST else torch.full_like(keys, 91)
    miss, slots, tids = lookup_in_cache(
        keys, keys.new_tensor([0, 4]), main, table.table_bucket_offsets_, 1024,
        table._ref_counter, backing, cap, table.overflow_output_offsets_,
        value, policy, num_scores=1, num_valid=keys.new_tensor([4]), host_num_valid=capacity,
    )
    expected = slot if not early_empty else 1024 + ovf_slot if overflow else -1
    assert slots[:4].tolist() == [-1, -1, -1, expected]
    assert miss[:4].tolist() == [True, True, True, expected < 0]
    assert tids[:4].tolist() == [0] * 4
    assert int(table._ref_counter.sum()) == int(expected >= 0)
    if expected >= 0:
        assert int(table._ref_counter[expected]) == 1
    changed = {ScorePolicy.CONST: 17, ScorePolicy.ASSIGN: 91, ScorePolicy.ACCUMULATE: 108}[policy]
    expected_main = torch.full_like(main_scores, 17)
    expected_ovf = torch.full_like(ovf_scores, 17)
    if not early_empty:
        expected_main[slot] = changed
    elif overflow:
        expected_ovf[ovf_slot] = changed
    torch.testing.assert_close(main_scores, expected_main)
    torch.testing.assert_close(ovf_scores, expected_ovf)


@pytest.mark.parametrize("count, live", [(-3, 0), (CAP + 9, CAP)])
def test_count_is_clamped(count, live):
    """The count is clamped to [0, capacity]. The arrays are the first CAP entries of
    longer ones, so that a loop to the raw count would read live entries past the
    capacity, insert them and write their results."""
    table = _table()
    keys = torch.arange(1, CAP + 17, device="cuda")
    ids = torch.zeros_like(keys)
    results = _unset(CAP + 16)
    score = _arg(keys.to(torch.uint64)[:CAP])
    table.insert(keys[:CAP], ids[:CAP], score, results[:CAP], num_valid=_nv(count))
    assert int(table.bucket_sizes.sum()) == live
    assert (results[:live] == INSERT).all() and (results[live:] == UNSET).all()


@COUNT
@pytest.mark.parametrize(
    "use_rows, policy",
    [(False, ASSIGN), (True, ASSIGN), (False, LRU_LFU)],
    ids=str,
)
def test_insert_and_evict(n, use_rows, policy):
    a, b = _resident(policy, use_rows)
    new, high = _newcomers()
    m, results = max(0, 100 + n - 128), _unset(CAP)
    indices, num_evicted, *evicted = a.insert_and_evict(
        *_dirty_batch(new, high, n, policy), results, num_valid=_nv(n)
    )
    ev_keys, ev_idx, _, ev_ids = evicted
    # The counted form: the count stays on the device and nothing is sliced.
    assert isinstance(num_evicted, torch.Tensor) and int(num_evicted) == m
    assert all(x.numel() == CAP for x in (indices, *evicted))
    assert sorted(ev_keys[:m].tolist()) == list(range(1, m + 1))
    assert (ev_ids[:m] == 0).all() and (results[n:] == UNSET).all()
    head = results[:n]
    assert int((head == EVICT).sum()) == m and int((head == INSERT).sum()) == n - m
    # A newcomer takes the slot (the row, with use_rows) of the resident it evicted.
    assert sorted(indices[:n][head == EVICT].tolist()) == sorted(ev_idx[:m].tolist())
    # The exact-slice run on the twin agrees, table included, at its own capacity n.
    idx_b, m_b, *ev_b = b.insert_and_evict(
        new[:n], torch.zeros_like(new[:n]), _arg(high[:n], policy),
    )
    assert m_b.is_cuda and m_b.dtype == torch.int64 and idx_b.numel() == n
    assert all(x.numel() == n for x in ev_b)
    assert int(m_b) == m
    assert sorted(ev_b[0][:m].tolist()) == sorted(ev_keys[:m].tolist())
    keys = torch.cat([torch.arange(1, 101, device="cuda"), new])
    ids = torch.zeros_like(keys)
    assert torch.equal(_found(a, keys, ids), _found(b, keys, ids))
    assert torch.equal(a.bucket_sizes, b.bucket_sizes)
    if use_rows:
        assert a.num_rows(0) == b.num_rows(0) == min(100 + n, 128)


@FEW
@pytest.mark.parametrize("policy", [ASSIGN, LRU_LFU], ids=str)
def test_insert_collect_evicted(n, policy):
    a, _ = _resident(policy)
    new, high = _newcomers()
    m, results = max(0, 100 + n - 128), _unset(CAP)
    _, num_evicted, ev_keys, ev_ids = a.insert(
        *_dirty_batch(new, high, n, policy),
        results,
        collect_evicted=True,
        num_valid=_nv(n),
    )
    assert int(num_evicted) == m and ev_keys.numel() == ev_ids.numel() == CAP
    assert sorted(ev_keys[:m].tolist()) == list(range(1, m + 1))
    assert (ev_ids[:m] == 0).all() and (results[n:] == UNSET).all()
    assert (results[:n] != UNSET).all()


@pytest.mark.parametrize(
    "capacity,count,live",
    [(0, 0, 0), (0, 4, 0), (8, -2, 0), (8, 0, 0), (8, 5, 5), (8, 20, 8)],
)
def test_cache_placement_report_live_prefix(capacity, count, live):
    table = _table(caps=(128,), enable_overflow=True)
    keys = torch.arange(1, capacity + 1, device="cuda")
    ids = torch.zeros_like(keys)
    (
        slots,
        evicted,
        *victims,
        refused,
    ) = table.insert_and_evict_with_counter_and_overflow(
        keys,
        ids,
        _arg(keys.to(torch.uint64)),
        report_refused=True,
        num_valid=_nv(count),
    )
    assert slots.numel() == live
    assert evicted.is_cuda and int(evicted) == refused == 0
    assert all(v.numel() == 0 for v in victims)
    assert int(table.bucket_sizes.sum()) == live


@FEW
def test_overflow(n):
    a, b = (_table(caps=(128,), enable_overflow=True) for _ in range(2))
    old = torch.arange(1, 129, device="cuda")
    zeros = torch.zeros_like(old)
    for t in (a, b):  # fill the bucket, pin every slot: newcomers go to the overflow
        slots = t.insert(old, zeros, _arg(old.to(torch.uint64)))
        t.increment_counter(slots, zeros)
    new, high = _newcomers()
    results = _unset(CAP)
    keys, ids, junk = _dirty_batch(new, high, n)
    indices, num_evicted, *evicted = a.insert_and_evict_with_counter_and_overflow(
        keys, ids, junk, results, num_valid=_nv(n)
    )
    assert int(num_evicted) == 0 and all(x.numel() == CAP for x in (indices, *evicted))
    assert (results[:n] == INSERT).all() and (results[n:] == UNSET).all()
    # The exact-slice run answers at its own capacity n.
    idx_b, m_b, *ev_b = b.insert_and_evict_with_counter_and_overflow(
        new[:n], zeros[:n], _arg(high[:n]),
    )
    assert m_b.is_cuda and int(m_b) == 0 and idx_b.numel() == n
    assert all(x.numel() == n for x in ev_b)
    assert torch.equal(a.overflow_bucket_sizes, b.overflow_bucket_sizes)
    assert int(a.overflow_bucket_sizes.sum()) == n
    look = _arg(None, CONST)
    _, found, where = a.lookup_with_overflow(keys, ids, look, num_valid=_nv(n))
    assert where.numel() == CAP and found[:n].all()
    assert (where[:n] >= 128).all()
    assert (
        int(
            a.lookup_with_overflow(new, zeros[:CAP], look)[
                1
            ].sum()
        )
        == n
    )


@pytest.mark.parametrize("overflow", [False, True], ids=["main", "overflow"])
@pytest.mark.parametrize("op", ["increment_counter", "decrement_counter"])
@FEW
def test_counter(n, op, overflow):
    a, b = (_table(caps=(512, 512), enable_overflow=overflow) for _ in range(2))
    flat = torch.randperm(1024, device="cuda")[:CAP]  # one counter each: no atomics
    ids = (flat >= 512).to(torch.int64)
    slots = flat - 512 * ids
    if op == "decrement_counter":  # something to take back
        for t in (a, b):
            t.increment_counter(slots, ids)

    def junk_slots(m):
        return torch.randint(-8, 2048, (m,), dtype=torch.int64, device="cuda")

    dirty_ids = _dirty(ids, n, lambda m: _junk_ids(m, 2))
    getattr(a, op)(_dirty(slots, n, junk_slots), dirty_ids, num_valid=_nv(n))
    getattr(b, op)(slots[:n], ids[:n], num_valid=_nv(n))
    assert torch.equal(a._ref_counter, b._ref_counter)
    live = CAP - n if op == "decrement_counter" else n
    assert int(a._ref_counter.abs().sum()) == live


@COUNT
def test_erase(n):
    a, b = (_table() for _ in range(2))
    keys = torch.arange(1, CAP + 1, device="cuda")
    ids = torch.zeros_like(keys)
    for t in (a, b):
        t.insert(keys, ids, _arg(keys.to(torch.uint64)))

    def kept(m):  # the tail names keys that are in the table and have to stay
        return keys[n:][torch.randint(0, max(CAP - n, 1), (m,), device="cuda")]

    erase_keys, erase_ids = _dirty(keys, n, kept), _dirty(ids, n, _junk_ids)
    present = a.erase(erase_keys, erase_ids, return_indices=True, num_valid=_nv(n))
    b.erase(keys[:n], ids[:n])
    assert present.numel() == CAP and (present[:n] >= 0).all()
    again = a.erase(erase_keys, erase_ids, return_indices=True, num_valid=_nv(n))
    assert (again[:n] < 0).all()
    found = _found(a, keys, ids)
    assert torch.equal(found, _found(b, keys, ids)) and int(found.sum()) == CAP - n
    assert torch.equal(a.bucket_sizes, b.bucket_sizes)
    assert int(a.bucket_sizes.sum()) == CAP - n


@FEW
@ROWS
def test_determinism_mode(n, use_rows, monkeypatch):
    """The host reads the live count and runs the exact slices
    through the host-driven code and hands back the counted shapes: capacity-length
    arrays, ``num_evicted`` a device tensor."""
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    a, b = _resident(ASSIGN, use_rows)
    new, high = _newcomers()
    m = max(0, 100 + n - 128)
    indices, num_evicted, *evicted = a.insert_and_evict(
        *_dirty_batch(new, high, n), num_valid=_nv(n)
    )
    assert num_evicted.shape == (1,) and num_evicted.dtype == torch.int64
    assert int(num_evicted) == m and all(x.numel() == CAP for x in (indices, *evicted))
    assert sorted(evicted[0][:m].tolist()) == list(range(1, m + 1))
    # With exact-size input, all output buffers have capacity n.
    idx_b, m_b, *ev_b = b.insert_and_evict(
        new[:n], torch.zeros_like(new[:n]), _arg(high[:n]),
    )
    assert m_b.is_cuda and m_b.dtype == torch.int64 and idx_b.numel() == n
    assert all(x.numel() == n for x in ev_b)
    assert int(m_b) == m and sorted(ev_b[0][:m].tolist()) == list(range(1, m + 1))
    if use_rows:  # dense rows, none taken for an eviction, a victim's is a newcomer's
        for t, rows, victims in [
            (a, indices[:n], evicted[1][:m]),
            (b, idx_b, ev_b[1][:m]),
        ]:
            assert t.num_rows(0) == min(100 + n, 128)
            assert len(set(rows.tolist())) == n
            assert set(victims.tolist()) <= set(rows.tolist())
    c = _table()
    keys = torch.arange(1, CAP + 1, device="cuda")
    batch = _dirty_batch(keys, keys.to(torch.uint64), n)
    rows, slots = c.insert(*batch, return_slots=True, num_valid=_nv(n))
    assert rows.numel() == slots.numel() == CAP and int(c.bucket_sizes.sum()) == n
    assert torch.equal(
        slots[:n],
        c.slots_of(
            keys[:n], torch.zeros_like(keys[:n])
        ),
    )
