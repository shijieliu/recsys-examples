# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from dynamicemb import (
    DynamicEmbInitializerArgs, DynamicEmbInitializerMode, DynamicEmbPoolingMode,
    DynamicEmbScoreStrategy, DynamicEmbTableOptions, EmbOptimType,
)
from dynamicemb.batched_dynamicemb_tables import BatchedDynamicEmbeddingTablesV2
from dynamicemb.host_adam_snapshot import HostAdamSnapshots
from dynamicemb.scored_hashtable import ScoreArg, ScorePolicy


@pytest.mark.parametrize("case", ["hot", "mixed", "overlap", "queued", "erase", "raw_graph", "retained", "deterministic"])
def test_host_adam_keeps_each_forward_snapshot(monkeypatch, case):
    monkeypatch.setattr(HostAdamSnapshots, "min_requests", 1)
    if case == "deterministic":
        monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    keys = torch.tensor([13, 13, 29], device="cuda")
    offsets = torch.tensor([0, 3], device="cuda")
    distinct = keys[[0, 2]]
    tids = torch.zeros_like(distinct)
    values = torch.arange(768, device="cuda").view(2, 384).float() / 64 + 1
    replacement = values.clone()
    replacement[:, :256].neg_()
    replacement[:, 256:].add_(7)
    grad = torch.linspace(-1.5, 1.1, 384, device="cuda").view(3, 128)

    def run(eager):
        option = DynamicEmbTableOptions(
            dim=128, max_capacity=4096, bucket_capacity=128, local_hbm_for_values=0,
            index_type=torch.int64, embedding_dtype=torch.float32, caching=False,
            initializer_args=DynamicEmbInitializerArgs(mode=DynamicEmbInitializerMode.DEBUG),
            score_strategy=DynamicEmbScoreStrategy.TIMESTAMP,
        )
        model = BatchedDynamicEmbeddingTablesV2(
            table_options=[option], table_names=["host"], feature_table_map=[0],
            pooling_mode=DynamicEmbPoolingMode.NONE, output_dtype=torch.float32,
            optimizer=EmbOptimType.ADAM, learning_rate=.05, stochastic_rounding=False,
        )
        storage = model.tables if eager else model._storage
        storage.insert(distinct, tids, values)  # Fixture population before borrowing.
        const = ScoreArg("timestamp", None, ScorePolicy.CONST)
        _, _, initial_rows = storage.key_index_map.lookup(distinct, tids, const)
        leader = int(initial_rows[0])
        query = keys.clone()
        if case == "mixed":
            query[-1] = 43
        a = model(query, offsets)
        assert (model._host_adam_snapshots._pending() is not None) == (not eager and case not in ("mixed", "deterministic"))
        observed = [a.detach().clone()]
        if case in ("overlap", "queued"):
            if case == "queued":
                model.prefetch(query, offsets)
            b = model(query, offsets)
            b.backward(-grad)
        if case == "erase":
            escaped = model.tables
            assert escaped.erase_keys(0, distinct) == 2
            escaped.insert(distinct, tids, replacement)
        if case == "retained":
            a.backward(-grad, retain_graph=True)
            model.tables.insert(distinct, tids, replacement)
        if case == "raw_graph":
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                alias = model.tables.tables[0].tables[0].tensor().view(-1, 384)
                alias[leader].copy_(replacement[0])
            # A caller can keep the raw tensor and defer replay indefinitely.
            alias[leader, 128:].fill_(5)
            a.backward(grad)
            observed.append(alias[leader].clone())
            a = model(query, offsets)
            graph.replay()
        a.backward(grad)
        if case == "raw_graph":
            observed.append(alias[leader].clone())
            graph.replay()
        final_keys = torch.unique(torch.cat([distinct, query]))
        _, found, rows = storage.key_index_map.lookup(final_keys, torch.zeros_like(final_keys), const)
        assert bool(found.all())
        observed.append(storage.tables[0].tables[0].tensor().view(-1, 384)[rows].clone())
        return observed

    for result, expected in zip(run(False), run(True)):
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
