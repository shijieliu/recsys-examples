# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Borrow optimizer moments on a single-owner, fixed-size mapped Adam table."""

import os
from functools import wraps
from threading import RLock
from weakref import ref

import torch
from dynamicemb_extensions import _apply_host_adam_rows, _borrow_host_adam_rows


class HostAdamSnapshots:
    min_requests = 131072

    def __init__(self, device):
        self.lock = RLock()
        self.stream = torch.cuda.default_stream(device)
        self.current = None
        self.enabled = True

    def _pending(self):
        return self.current() if self.current is not None else None

    def materialize(self, finish=False):
        values = self._pending()
        if values is not None:
            descriptors, count = values._borrowed_adam_rows
            with torch.cuda.stream(self.stream):
                _apply_host_adam_rows(descriptors, values, count, None, False,
                                      0, 0, 0, 0, 0, 0, finish)
            del values._borrowed_adam_rows
        self.current = None

    def disable(self):
        # A returned storage tensor may be written later on any stream, even
        # outside a captured graph that returned it. Complete this pending
        # snapshot on its original stream before releasing ownership.
        with self.lock:
            if self.enabled:
                self.materialize(finish=True)
                self.enabled = False

    def borrow(self, state, rows, tids, count):
        values = torch.empty((rows.numel(), 384), dtype=torch.float32, device=rows.device)
        descriptors = _borrow_host_adam_rows(state.table_ptrs_dev, rows, tids, values, count)
        values._borrowed_adam_rows = (descriptors, count)
        self.current = ref(values)
        return values

    def update(self, values, grads, optimizer):
        if self._pending() is not values or values is None:
            return False
        if os.environ.get("DEMB_DETERMINISM_MODE") is not None:
            self.materialize()
            return False
        descriptors, count = values._borrowed_adam_rows
        args = optimizer.get_opt_args()
        _apply_host_adam_rows(descriptors, values, count, grads, False, args["lr"],
                              args["beta1"], args["beta2"], args["eps"], args["weight_decay"],
                              args["iters"], False)
        # The native kernel also writes the updated snapshot, for repeat
        # backwards on a retained graph after other operations changed storage.
        del values._borrowed_adam_rows
        self.current = None
        return True


def guard_host_adam_call(method):
    @wraps(method)
    def wrapped(model, *args, **kwargs):
        owner = model._host_adam_snapshots
        if owner is None or not owner.enabled:
            return method(model, *args, **kwargs)
        with owner.lock:
            if (torch.cuda.current_stream(owner.stream.device) != owner.stream
                    or torch.cuda.is_current_stream_capturing()
                    or (method.__name__ == "forward" and (model._admitter is not None or model.output_alloc is not None))):
                owner.disable()
            else:
                owner.materialize()
            return method(model, *args, **kwargs)
    return wrapped


def guard_host_adam_backward(method):
    @wraps(method)
    def wrapped(ctx, grads):
        owner = getattr(ctx.storage, "_host_adam_snapshots", None)
        if owner is None or not owner.enabled:
            return method(ctx, grads)
        with owner.lock:
            if (torch.cuda.current_stream(owner.stream.device) != owner.stream
                    or torch.cuda.is_current_stream_capturing()):
                owner.disable()
            elif owner._pending() is not ctx.unique_values:
                owner.materialize()
            return method(ctx, grads)
    return wrapped
