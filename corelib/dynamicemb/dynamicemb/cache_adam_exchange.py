# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Overlap installation of cached Adam rows with work using the weight snapshot."""

from contextlib import contextmanager
from functools import wraps
from threading import RLock, get_ident

import torch
from dynamicemb_extensions import _finish_cache_adam_exchange


class CacheAdamExchange:
    def __init__(self, device):
        self.stream = torch.cuda.default_stream(device)
        self.transfer = None
        self.lock = RLock()
        self.enabled = True
        self.failed = False
        self.thread = None
        self.pending = None
        self.owners = None

    def launch(self, descriptor, cache, storage):
        # The snapshot and placement are complete on the forward stream. Reading
        # the snapshot and reducing its gradients do not depend on the new moments.
        try:
            if self.transfer is None:
                self.transfer = torch.cuda.Stream(device=self.stream.device)
            self.transfer.wait_stream(self.stream)
            with torch.cuda.stream(self.transfer):
                _finish_cache_adam_exchange(descriptor)
                event = self.transfer.record_event()
        except Exception:
            # Reservation has already published the new slot ownership. A
            # partial promotion cannot safely be retried or flushed.
            self.failed = True
            cache._placement_failed = True
            if self.transfer is not None:
                self.transfer.synchronize()
            raise
        # Keep the physical buffers alive even after the consumer stream waits.
        # Native record_stream handles the descriptor's temporary tensors.
        self.pending = event
        self.owners = event, cache._state, storage._state

    def join(self):
        if self.pending is not None:
            self.stream.wait_event(self.pending)
            self.pending = None

    def check(self):
        if self.failed:
            raise RuntimeError("Cache Adam promotion failed; restore a fresh module from its checkpoint.")

    def disable(self):
        with self.lock:
            self.check()
            if self.enabled:
                self.join()
                stream = torch.cuda.current_stream(self.stream.device)
                if torch.cuda.is_current_stream_capturing():
                    stream.wait_stream(self.stream)
                else:
                    self.stream.synchronize()
                    self.owners = None
                self.enabled = False

    @contextmanager
    def access(self, backward=False):
        with self.lock:
            self.check()
            if self.enabled:
                if (torch.cuda.current_stream(self.stream.device) != self.stream
                        or torch.cuda.is_current_stream_capturing()):
                    self.disable()
                elif not backward:
                    self.join()
            previous = self.thread
            self.thread = get_ident()
            try:
                yield
            finally:
                self.thread = previous

    def __reduce__(self):
        self.disable()
        # Locks, streams and in-flight work belong to this process. A copied
        # model may now share its tiers with another owner.
        return (type(None), ())

    def __del__(self):
        # A forward may release the last model reference without a backward.
        # The descriptor contains raw pointers into both tiers.
        owners = getattr(self, "owners", None)
        if owners is not None:
            owners[0].synchronize()


def guard_cache_adam_call(method):
    @wraps(method)
    def wrapped(model, *args, **kwargs):
        owner = getattr(model, "_cache_adam_exchange", None)
        if owner is None or not owner.enabled:
            return method(model, *args, **kwargs)
        with owner.access():
            if (method.__name__ == "forward" and
                    (model.output_alloc is not None or model._admitter is not None
                     or getattr(model.prefetch, "__func__", None) is not type(model)._default_prefetch)):
                # An application callback can retain physical state or use a
                # different stream during the guarded forward.
                owner.disable()
            return method(model, *args, **kwargs)
    return wrapped


def guard_cache_adam_backward(method):
    @wraps(method)
    def wrapped(ctx, grads):
        owner = getattr(getattr(ctx, "cache", None), "_cache_adam_exchange", None)
        if owner is None or not owner.enabled:
            return method(ctx, grads)
        with owner.access(backward=True):
            return method(ctx, grads)
    return wrapped
