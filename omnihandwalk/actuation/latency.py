"""Physics-clock sample delays with per-environment episode initialization."""

import math

import torch


def delay_ticks(delay_ms, dt):
    """Round each nonnegative endpoint to the nearest tick, half ticks upward."""
    if dt <= 0 or len(delay_ms) != 2 or not 0 <= delay_ms[0] <= delay_ms[1]:
        raise ValueError("Expected positive dt and ordered nonnegative delay range")
    return tuple(math.floor(ms / (1000.0 * dt) + 0.5) for ms in delay_ms)


class SampleDelay:
    def __init__(self, num_envs, width, lag_range, device="cpu", dtype=torch.float32, *, generator=None):
        self.generator = generator

        self.sample_range = lag_range
        self.min_lag, self.max_lag = lag_range
        if not 0 <= self.min_lag <= self.max_lag:
            raise ValueError("Invalid lag range")
        self.history = torch.zeros(self.max_lag + 1, num_envs, width, device=device, dtype=dtype)
        self.lag = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.ids = torch.arange(num_envs, device=device)
        self.valid = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.cursor = 0
        # Host bookkeeping of reset calls, never a reduction of GPU tensor state.
        self.needs_backfill = True

    def resample(self, ids):
        low, high = self.sample_range
        self.lag[ids] = torch.randint(
            low, high + 1, (len(ids),), device=self.history.device, generator=self.generator
        )

    def reset(self, ids, sample=None):
        self.resample(ids)
        self.valid[ids] = sample is not None
        if sample is None:
            self.needs_backfill = True
        if sample is not None:
            self.history[:, ids] = sample

    def backfill_pending(self, sample):
        if self.needs_backfill:
            self.history.copy_(torch.where(self.valid[None, :, None], self.history, sample[None]))
            self.valid.fill_(True)
            self.needs_backfill = False

    def capture(self, sample, *, read=True, tick=None):
        self.cursor = ((self.cursor + 1) if tick is None else tick) % len(self.history)
        self.backfill_pending(sample)
        self.history[self.cursor] = sample
        if read:
            return self.read()

    def read(self):
        return self.history[(self.cursor - self.lag) % len(self.history), self.ids]
