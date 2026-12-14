"""Episode randomization and frame-indexed metrics for the standprefix entry."""

import torch

ANKLES = (14, 15, 20, 21)
SHOULDERS = (2, 3, 6, 7)


def sample_ankle_offsets(bias, ids, width, *, generator=None):
    bias[ids[:, None], ANKLES] = bias.new_empty((len(ids), 4)).uniform_(-width, width, generator=generator)


class EntryImpulses:
    """One Bernoulli trial per episode; consume events on their motion-clock frame."""

    def __init__(self, num_envs, device):
        self.frames = torch.full((num_envs, 2), -1, dtype=torch.long, device=device)
        self.delta = torch.zeros(num_envs, 2, 3, device=device)

    def reset(self, ids, start, *, generator=None):
        # Starts inside the window sample from its remaining frames. Later starts
        # can only fire if the motion clock subsequently traverses the window.
        low = torch.where(start <= 200, start.clamp_min(80), 80)
        draws = torch.rand(len(ids), 4, device=ids.device, generator=generator)
        first = low + (draws[:, 0] * (201 - low)).long()
        second = first + 1 + (draws[:, 1] * (200 - first)).long()
        active = draws[:, 2] < 0.8
        self.frames[ids, 0] = torch.where(active, first, -1)
        self.frames[ids, 1] = torch.where(active & (draws[:, 3] < 0.3) & (second <= 200), second, -1)
        axes = torch.rand(len(ids), 2, 2, device=ids.device, generator=generator)
        axes = self.delta.new_tensor([0.2, 0.3]) + axes * self.delta.new_tensor([0.6, 0.9])
        axes *= torch.where(torch.rand(axes.shape, device=ids.device, generator=generator) < 0.5, -1.0, 1.0)
        axes[:, 1] *= 0.5
        self.delta[ids, :, :2] = axes

    def take(self, frame):
        due = self.frames == frame[:, None]
        ids, slots = due.nonzero(as_tuple=True)
        self.frames[ids, slots] = -1
        return ids, self.delta[ids, slots]
