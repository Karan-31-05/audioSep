"""PIT matching and scale-invariant waveform scores in dB."""
import torch


def si_sdr(estimate, target):
    estimate = estimate - estimate.mean(-1, keepdim=True)
    target = target - target.mean(-1, keepdim=True)
    gain = (estimate * target).sum(-1, keepdim=True) / target.square().sum(-1, keepdim=True).clamp_min(1e-8)
    projection = gain * target
    error = estimate - projection
    return 10 * (projection.square().sum(-1).clamp_min(1e-8).log10()
                 - error.square().sum(-1).clamp_min(1e-8).log10())


def matched_scores(prediction, target):
    """One assignment per whole clip. Scores follow the order of the references."""
    direct = si_sdr(prediction, target)
    swapped = si_sdr(prediction.flip(1), target)
    swap = swapped.mean(1) > direct.mean(1)
    return torch.where(swap[:, None], swapped, direct)


def pit_loss(prediction, target):
    return -matched_scores(prediction, target).mean()


def improvement(prediction, target):
    return matched_scores(prediction, target) - si_sdr(target.sum(1, keepdim=True), target)
