"""TP9 : perte pinball, métriques et prédictions."""

import os
import torch

from data import WORK_DIR


def pinball_loss(q_hat, y, alphas):
    u = y.unsqueeze(-1) - q_hat
    return torch.maximum(alphas * u, (alphas - 1) * u)


def mase(y, y_hat, scale):
    return (y - y_hat).abs().mean(1) / scale


def crps_from_quantiles(y, q_hat, alphas):
    return 2 * pinball_loss(q_hat, y, alphas).mean(-1)


def wql(y, q_hat, alphas):
    return (
        crps_from_quantiles(y, q_hat, alphas).sum()
        / y.abs().sum()
    ).item()


def coverage(y, lo, hi):
    return ((y >= lo) & (y <= hi)).float().mean().item()


def crossing_rate(q_hat):
    return (
        q_hat[..., 1:] < q_hat[..., :-1]
    ).float().mean().item()


def save_preds(name, w, q_hat, **meta):

    assert q_hat.shape[:2] == w["y_test"].shape, (
        q_hat.shape, w["y_test"].shape
    )

    os.makedirs(
        os.path.join(WORK_DIR, "preds"),
        exist_ok=True
    )

    crossing = crossing_rate(q_hat)

    q_hat = q_hat.float().cpu().sort(dim=-1).values

    path = os.path.join(
        WORK_DIR, "preds",
        f"{name}_fold{w['fold']}.pt"
    )

    torch.save({
        "q": q_hat,
        "model": name,
        "fold": w["fold"],
        "windows_sha": w["sha"],
        "crossing": crossing,
        **meta
    }, path)

    print(
        f"{path} : {tuple(q_hat.shape)}, "
        f"croisements {100 * crossing:.2f} %"
    )

    return path
