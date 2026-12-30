"""TP9 : prévision zéro-shot avec Chronos-2."""

import argparse
import time

import torch

from chronos import Chronos2Pipeline

from data import (
    FOLDS, H, L, QUANTILES,
    get_device, load_series, load_windows
)

from metrics import save_preds

ap = argparse.ArgumentParser()

ap.add_argument(
    "--model-id",
    default="autogluon/chronos-2-small"
)

ap.add_argument(
    "--fold", type=int,
    choices=list(FOLDS), required=True
)

ap.add_argument("--device", default=None)
ap.add_argument("--batch-size", type=int, default=321)
ap.add_argument("--context-length", type=int, default=L)
ap.add_argument("--cross-learning", action="store_true")
ap.add_argument("--tag", default="")

args = ap.parse_args()

device = (
    torch.device(args.device)
    if args.device
    else get_device()
)

torch.set_grad_enabled(False)

w = load_windows(args.fold)

if args.context_length == L:
    ctx = w["ctx_test"]

else:
    y, _, _ = load_series()

    t = w["origin_test"].numpy()
    c = w["client_test"].numpy()

    ctx = torch.from_numpy(
        y[
            t[:, None] + torch.arange(
                -args.context_length, 0
            ).numpy(),
            c[:, None]
        ]
    )

pipe = Chronos2Pipeline.from_pretrained(
    args.model_id,
    device_map=str(device)
)

n_params = sum(
    p.numel()
    for p in pipe.model.parameters()
)

print(
    f"{args.model_id} : "
    f"{n_params:,} paramètres, "
    f"{device}, "
    f"quantiles du modèle {pipe.quantiles}"
)

inputs = ctx.float().unsqueeze(1)

sync = (
    torch.cuda.synchronize
    if device.type == "cuda"
    else (lambda: None)
)

sync()
t0 = time.perf_counter()

quantiles, _ = pipe.predict_quantiles(
    inputs,
    prediction_length=H,
    quantile_levels=QUANTILES.tolist(),
    batch_size=args.batch_size,
    cross_learning=args.cross_learning
)

sync()

infer_s = time.perf_counter() - t0

q_hat = torch.stack([
    q[0] for q in quantiles
])

name = args.model_id.split("/")[-1]

if args.context_length != L:
    name += f"-ctx{args.context_length}"

if args.cross_learning:
    name += "-xl"

name += f"-{args.tag}" if args.tag else ""

save_preds(
    name, w, q_hat,
    n_params=n_params,
    train_s=0.0,
    infer_s=infer_s,
    device=(
        torch.cuda.get_device_name(0)
        if device.type == "cuda"
        else "cpu"
    ),
    seed=0
)

print(
    f"inférence : {infer_s:.1f} s "
    f"pour {len(q_hat)} fenêtres "
    f"({1000 * infer_s / len(q_hat):.1f} s / 1 000)"
)
