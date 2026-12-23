"""Step 5. Measure the fixed SD1.5 estimator's empirical risk in latent space.

At positive power SNR s the population risk equals MMSE(s) plus the
expected squared distance from the conditional mean. Finite sample estimates
need not bound population MMSE. The zero-SNR reference is empirical variance.
No reverse chain, VAE decoding, schedule fitting, or MI integration is used.
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def grid(model):
    """42 positive power SNRs. Invert the fork's log-SNR interpolation."""
    s = model.snr_values.detach().cpu().double().numpy() ** 2
    if len(s) != 1000 or not (np.all(np.diff(s) < 0) and s[-1] > 0):
        raise ValueError("Expected the SD1.5 table of 1000 decreasing noise ratios")
    global_s = np.geomspace(s[-1], s[0], 24)
    times = np.interp(np.log(global_s), np.log(s[::-1]), np.arange(1000, 0, -1))
    # The report lists overlapping groups but omits the exact grid. Keep
    # all 24 global levels and t=1..10 (one shared endpoint). Reserve
    # one additional point for the exact paired comparison t=4.99 vs 5.
    fixed = set(times.tolist()) | set(range(1, 11)) | {4.99}
    extra = list(np.geomspace(10, s[0], 12)[:-1])
    anchors = np.log([float(model.get_timestep_snr(t)) ** 2 for t in fixed])
    while len(fixed) + len(extra) > 42:
        # Drop redundant candidates nearest a retained level in log SNR.
        extra.pop(int(np.argmin([min(abs(anchors - math.log(v))) for v in extra])))
    fixed.update(np.interp(np.log(extra), np.log(s[::-1]), np.arange(1000, 0, -1)))
    pairs = [(t, float(model.get_timestep_snr(t)) ** 2) for t in sorted(fixed, reverse=True)]
    if len(pairs) != 42 or not np.all(np.diff([v for _, v in pairs]) > 0):
        raise ValueError("Grid must have 42 distinct increasing SNRs")
    return pairs


def encode_images(model, folder):
    # Match Step 4's file order, rotation, normalization and posterior sampling.
    paths = sorted([*folder.glob("*.png"), *folder.glob("*.jpg")])
    if len(paths) != 24:
        raise ValueError(f"Expected 24 Kodak images in {folder}, found {len(paths)}")
    xs = []
    for path in paths:
        with Image.open(path) as im:
            im = im.convert("RGB")
            if im.height > im.width:
                im = im.rotate(90, expand=True)
            if im.size != (768, 512):
                raise ValueError(f"Unexpected image dimensions for {path}")
            rgb = torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255
            xs.append(model.image_to_latent(rgb[None]).float().cpu())
    x = torch.cat(xs)
    if x.shape != (24, 4, 64, 96):
        raise ValueError(f"Unexpected latent shape {x.shape}")
    return x


def estimate(model, x, noises, unet_t, s):
    """Return three draw means and the largest discrepancy between MSE formulas."""
    if not math.isfinite(s) or s <= 0:
        raise ValueError("Model evaluation requires finite positive power SNR")
    x64 = x.double()
    means, max_gap = [], 0.0
    for noise in noises:
        # Keep the observation in double precision for the inversion. Only
        # the U-Net input is rounded to the inference dtype.
        z = noise.double()
        y = math.sqrt(s) * x64 + z
        noisy = y / math.sqrt(1.0 + s)
        eps_hat = torch.cat([
            model.predict_noise(v.to(model.dtype), float(unet_t))
            for v in noisy.split(1)
        ]).double()
        if eps_hat.shape != x64.shape:
            raise ValueError("Prediction and clean latent shapes differ")

        # This estimator depends only on the noisy observation and s.
        x_hat = (math.sqrt(1.0 + s) * noisy - eps_hat) / math.sqrt(s)
        errors = (x64 - x_hat).square().flatten(1).sum(1)

        # Independent algebraic check on every image. Never use the sampled
        # noise to construct x_hat. Sum coordinates before averaging images.
        alternate = (z - eps_hat).square().flatten(1).sum(1) / s
        torch.testing.assert_close(errors, alternate, atol=1e-8, rtol=1e-9)
        max_gap = max(max_gap, (errors - alternate).abs().max().item())
        means.append(errors.mean().item())
    if not np.isfinite(means).all():
        raise FloatingPointError(f"Nonfinite prediction error at t={unet_t}")
    return means, max_gap


@torch.no_grad()
def main():
    from lib.models.SD15 import SD15Model
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, default=Path("data/kodak"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--time-mode", choices=["diffc", "zero-based"], default="diffc",
                        help="Use fork conditioning t (default), or table index t-1.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42)
    model = SD15Model()
    x = encode_images(model, args.images)
    m0 = x.double().var(0, unbiased=False).sum().item()
    print(f"Population M(0) = {m0:.8f}  |  Step 4 reference = 13297.20871572")
    torch.save(x, args.out / "latents.pt")
    model.configure("", 0.0, 768, 512)
    model.unet.eval()
    print("U-Net time convention:", args.time_mode)
    x = x.to(model.device)
    # Independent draws across images and replicates. Reuse the same draws
    # at each SNR to reduce Monte Carlo noise in paired comparisons.
    rng = torch.Generator(device=x.device).manual_seed(43)
    noises = torch.randn((3, *x.shape), device=x.device, generator=rng)
    pairs = grid(model)
    # At s=0 the observation is independent of the latent. The optimal
    # constant under the empirical prior is the sample mean. No U-Net call.
    with (args.out / "zero_snr.csv").open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["s", "empirical_variance_sum", "images", "dimension"])
        writer.writerow([0, m0, len(x), x[0].numel()])

    output = args.out / "model_mse.csv"
    with output.open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["t", "s", "model_mse", "model_mse_over_M0",
                         "draw1", "draw2", "draw3", "unet_t", "max_abs_check_error"])
        for i, (t, s) in enumerate(pairs, 1):
            # DiffC looks up s at index t-1 but passes t to predict_noise.
            unet_t = t if args.time_mode == "diffc" else t - 1
            values, gap = estimate(model, x, noises, unet_t, s)
            risk = float(np.mean(values))
            writer.writerow([t, s, risk, risk / m0, *values, unet_t, gap])
            fp.flush()
            print(f"[{i:02d}/42] t={t:10.5f} s={s:12.6f} "
                  f"model MSE={risk:12.4f} ratio={risk/m0:.6f} check={gap:.2e}")
    print("Step 5 complete:", output)


if __name__ == "__main__":
    main()
