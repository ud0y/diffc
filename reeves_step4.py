import torch
import numpy as np
from pathlib import Path
from PIL import Image
from torchvision.transforms import ToTensor
from lib.models.SD15 import SD15Model

torch.manual_seed(42)

print("GPU:", torch.cuda.get_device_name(0))

model = SD15Model()

# Step 1: Prepare Kodak latents
image_dir = Path("data/kodak")
image_paths = sorted(
    list(image_dir.glob("*.png")) +
    list(image_dir.glob("*.jpg"))
)

assert len(image_paths) == 24

latents = []

with torch.no_grad():
    for path in image_paths:
        image = Image.open(path).convert("RGB")

        if image.height > image.width:
            image = image.rotate(90, expand=True)

        image_tensor = ToTensor()(image).unsqueeze(0)
        latent = model.image_to_latent(image_tensor)

        latents.append(latent.float().cpu())

        print(path.name, latent.shape)

X = torch.cat(latents, dim=0)

print("\n===== STEP 1 =====")
print("Latent shape:", X.shape)
print("Dimension:", X[0].numel())

assert X.shape == (24, 4, 64, 96)

# Steps 2 and 3: Fractional timesteps and power SNR
print("\n===== STEPS 2 AND 3 =====")

for t in [1, 4.99, 5, 8.9, 10, 20, 100, 500, 1000]:
    snr = model.get_timestep_snr(t)
    power_snr = snr ** 2

    print(
        f"t={t:7.2f} | "
        f"SD SNR={snr.item():12.6f} | "
        f"Reeves SNR={power_snr.item():12.6f}"
    )

# Step 4: Total latent variance
X = X.double()

mean_latent = X.mean(dim=0)

M0 = (
    (X - mean_latent) ** 2
).flatten(1).sum(dim=1).mean()

print("\n===== STEP 4 =====")
print("M(0):", M0.item())

# Independent verification
M0_check = X.var(dim=0, unbiased=False).sum()

print("M(0) verification:", M0_check.item())

assert torch.allclose(M0, M0_check)

print("\nSteps 1-4 completed successfully.")
