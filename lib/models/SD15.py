from lib.models.SD import SDModel
import torch
import os


class SD15Model(SDModel):
    def __init__(self, device="cuda", dtype=torch.float16):

        local_path = os.path.expanduser("~/models/SD1.5")

        model_id = os.environ.get(
            "DIFFC_SD15",
            local_path if os.path.isdir(local_path)
            else "runwayml/stable-diffusion-v1-5"
        )

        super().__init__(
            model_id=model_id,
            device=device,
            dtype=dtype
        )

    def _get_noise_pred(
        self, latent_model_input, timestep, encoder_hidden_states
    ):
        return self.unet(
            latent_model_input,
            timestep,
            encoder_hidden_states=encoder_hidden_states
        ).sample
