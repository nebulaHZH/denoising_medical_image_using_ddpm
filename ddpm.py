import torch
import torch.nn.functional as F
from typing import Optional, Tuple
from torch import nn, Tensor
from config import Configs
from diffusion_unet import DFUNet
from scheduler import DDPMScheduler




class DDPM(nn.Module):
    def __init__(self, config: Configs) -> None:
        super().__init__()
        self.config = config
        self.scheduler = DDPMScheduler(config)
        self.model = DFUNet(
            ch_input=config.output_channel,  # MRI通道数
            ch_output=config.output_channel,
            condition_channels=config.input_channel,  # CT作为条件
            image_size=config.image_size,
            layers=config.layers,
        )
    def forward_diffusion(self, x: Tensor, ts: Tensor) -> Tuple[Tensor, Tensor]:
        noise = torch.randn_like(x)
        x_noisy = self.scheduler.add_noise(x, noise, ts)
        return x_noisy, noise
    def predict_noise(self, x: Tensor, ts: Tensor, condition: Optional[Tensor] = None) -> Tensor:
        return self.model(x, ts, condition=condition)

    def generate(self, image: Tensor) -> Tensor:
        x =  x = torch.randn_like(image).to(image.device)
        # 获取时间步序列（从T到1）
        timesteps = self.scheduler.inf_timesteps
        # 逐步去噪
        r = None
        for t in timesteps:
            # t_batch = torch.full((image.shape[0],), t.item(), device=image.device, dtype=torch.long)
            with torch.no_grad():
                predicted_noise = self.predict_noise(x, t[None].to(device=image.device), condition=image)
            x = self.scheduler.step(predicted_noise, t, x)
            # 每100个时间步存一次
            print(t)
            if t % 300 == 0:
                if r is None:
                    r = x
                else:
                    r = torch.concat([r, x], dim=0)
        return r

    def compute_loss(self, noisy: Tensor,clean: Tensor) -> dict[str, Tensor]:
        batch_size = clean.shape[0]
        timesteps = self.scheduler.sample_timesteps(batch_size)

        x_noisy_mri, noise_mri = self.forward_diffusion(clean, timesteps)
        predicted_noise_mri = self.predict_noise(x_noisy_mri, timesteps, condition=noisy)

        loss = F.mse_loss(noise_mri, predicted_noise_mri)
        return { "loss": loss}