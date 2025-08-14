import torch

from torch.utils.data import DataLoader
from tqdm import tqdm
from torch.optim.lr_scheduler import CosineAnnealingLR
from config import Configs
from ddpm import DDPM
from load import PariedImageData

config = Configs(
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    dir_a_path="D:/0-nebula/dataset/archive/noisy",
    dir_b_path="D:/0-nebula/dataset/archive/groundTruth",
    image_size=512,
    batch=1,
    epochs=50,
    lr=1e-4,
    clip=1.0,
    num_train_timesteps=1000,
    num_inference_timesteps=50,
    beta_start=0.0001,
    beta_end=0.005,
)

dataset = PariedImageData(
    original_dir_path=config.dir_a_path,
    target_dir_path=config.dir_b_path,
    image_size=512,
    batch_size=1,
)

dataloader = DataLoader(dataset, batch_size=dataset.batch_size, shuffle=False)

loss = {}

model = DDPM(config).to(config.device)
optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
scheduler_lr = CosineAnnealingLR(optimizer, T_max=config.epochs)
if __name__ == "__main__":
    model.train()
    for epoch in range(config.epochs):
        bar = tqdm(dataloader,total=len(dataset),desc=f"Epoch {epoch} / {config.epochs}")
        avg_loss = 0
        count = 0
        for (origin, target) in bar:
            optimizer.zero_grad()
            o = origin.to(config.device)
            t = target.to(config.device)
            loss = model.compute_loss(o, t)
            loss['loss'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            avg_loss = avg_loss + loss['loss'].detach().item()
            count = count + 1
            logs = {
                "Loss": f"{avg_loss / count:.4f}",
            }
            bar.set_postfix(logs)
        scheduler_lr.step()

    # 保存模型
    torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': loss,
        }, r"D:/0-nebula/dataset/checkpoints/" + str(config.epochs))
