import os

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import torch
from torch import nn

from torch.utils.data import DataLoader
from typing import Any

from datasets import load_dataset_builder
from torchvision.transforms import Compose, ToTensor
from torchvision import datasets, transforms

from tqdm import tqdm

from model.unet import DDPMUnet
from model.ddpm import DDPM


def train(epochs: int, dataloader: DataLoader[Any], ddpm: DDPM, device: torch.device):
    ddpm.train()
    optimizer = torch.optim.AdamW(ddpm.parameters(), lr=1e-4)
    loss_fn = nn.MSELoss()

    for epoch in range(epochs):
        pbar = tqdm(dataloader, total=len(dataloader), desc=f'Epoch {epoch + 1}/{epochs}')
        total_loss = 0
        total_samples = 0
        for x_0 in pbar:
            x_0: torch.Tensor = x_0[0].to(device)  # [img,label]
            t = torch.randint(0, ddpm.timestep, (x_0.shape[0],), device=device)  # torch.randint(a, b, shape)
            eps = torch.rand_like(x_0)
            x_t = ddpm.q_sample(x_0, t, eps)
            eps_theta = ddpm.eps_model(x_t, t)
            loss: torch.Tensor = loss_fn(eps_theta, eps)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            total_samples += x_0.shape[0]
            # pbar.set_postfix(f"avg_loss:{total_loss / total_samples:.4f}, batch_loss:{loss.item():.4f}")
            pbar.set_postfix(avg_loss=total_loss / total_samples, batch_loss=loss.item())

    print(f"Epoch {epoch + 1}/{epochs} finshed， avg_loss: {total_loss / total_samples:.4f}")


if __name__ == '__main__':
    # 用 Compose 把多个 transform 串起来，顺序是从上到下执行
    # Resize(32, 32) 必须放在 ToTensor() 前面，因为 Resize 接受的是 PIL Image
    transform = transforms.Compose([
        transforms.Resize((32, 32)),  # 28x28 -> 32x32
        transforms.ToTensor(),  # PIL Image -> Tensor，并归一化到 [0, 1]
    ])

    dataset = datasets.MNIST(root="./data", train=True, transform=transform, download=True)
    dataloader = DataLoader(dataset=dataset, batch_size=1, shuffle=True, num_workers=0)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    ddpm_unet = DDPMUnet(1, 64).to(device)
    ddpm = DDPM(1000, ddpm_unet).to(device)

    ddpm.to(device)

    train(5, dataloader, ddpm, device)
    os.makedirs("./model_ckpts", exist_ok=True)
    torch.save(ddpm.state_dict(), './model_ckpts/ddpm.pth')
