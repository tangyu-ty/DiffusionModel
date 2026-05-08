import torch
import torchvision
from cryptography.x509 import name
from torch import nn, optim
from torchvision import datasets, transforms
from torchvision.utils import save_image
from torch.utils.data import DataLoader
from tqdm import tqdm

from model.VAE import Variable_AutoEncoder
import os



def train(epochs, dataloader, vae: Variable_AutoEncoder, device):
    vae.train()
    optimizer = torch.optim.AdamW(vae.parameters(), lr=1e-4)
    loss_fn = nn.MSELoss()
    for epoch in range(epochs):
        pbar = tqdm(dataloader, total=len(dataloader), desc=f'Epoch {epoch + 1}/{epochs}')
        total_loss = 0
        total_samples = 0
        for r_img in pbar:
            r_img = r_img[0].to(device)
            # 生成假图像
            fakeimage, m, sigma = vae(r_img)
            # 计算KL损失与MSE损失
            KLD = torch.sum(torch.exp(sigma) - (1 + sigma) + torch.pow(m, 2)) / (r_img.size(0)*28*28)
            # KLD = torch.sum(torch.exp(sigma) - (1 + sigma) + torch.pow(m, 2))
            # 此公式是直接根据KL Div公式化简，两个分布分别是(0-1)分布与(m,sigma)分布
            # 最后根据像素点与样本批次求平均，既realimage.size(0)*28*28
            # KLD = torch.nn.functional.kl_div(m, sigma, reduction='batchmean')
            # KLD = -0.5 * torch.sum(1 + sigma - m.pow(2) - sigma.exp())

            # 计算均方差损失
            MSE = loss_fn(fakeimage, r_img)
            # MSE = torch.sum(torch.pow(fakeimage - realimage, 2)) / (realimage.size(0)*28*28)
            # 总的损失函数
            loss = MSE + KLD
            total_loss+=loss.item()
            total_samples += r_img.shape[0]
            # 更新参数
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            pbar.set_postfix(total_loss=total_loss/total_samples,MSE=MSE.item(), KLD=KLD.item())
        # 生成图像
    print(f"Epoch {epoch + 1}/{epochs} finshed， avg_loss: {total_loss / total_samples:.4f}")

if __name__ == '__main__':
    transform = transforms.Compose([
        transforms.Resize((28, 28)),  # 28x28 -> 32x32
        transforms.ToTensor(),  # PIL Image -> Tensor，并归一化到 [0, 1]
    ])

    dataset = datasets.MNIST(root="./data", train=True, transform=transform, download=True)
    dataloader = DataLoader(dataset=dataset, batch_size=64, shuffle=True, num_workers=0)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # 定义并导入网络结构
    VAE = Variable_AutoEncoder(input_dim=28*28, output_dim=28*28)
    VAE = VAE.to(device)
    train(2, dataloader, VAE, device)
    os.makedirs("./model_ckpts", exist_ok=True)
    torch.save(VAE.state_dict(), './model_ckpts/VAE.ckpt')


