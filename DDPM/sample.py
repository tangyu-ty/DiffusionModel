import os

from torchvision import transforms
from tqdm import tqdm

from model.ddpm import DDPM
import torch

from model.unet import DDPMUnet


def sample(nums_samples: int, ddpm: DDPM, device: torch.device) -> torch.Tensor:
    ddpm.eval()
    with torch.no_grad():
        x_t = torch.randn((nums_samples, 1, 32, 32), device=device) #标准高斯的采样
        for t in tqdm(range(ddpm.timestep-1,-1,-1),desc="Sampling"):
            if t>0:
                z = torch.randn_like(x_t,device=device)
            else:
                z = torch.zeros_like(x_t,device=device)
            t_tensor = torch.full((nums_samples,), t, device=device)
            x_t = ddpm.p_sample(x_t,t_tensor,z)
        x_t = x_t.clamp(0,1)
        transform = transforms.ToPILImage()
        img_list = []
        for i in range(nums_samples):
            img = transform(x_t[i].cpu())
            img_list.append(img)
        return img_list



if __name__=="__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ddpm_unet = DDPMUnet(1, 64).to(device)
    ddpm = DDPM(1000, ddpm_unet).to(device)
    ddpm.load_state_dict(torch.load("./model_ckpts/ddpm.pth"))
    image_list = sample(2, ddpm, device)
    print(len(image_list))

    # 创建保存目录
    os.makedirs('./save_pic', exist_ok=True)

    # 保存图片
    for i, img in enumerate(image_list):
        img_path = os.path.join('./save_pic', f"sample_{i+1}.png")
        img.save(img_path)
        print(f"图片已保存: {img_path}")