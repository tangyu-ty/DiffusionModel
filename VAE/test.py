import torch
from torchvision.utils import save_image
from model.VAE import Variable_AutoEncoder
import os

#seed = 0
#torch.manual_seed(seed)

def sample(epochsize: int, vae: Variable_AutoEncoder, device: torch.device) -> torch.Tensor:
    vae.eval()
    with torch.no_grad():
        for epoch in range(epochsize):
            z = torch.randn(1, 20, device=device)
            # code = VAE.Encoder(z)
            fakeimage = vae.Decoder(z)
            fakeimage = fakeimage.view(z.size(0), 1, 28, 28)
            # print("fakeimage.shape:",fakeimage.shape)
            save_image(fakeimage, os.path.join('./save_pic','image-{}.png'.format(epoch + 1)), nrow=8, normalize=True)

if __name__=="__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae = Variable_AutoEncoder(28*28, 28*28).to(device)
    vae.load_state_dict(torch.load("./model_ckpts/VAE.ckpt"))
    os.makedirs('./save_pic', exist_ok=True)
    sample(2, vae, device)

