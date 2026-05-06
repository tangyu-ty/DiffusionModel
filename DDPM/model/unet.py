import math

from sympy.abc import H
import torch
import torch.nn as nn


class TimeEmbedding(nn.Module):
    def __init__(self,
                 time_channels: int,) -> torch.Tensor:
            super().__init__()
            # time_channels == model_channels*4
            self.time_channels = time_channels

            self.linear_1 = nn.Linear(time_channels // 4, time_channels)
            self.act_1 = nn.SiLU()
            self.linear_2 = nn.Linear(time_channels, time_channels)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # d == model_channels //2 == time_channels //8
        d = self.time_channels // 8

        freq = torch.exp(-math.log(10000) / (d - 1) * torch.arange(d, device=t.device))

        # t.shape == (batch_size,) , frep.shape == (d, )

        # emb.shape == (batch_size,d)
        emb = t[:, None] * freq[None, :]
        emb = torch.cat([emb.sin(), emb.cos()], dim=-1)  # 修复：将张量放在列表中

        return self.linear_2(self.act_1(self.linear_1(emb)))


class ResidualBlock(nn.Module):
    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            time_channels: int,
            num_groups: int = 4,
            drop_out: float = 0.1,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.time_channels = time_channels
        self.num_groups = num_groups
        self.drop_out = drop_out

        self.norm_1 = nn.GroupNorm(num_groups, in_channels)
        self.act_1 = nn.SiLU()
        self.conv_1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)  # padding为1，就不变

        self.time_act = nn.SiLU()
        self.time_emb_proj = nn.Linear(time_channels, out_channels)

        self.norm_2 = nn.GroupNorm(num_groups, out_channels)
        self.act_2 = nn.SiLU()
        self.drop_out = nn.Dropout(drop_out)
        self.conv_2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)  # padding为1，就不变图像大小

        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)  # 残差网络如果不一致，就用1x1的映射
        else:
            self.shortcut = nn.Identity()  # 模型的原始输入，专门为残差网络设计的

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h = self.conv_1(self.act_1(self.norm_1(x)))
        # t.shape == (batch_size,time_channels)
        # x.shape == (batch_size,out_channels,height,width)

        h += self.time_emb_proj(self.time_act(t))[:, :, None, None]

        h = self.conv_2(self.drop_out(self.act_2(self.norm_2(h))))
        h = h + self.shortcut(x)
        return h


class AttentionBlock(nn.Module):
    def __init__(
            self,
            out_channels: int,
            num_heads: int = 1,
            d_k: int | None = None,
            num_groups: int = 32,
    ):
        super().__init__()
        self.out_channels = out_channels
        self.num_heads = num_heads
        if d_k is None:
            assert out_channels % num_heads == 0
            d_k = out_channels // num_heads
        self.d_k = d_k
        self.num_groups = num_groups

        self.norm = nn.GroupNorm(num_groups,
                                 out_channels)  # 如果 out_channels=256，num_groups=32，就是把 256 个通道分成 32 组，每组 8 个通道，在组内做归一化。

        # 以一张图片为例，一张彩色图片有 RGB 3个通道。但在深层神经网络中，一张图片会被提取出很多通道（比如 64 个、128 个、256 个通道特征图）。
        #
        # GroupNorm 的做法是：
        # 把这 256 个通道，平均分成几个组（Groups），比如分成 32 个组，每组 8 个通道。
        # 然后，在这 8 个通道内部，把所有像素点的值拿来算平均值和方差，进行标准化。

        self.input_proj = nn.Linear(out_channels, num_heads * d_k * 3)

        self.output = nn.Linear(num_heads * d_k, out_channels)
        self.scale = d_k**-0.5

    def forward(self, x: torch.Tensor, t: torch.Tensor | None = None) -> torch.Tensor:
        b, c, h, w = x.shape
        x_in = x

        x = self.norm(x)
        seq_len = h * w
        # b,c,h,w -> b,c,seq_len
        x = x.reshape(b, c, seq_len)

        # b,c,seq_len -> b,seq_len,c
        x = x.permute(0, 2, 1)  # (b,seq_len,c)

        # 这样就变成了注意力的序列的形式，就可以用qkv了。

        # b,seq_len,c -> b,seq_len,num_heads*d_k*3
        qkv: torch.Tensor = self.input_proj(x)

        # b,seq_len,num_heads*d_k*3 -> b,seq_len,num_heads,d_k*3
        # 把头拿出来
        qkv = qkv.reshape(b, seq_len, self.num_heads, self.d_k, 3)

        # b,seq_len,num_heads,d_k*3 -> b,seq_len,num_heads,d_k,3
        q, k, v = torch.chunk(qkv, 3, dim=-1)
        q = q.squeeze(-1)
        k = k.squeeze(-1)
        v = v.squeeze(-1)
        ###################### 简易版 注意力计算
        # q = q.permute(0, 2, 1, 3)
        # k = k.permute(0, 2, 1, 3)
        # v = v.permute(0, 2, 1, 3)
        # # 计算注意力分数
        #
        # attention_aggregated = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        # attention_aggregated = attention_aggregated.permute(0, 2, 1, 3)
        # attention_aggregated = attention_aggregated.reshape(b, seq_len, -1)
        ######################

        attention_scores: torch.Tensor = torch.einsum(("bihd,bjhd->bijh"), q, k) * self.scale
        # b,seq_len,seq_len,num_heads -> b,seq_len,seq_len,num_heads

        attention_weights = attention_scores.softmax(dim=-2)

        # b,seq_len,seq_len,num_heads, b,seq_len,num_heads,d_k -> b,seq_len,num_heads,d_k
        attention_aggregated = torch.einsum("bijh,bjhd->bihd", attention_weights, v)

        # b,seq_len,num_heads,d_k -> b,seq_len,num_heads*d_k
        attention_aggregated = attention_aggregated.reshape(b, seq_len, -1)

        # 注意力算完了，再来个FNN
        # b,seq_len,num_heads*d_k -> b,seq_len,out_channels
        res = self.output(attention_aggregated)

        # b,seq_len,out_channels -> b,out_channels,h,w
        res = res.permute(0, 2, 1).reshape(b, c, h, w)

        return res + x_in


class DownBlock(nn.Module):
    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            time_channels: int,
            is_attn: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.time_channels = time_channels
        self.is_attn = is_attn

        self.res_block = ResidualBlock(in_channels, out_channels, time_channels)
        if is_attn:
            self.attn = AttentionBlock(out_channels)
        else:
            self.attn = nn.Identity()

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        x = self.res_block(x, t)
        x = self.attn(x)
        return x


class UpBlock(nn.Module):
    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            time_channels: int,
            is_attn: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.time_channels = time_channels
        self.is_attn = is_attn

        self.res_block = ResidualBlock(in_channels, out_channels, time_channels)
        if is_attn:
            self.attn = AttentionBlock(out_channels)
        else:
            self.attn = nn.Identity()

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        x = self.res_block(x, t)
        x = self.attn(x)
        return x


class DownSample(nn.Module):
    def __init__(
            self,
            out_channels: int,
    ):
        super().__init__()
        self.out_channels = out_channels
        # H_new = (H_old +2*padding -kernel_size)//stride + 1
        self.conv = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1)  # 下采样,将特征图的分辨率减半

    def forward(self, x: torch.Tensor, t: torch.Tensor | None = None) -> torch.Tensor:
        return self.conv(x)


class UpSample(nn.Module):
    def __init__(
            self,
            out_channels: int,
    ):
        super().__init__()
        self.out_channels = out_channels
        self.out_channels = out_channels
        # H_new = (H_old -1) * stride-2 * padding + kernel_size + out_padding
        self.conv = nn.ConvTranspose2d(out_channels, out_channels, kernel_size=4, stride=2, padding=1)  # 上采样,将特征图的分辨率减半

        # H_out = (H_in - 1) * stride - 2*padding + kernel_size + output_padding
        # W_out = (W_in - 1) * stride - 2*padding + kernel_size + output_padding
        # 带入公式H_out = (H_in - 1) * 2 - 2*1 + 4 + 0 = 2*H_in - 2 - 2 + 4 = 2*H_in，刚好是放大两倍分辨率

    def forward(self, x: torch.Tensor, t: torch.Tensor | None = None) -> torch.Tensor:
        return self.conv(x)


class MiddleBlock(nn.Module):
    def __init__(
            self,
            out_channels: int,
            time_channels: int,
    ):
        super().__init__()
        self.out_channels = out_channels
        self.time_channels = time_channels

        self.res_1 = ResidualBlock(out_channels, out_channels, time_channels)
        self.attn = AttentionBlock(out_channels)
        self.res_2 = ResidualBlock(out_channels, out_channels, time_channels)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        x = self.res_1(x, t)
        x = self.attn(x)
        x = self.res_2(x, t)
        return x


class DDPMUnet(nn.Module):
    def __init__(
            self,
            img_channels: int,
            model_channels: int,
            channels_mults: list[int] = [1, 2, 2, 2],  # 向下出现4次，每次变成原来的1，2，2，2次
            is_attn: list[bool] = [False, False, False, False],  # 选择性使用注意力模块
            num_res_blocks: int = 2,  # 若干个通道增加与下采样模块的拼接
            num_groups: int = 32,
    ):
        super().__init__()
        self.img_channels = img_channels
        self.model_channels = model_channels
        self.channels_mults = channels_mults
        self.is_attn = is_attn
        self.num_res_blocks = num_res_blocks
        self.num_groups = num_groups
        self.time_channels = model_channels * 4

        # 一些网络层
        # 输入图像映射

        self.img_proj = nn.Conv2d(img_channels, model_channels, kernel_size=3, padding=1)

        # 时间嵌入
        self.time_embedding = TimeEmbedding(self.time_channels)

        # 通道增加与下采样
        self.down_blocks_num = len(self.channels_mults)
        self.down_blocks = nn.ModuleList()

        cur_channels = model_channels
        self.chanenls_stack = [cur_channels]
        for i in range(self.down_blocks_num):
            nxt_channels = cur_channels * self.channels_mults[i]

            for _ in range(self.num_res_blocks):
                self.down_blocks.append(
                    DownBlock(cur_channels, nxt_channels, time_channels=self.time_channels, is_attn=is_attn[i]))
                cur_channels = nxt_channels
                self.chanenls_stack.append(cur_channels)
            if i < self.down_blocks_num - 1:
                self.down_blocks.append(DownSample(cur_channels))

        self.middle_block = MiddleBlock(cur_channels, time_channels=self.time_channels)

        # 通道减少与上采样

        self.up_blocks = nn.ModuleList()
        for i in range(self.down_blocks_num - 1, -1, -1):
            if i < self.down_blocks_num - 1:
                cur_channels = self.chanenls_stack[-1]
                self.up_blocks.append(UpSample(cur_channels))

            for _ in range(self.num_res_blocks):
                cur_channels = self.chanenls_stack.pop()
                nxt_channels = self.chanenls_stack[-1]
                self.up_blocks.append(
                    UpBlock(cur_channels + cur_channels, nxt_channels, time_channels=self.time_channels))

        # 输出部分
        self.norm = nn.GroupNorm(num_groups=self.num_groups, num_channels=model_channels)
        self.act = nn.SiLU()
        self.conv = nn.Conv2d(model_channels, self.img_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        x = self.img_proj(x)
        t = self.time_embedding(t)
        h = [x]

        for down_block in self.down_blocks:
            if isinstance(down_block, DownSample):
                x = down_block(x, t)
            else:
                x = down_block(x, t)
                h.append(x)


        x = self.middle_block(x, t)


        for up_block in self.up_blocks:
            if isinstance(up_block, UpSample):
                x = up_block(x,t)
            else:
                s = h.pop()
                x = torch.cat((s, x), dim=1)
                x = up_block(x, t)

        x = self.conv(self.act(self.norm(x)))
        return x