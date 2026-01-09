"""
Swin Transformer
Swin Transformer 模型实现

A PyTorch implementation of: "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows"
PyTorch 实现论文: "Swin Transformer: 使用移位窗口的层次化视觉Transformer"

Paper / 论文: https://arxiv.org/pdf/2103.14030
Official Code / 官方代码: https://github.com/microsoft/Swin-Transformer
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
import numpy as np
from typing import Optional


def drop_path_f(x: torch.Tensor, drop_prob: float = 0., training: bool = False) -> torch.Tensor:
    """
    Drop paths (Stochastic Depth) per sample when applied in main path of residual blocks.
    随机深度：在残差块主路径中按样本丢弃路径
    
    Args:
        x: Input tensor / 输入张量
        drop_prob: Drop probability / 丢弃概率
        training: Whether in training mode / 是否为训练模式
    
    Returns:
        Output tensor / 输出张量
    """
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    # Work with different dim tensors, not just 2D ConvNets
    # 适用于不同维度的张量，不仅仅是2D卷积网络
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # Binarize / 二值化
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    """
    Drop paths (Stochastic Depth) per sample when applied in main path of residual blocks.
    随机深度模块：在残差块主路径中按样本丢弃路径
    """
    def __init__(self, drop_prob: float = None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return drop_path_f(x, self.drop_prob, self.training)


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """
    Partition feature map into non-overlapping windows.
    将特征图划分为不重叠的窗口
    
    Args:
        x: Input tensor (B, H, W, C) / 输入张量
        window_size: Window size (M) / 窗口大小

    Returns:
        windows: (num_windows*B, window_size, window_size, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    # permute: [B, H//M, M, W//M, M, C] -> [B, H//M, W//M, M, M, C]
    # view: [B, H//M, W//M, M, M, C] -> [B*num_windows, M, M, C]
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows: torch.Tensor, window_size: int, H: int, W: int) -> torch.Tensor:
    """
    Reverse window partition to feature map.
    将窗口还原为特征图
    
    Args:
        windows: (num_windows*B, window_size, window_size, C)
        window_size: Window size (M) / 窗口大小
        H: Height of image / 图像高度
        W: Width of image / 图像宽度

    Returns:
        x: (B, H, W, C)
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    # view: [B*num_windows, M, M, C] -> [B, H//M, W//M, M, M, C]
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    # permute: [B, H//M, W//M, M, M, C] -> [B, H//M, M, W//M, M, C]
    # view: [B, H//M, M, W//M, M, C] -> [B, H, W, C]
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class PatchEmbed(nn.Module):
    """
    2D Image to Patch Embedding.
    2D图像转换为Patch嵌入
    
    Args:
        patch_size: Patch size / Patch大小
        in_c: Number of input channels / 输入通道数
        embed_dim: Embedding dimension / 嵌入维度
        norm_layer: Normalization layer / 归一化层
    """
    def __init__(self, patch_size: int = 4, in_c: int = 3, embed_dim: int = 96, norm_layer=None):
        super().__init__()
        self.patch_size = (patch_size, patch_size)
        self.in_chans = in_c
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x: torch.Tensor) -> tuple:
        _, _, H, W = x.shape

        # Padding if H, W not divisible by patch_size
        # 如果H、W不能被patch_size整除，需要进行padding
        pad_input = (H % self.patch_size[0] != 0) or (W % self.patch_size[1] != 0)
        if pad_input:
            # Pad: (W_left, W_right, H_top, H_bottom, C_front, C_back)
            x = F.pad(x, (0, self.patch_size[1] - W % self.patch_size[1],
                          0, self.patch_size[0] - H % self.patch_size[0],
                          0, 0))

        # Downsample by patch_size / 下采样patch_size倍
        x = self.proj(x)
        _, _, H, W = x.shape
        # flatten: [B, C, H, W] -> [B, C, HW]
        # transpose: [B, C, HW] -> [B, HW, C]
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, H, W


class PatchMerging(nn.Module):
    """
    Patch Merging Layer.
    Patch合并层：用于下采样，将相邻的2x2 patch合并
    
    Args:
        dim: Number of input channels / 输入通道数
        norm_layer: Normalization layer / 归一化层
    """
    def __init__(self, dim: int, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """
        Args:
            x: Input tensor (B, H*W, C) / 输入张量
            H: Height / 高度
            W: Width / 宽度
        """
        B, L, C = x.shape
        assert L == H * W, "Input feature has wrong size / 输入特征尺寸错误"

        x = x.view(B, H, W, C)

        # Padding if H, W not divisible by 2
        # 如果H、W不能被2整除，需要进行padding
        pad_input = (H % 2 == 1) or (W % 2 == 1)
        if pad_input:
            x = F.pad(x, (0, 0, 0, W % 2, 0, H % 2))

        # Sample 2x2 patches / 采样2x2的patch
        x0 = x[:, 0::2, 0::2, :]  # [B, H/2, W/2, C]
        x1 = x[:, 1::2, 0::2, :]  # [B, H/2, W/2, C]
        x2 = x[:, 0::2, 1::2, :]  # [B, H/2, W/2, C]
        x3 = x[:, 1::2, 1::2, :]  # [B, H/2, W/2, C]
        x = torch.cat([x0, x1, x2, x3], -1)  # [B, H/2, W/2, 4*C]
        x = x.view(B, -1, 4 * C)  # [B, H/2*W/2, 4*C]

        x = self.norm(x)
        x = self.reduction(x)  # [B, H/2*W/2, 2*C]
        return x


class Mlp(nn.Module):
    """
    MLP module as used in Vision Transformer.
    MLP模块，用于Vision Transformer
    
    Args:
        in_features: Input features / 输入特征数
        hidden_features: Hidden features / 隐藏层特征数
        out_features: Output features / 输出特征数
        act_layer: Activation layer / 激活函数层
        drop: Dropout rate / Dropout比率
    """
    def __init__(self, in_features: int, hidden_features: int = None, 
                 out_features: int = None, act_layer=nn.GELU, drop: float = 0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x



class WindowAttention(nn.Module):
    """
    Window based multi-head self attention (W-MSA) module with relative position bias.
    基于窗口的多头自注意力模块，带有相对位置偏置
    
    Supports both shifted and non-shifted window.
    支持移位和非移位窗口
    
    Args:
        dim: Number of input channels / 输入通道数
        window_size: Window size [height, width] / 窗口大小
        num_heads: Number of attention heads / 注意力头数
        qkv_bias: Add learnable bias to Q, K, V / 是否为QKV添加可学习偏置
        attn_drop: Attention dropout rate / 注意力dropout比率
        proj_drop: Output projection dropout rate / 输出投影dropout比率
    """
    def __init__(self, dim: int, window_size: tuple, num_heads: int, 
                 qkv_bias: bool = True, attn_drop: float = 0., proj_drop: float = 0.):
        super().__init__()
        self.dim = dim
        self.window_size = window_size  # [Mh, Mw]
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # Relative position bias table / 相对位置偏置表
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))

        # Get pair-wise relative position index / 获取成对的相对位置索引
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing="ij"))  # [2, Mh, Mw]
        coords_flatten = torch.flatten(coords, 1)  # [2, Mh*Mw]
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # [2, Mh*Mw, Mh*Mw]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # [Mh*Mw, Mh*Mw, 2]
        relative_coords[:, :, 0] += self.window_size[0] - 1  # Shift to start from 0
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)  # [Mh*Mw, Mh*Mw]
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        nn.init.trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: Input features (num_windows*B, Mh*Mw, C) / 输入特征
            mask: Attention mask (num_windows, Wh*Ww, Wh*Ww) or None / 注意力掩码
        """
        B_, N, C = x.shape
        # qkv: [B*nW, N, 3*C] -> [B*nW, N, 3, nH, C//nH] -> [3, B*nW, nH, N, C//nH]
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        # Attention: Q @ K^T / sqrt(d) / 注意力计算
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        # Add relative position bias / 添加相对位置偏置
        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        # Apply mask for shifted window attention / 应用移位窗口注意力掩码
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)

        # Output: Attention @ V / 输出计算
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SwinTransformerBlock(nn.Module):
    """
    Swin Transformer Block.
    Swin Transformer 块
    
    Args:
        dim: Number of input channels / 输入通道数
        num_heads: Number of attention heads / 注意力头数
        window_size: Window size / 窗口大小
        shift_size: Shift size for SW-MSA / SW-MSA的移位大小
        mlp_ratio: Ratio of MLP hidden dim to embedding dim / MLP隐藏层维度与嵌入维度的比率
        qkv_bias: Add learnable bias to Q, K, V / 是否为QKV添加偏置
        drop: Dropout rate / Dropout比率
        attn_drop: Attention dropout rate / 注意力dropout比率
        drop_path: Stochastic depth rate / 随机深度比率
        act_layer: Activation layer / 激活函数层
        norm_layer: Normalization layer / 归一化层
    """
    def __init__(self, dim: int, num_heads: int, window_size: int = 7, shift_size: int = 0,
                 mlp_ratio: float = 4., qkv_bias: bool = True, drop: float = 0., 
                 attn_drop: float = 0., drop_path: float = 0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        assert 0 <= self.shift_size < self.window_size, "shift_size must be in [0, window_size)"

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=(self.window_size, self.window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor]) -> torch.Tensor:
        H, W = self.H, self.W
        B, L, C = x.shape
        assert L == H * W, "Input feature has wrong size / 输入特征尺寸错误"

        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        # Pad feature maps to multiples of window size
        # 将特征图填充到窗口大小的整数倍
        pad_l = pad_t = 0
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        x = F.pad(x, (0, 0, pad_l, pad_r, pad_t, pad_b))
        _, Hp, Wp, _ = x.shape

        # Cyclic shift / 循环移位
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x
            attn_mask = None

        # Partition windows / 划分窗口
        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)

        # W-MSA/SW-MSA
        attn_windows = self.attn(x_windows, mask=attn_mask)

        # Merge windows / 合并窗口
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, Hp, Wp)

        # Reverse cyclic shift / 反向循环移位
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x

        # Remove padding / 移除填充
        if pad_r > 0 or pad_b > 0:
            x = x[:, :H, :W, :].contiguous()

        x = x.view(B, H * W, C)

        # FFN with residual / 带残差的FFN
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x



class BasicLayer(nn.Module):
    """
    A basic Swin Transformer layer for one stage.
    Swin Transformer的基本层，对应一个stage
    
    Args:
        dim: Number of input channels / 输入通道数
        depth: Number of blocks / 块的数量
        num_heads: Number of attention heads / 注意力头数
        window_size: Local window size / 局部窗口大小
        mlp_ratio: Ratio of MLP hidden dim to embedding dim / MLP隐藏层维度比率
        qkv_bias: Add learnable bias to Q, K, V / 是否为QKV添加偏置
        drop: Dropout rate / Dropout比率
        attn_drop: Attention dropout rate / 注意力dropout比率
        drop_path: Stochastic depth rate / 随机深度比率
        norm_layer: Normalization layer / 归一化层
        downsample: Downsample layer at the end / 末尾的下采样层
        use_checkpoint: Whether to use gradient checkpointing / 是否使用梯度检查点
    """
    def __init__(self, dim: int, depth: int, num_heads: int, window_size: int,
                 mlp_ratio: float = 4., qkv_bias: bool = True, drop: float = 0., 
                 attn_drop: float = 0., drop_path: float = 0., norm_layer=nn.LayerNorm, 
                 downsample=None, use_checkpoint: bool = False):
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.window_size = window_size
        self.use_checkpoint = use_checkpoint
        self.shift_size = window_size // 2

        # Build blocks / 构建块
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(
                dim=dim, num_heads=num_heads, window_size=window_size,
                shift_size=0 if (i % 2 == 0) else self.shift_size,
                mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, drop=drop, attn_drop=attn_drop,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer)
            for i in range(depth)])

        # Patch merging layer / Patch合并层
        self.downsample = downsample(dim=dim, norm_layer=norm_layer) if downsample else None

    def create_mask(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """
        Create attention mask for SW-MSA.
        为SW-MSA创建注意力掩码
        """
        # Ensure Hp and Wp are multiples of window_size
        # 确保Hp和Wp是window_size的整数倍
        Hp = int(np.ceil(H / self.window_size)) * self.window_size
        Wp = int(np.ceil(W / self.window_size)) * self.window_size
        
        img_mask = torch.zeros((1, Hp, Wp, 1), device=x.device)
        h_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        w_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1

        mask_windows = window_partition(img_mask, self.window_size)
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        return attn_mask

    def forward(self, x: torch.Tensor, H: int, W: int) -> tuple:
        attn_mask = self.create_mask(x, H, W)
        for blk in self.blocks:
            blk.H, blk.W = H, W
            if not torch.jit.is_scripting() and self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x, attn_mask)
            else:
                x = blk(x, attn_mask)
        
        if self.downsample is not None:
            x = self.downsample(x, H, W)
            H, W = (H + 1) // 2, (W + 1) // 2
        return x, H, W


class SwinTransformer(nn.Module):
    """
    Swin Transformer main model.
    Swin Transformer 主模型
    
    A PyTorch implementation of: "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows"
    论文实现: "Swin Transformer: 使用移位窗口的层次化视觉Transformer"
    
    Args:
        patch_size: Patch size / Patch大小
        in_chans: Number of input image channels / 输入图像通道数
        num_classes: Number of classes for classification / 分类类别数
        embed_dim: Patch embedding dimension / Patch嵌入维度
        depths: Depth of each Swin Transformer stage / 每个stage的深度
        num_heads: Number of attention heads in different layers / 不同层的注意力头数
        window_size: Window size / 窗口大小
        mlp_ratio: Ratio of MLP hidden dim to embedding dim / MLP隐藏层维度比率
        qkv_bias: Add learnable bias to Q, K, V / 是否为QKV添加偏置
        drop_rate: Dropout rate / Dropout比率
        attn_drop_rate: Attention dropout rate / 注意力dropout比率
        drop_path_rate: Stochastic depth rate / 随机深度比率
        norm_layer: Normalization layer / 归一化层
        patch_norm: Add normalization after patch embedding / Patch嵌入后是否添加归一化
        use_checkpoint: Whether to use gradient checkpointing / 是否使用梯度检查点
    """
    def __init__(self, patch_size: int = 4, in_chans: int = 3, num_classes: int = 1000,
                 embed_dim: int = 96, depths: tuple = (2, 2, 6, 2), num_heads: tuple = (3, 6, 12, 24),
                 window_size: int = 7, mlp_ratio: float = 4., qkv_bias: bool = True,
                 drop_rate: float = 0., attn_drop_rate: float = 0., drop_path_rate: float = 0.1,
                 norm_layer=nn.LayerNorm, patch_norm: bool = True, use_checkpoint: bool = False, **kwargs):
        super().__init__()

        self.num_classes = num_classes
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.patch_norm = patch_norm
        # Stage4 output channels / Stage4输出通道数
        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
        self.mlp_ratio = mlp_ratio

        # Split image into non-overlapping patches / 将图像分割为不重叠的patch
        self.patch_embed = PatchEmbed(
            patch_size=patch_size, in_c=in_chans, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        self.pos_drop = nn.Dropout(p=drop_rate)

        # Stochastic depth decay rule / 随机深度衰减规则
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        # Build layers / 构建层
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = BasicLayer(
                dim=int(embed_dim * 2 ** i_layer),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=self.mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,
                use_checkpoint=use_checkpoint)
            self.layers.append(layer)

        self.norm = norm_layer(self.num_features)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(self.num_features, num_classes) if num_classes > 0 else nn.Identity()

        self.apply(self._init_weights)

    def _init_weights(self, m):
        """Initialize weights / 初始化权重"""
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Patch embedding / Patch嵌入
        x, H, W = self.patch_embed(x)
        x = self.pos_drop(x)

        # Transformer stages / Transformer阶段
        for layer in self.layers:
            x, H, W = layer(x, H, W)

        x = self.norm(x)  # [B, L, C]
        x = self.avgpool(x.transpose(1, 2))  # [B, C, 1]
        x = torch.flatten(x, 1)
        x = self.head(x)
        return x


# ============================================================================
# Model Variants / 模型变体
# ============================================================================

def swin_tiny_patch4_window7_224(num_classes: int = 1000, **kwargs) -> SwinTransformer:
    """
    Swin-Tiny model (ImageNet-1K pretrained).
    Swin-Tiny 模型（ImageNet-1K 预训练）
    
    Pretrained weights / 预训练权重:
    https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_tiny_patch4_window7_224.pth
    """
    return SwinTransformer(
        in_chans=3, patch_size=4, window_size=7, embed_dim=96,
        depths=(2, 2, 6, 2), num_heads=(3, 6, 12, 24),
        num_classes=num_classes, **kwargs)


def swin_small_patch4_window7_224(num_classes: int = 1000, **kwargs) -> SwinTransformer:
    """
    Swin-Small model (ImageNet-1K pretrained).
    Swin-Small 模型（ImageNet-1K 预训练）
    
    Pretrained weights / 预训练权重:
    https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_small_patch4_window7_224.pth
    """
    return SwinTransformer(
        in_chans=3, patch_size=4, window_size=7, embed_dim=96,
        depths=(2, 2, 18, 2), num_heads=(3, 6, 12, 24),
        num_classes=num_classes, **kwargs)


def swin_base_patch4_window7_224(num_classes: int = 1000, **kwargs) -> SwinTransformer:
    """
    Swin-Base model (ImageNet-1K pretrained, 224x224).
    Swin-Base 模型（ImageNet-1K 预训练，224x224）
    
    Pretrained weights / 预训练权重:
    https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_base_patch4_window7_224.pth
    """
    return SwinTransformer(
        in_chans=3, patch_size=4, window_size=7, embed_dim=128,
        depths=(2, 2, 18, 2), num_heads=(4, 8, 16, 32),
        num_classes=num_classes, **kwargs)


def swin_base_patch4_window12_384(num_classes: int = 1000, **kwargs) -> SwinTransformer:
    """
    Swin-Base model (ImageNet-1K pretrained, 384x384).
    Swin-Base 模型（ImageNet-1K 预训练，384x384）
    
    Pretrained weights / 预训练权重:
    https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_base_patch4_window12_384.pth
    """
    return SwinTransformer(
        in_chans=3, patch_size=4, window_size=12, embed_dim=128,
        depths=(2, 2, 18, 2), num_heads=(4, 8, 16, 32),
        num_classes=num_classes, **kwargs)


def swin_base_patch4_window7_224_in22k(num_classes: int = 21841, **kwargs) -> SwinTransformer:
    """
    Swin-Base model (ImageNet-22K pretrained, 224x224).
    Swin-Base 模型（ImageNet-22K 预训练，224x224）
    
    Pretrained weights / 预训练权重:
    https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_base_patch4_window7_224_22k.pth
    """
    return SwinTransformer(
        in_chans=3, patch_size=4, window_size=7, embed_dim=128,
        depths=(2, 2, 18, 2), num_heads=(4, 8, 16, 32),
        num_classes=num_classes, **kwargs)


def swin_base_patch4_window12_384_in22k(num_classes: int = 21841, **kwargs) -> SwinTransformer:
    """
    Swin-Base model (ImageNet-22K pretrained, 384x384).
    Swin-Base 模型（ImageNet-22K 预训练，384x384）
    
    Pretrained weights / 预训练权重:
    https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_base_patch4_window12_384_22k.pth
    """
    return SwinTransformer(
        in_chans=3, patch_size=4, window_size=12, embed_dim=128,
        depths=(2, 2, 18, 2), num_heads=(4, 8, 16, 32),
        num_classes=num_classes, **kwargs)


def swin_large_patch4_window7_224_in22k(num_classes: int = 21841, **kwargs) -> SwinTransformer:
    """
    Swin-Large model (ImageNet-22K pretrained, 224x224).
    Swin-Large 模型（ImageNet-22K 预训练，224x224）
    
    Pretrained weights / 预训练权重:
    https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_large_patch4_window7_224_22k.pth
    """
    return SwinTransformer(
        in_chans=3, patch_size=4, window_size=7, embed_dim=192,
        depths=(2, 2, 18, 2), num_heads=(6, 12, 24, 48),
        num_classes=num_classes, **kwargs)


def swin_large_patch4_window12_384_in22k(num_classes: int = 21841, **kwargs) -> SwinTransformer:
    """
    Swin-Large model (ImageNet-22K pretrained, 384x384).
    Swin-Large 模型（ImageNet-22K 预训练，384x384）
    
    Pretrained weights / 预训练权重:
    https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_large_patch4_window12_384_22k.pth
    """
    return SwinTransformer(
        in_chans=3, patch_size=4, window_size=12, embed_dim=192,
        depths=(2, 2, 18, 2), num_heads=(6, 12, 24, 48),
        num_classes=num_classes, **kwargs)
