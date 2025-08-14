# 画图函数

from matplotlib import  pyplot as plt
from typing import Optional
import torchvision.utils as vutils
import torch
import os


def disply_images(images: torch.Tensor , save_dir: Optional[str] = None ,row_num: int = 2, title: Optional[str] = None)->None:
    """画出图像，images的维度是[num,c,w,h],图片在第一维拼接"""
    grid = vutils.make_grid(images, nrow=row_num, normalize=True, scale_each=True)
    plt.figure(figsize=(10, 5))
    plt.title(title, fontsize=10)
    plt.imshow(grid.cpu().permute(1, 2, 0))
    plt.title("Real CT (Left) and Real MRI (Right)")
    plt.axis("off")
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)  # 确保目录存在
        plt.savefig(os.path.join(save_dir, title + ".png"))
    else:
        plt.show()
    plt.close()  # 添加这一行来关闭图形