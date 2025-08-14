import os

import torch
from torch import Tensor
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Iterator
from PIL import Image
import matplotlib.pyplot as plt
from torchvision.transforms import v2, InterpolationMode


class PariedImageData(Dataset):  # 注意：类名拼写错误，应为 PairedImageData
    def __init__(self,
                 original_dir_path: str,
                 target_dir_path: str,
                 image_size: int,
                 batch_size: int,
                 ) -> None:
        self.original_dir_path = original_dir_path
        self.target_dir_path = target_dir_path
        self.image_size = image_size
        self.batch_size = batch_size
        self.transform = v2.Compose([
            v2.Resize((self.image_size, self.image_size), InterpolationMode.BILINEAR),
            v2.PILToTensor(),
            v2.ConvertImageDtype(torch.float32),
            # v2.Normalize([127.5], [127.5])
        ])
        # 按序读取对应的图片
        self.original_photo_paths = sorted([
            os.path.join(self.original_dir_path, photo_name)
            for photo_name in os.listdir(self.original_dir_path)
        ])
        self.target_photo_paths = sorted([
            os.path.join(self.target_dir_path, photo_name)
            for photo_name in os.listdir(self.target_dir_path)
        ])

    def __len__(self) -> int:
        return min(len(self.original_photo_paths), len(self.target_photo_paths))

    def read_image(self, original_photo_path: str, target_photo_path: str) -> Tuple[Tensor, Tensor]:
        origin = Image.open(original_photo_path).convert("L")
        target = Image.open(target_photo_path).convert("L")
        o_t = self.transform(origin)
        t_t = self.transform(target)
        return o_t, t_t

    def __getitem__(self, index: int) -> Tuple[Tensor, Tensor]:
        return self.read_image(self.original_photo_paths[index], self.target_photo_paths[index])

    # 可选：添加 __iter__ 显式支持迭代（虽然 Dataset 已默认支持）
    def __iter__(self) -> Iterator[Tuple[Tensor, Tensor]]:
        for i in range(len(self)):
            yield self[i]


if __name__ == "__main__":
    dataset = PariedImageData(
        original_dir_path="D:/0-nebula/dataset/archive/noisy",
        target_dir_path="D:/0-nebula/dataset/archive/groundTruth",
        image_size=256,
        batch_size=1,
    )
    print(len(dataset))
    dataloader = DataLoader(dataset, batch_size=dataset.batch_size, shuffle=False)

    for idx, (origin, target) in enumerate(dataloader):
        origin: Tensor = origin
        target: Tensor = target
        print(origin.shape, target.shape)

        # 将两个图像画在一起
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))

        # 反归一化以便正确显示图像
        origin_img = origin.squeeze().numpy() * 0.5 + 0.5
        target_img = target.squeeze().numpy() * 0.5 + 0.5

        axes[0].imshow(origin_img, cmap='gray')
        axes[0].set_title('Original (Noisy) Image')
        axes[0].axis('off')

        axes[1].imshow(target_img, cmap='gray')
        axes[1].set_title('Target (Ground Truth) Image')
        axes[1].axis('off')

        plt.tight_layout()
        plt.show()