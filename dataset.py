import os
from torch.utils.data import Dataset
import numpy as np
import cv2  # 使用 cv2 代替 PIL，速度更快


class CarvanaDataset(Dataset):

    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir  # 把参数 image_dir 保存到对象本身的属性 image_dir 中
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = os.listdir(image_dir)

    def __len__(self):  # 前后有__的方法，不需要手动调用，python会自动调用
        return len(self.images)

    def __getitem__(self, idx):  # 调用方法时你不需要传 self，Python 会自动传
        img_path = os.path.join(self.image_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.images[idx].replace(".jpg", "_mask.gif"))

        # 使用 cv2 读取图像，速度比 PIL 快
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # BGR 转 RGB

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
        mask[mask == 255.0] = 1.0

        if self.transform:
            # 可确保图像和掩码应用相同的变换（如旋转、翻转、缩放）
            augmentations = self.transform(image=image, mask=mask)  # 对图像和掩码进行增强
            image = augmentations["image"]
            mask = augmentations["mask"]

        return image, mask
