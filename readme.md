### 代码运行
数据集来自：https://www.kaggle.com/competitions/carvana-image-masking-challenge/data

下载 train.zip 和 train_masks.zip，分出最后 48 张图作为验证集  
分别放在：  
data  
--train_images  
--train_masks  
--val_images  
--val_masks

文章: https://arxiv.org/abs/1505.04597

### 损失函数
loss_fn: 带权重图（weight map）的像素级二分类交叉熵（Weighted BCE）

公式如下：

$$
E = -\sum\_{x\in\Omega}w(x)\,
\left[ \hat{p}(x)\log(p(x)) + (1-\hat{p}(x))\log(1-p(x)) \right]
$$

为什么要用权重图？U-Net 的细胞分割任务存在两个主要挑战：  
(1) 类别不平衡：
背景像素远多于前景细胞 → 需要增加前景像素权重。  
(2) 分离紧挨着的细胞：
这类边界像素非常重要 → 权重最高。

因此：  
 • 背景像素：权重较低  
 • 细胞区域：权重大  
 • 细胞之间的狭窄边界：权重最大（论文的关键）

`BCEWithLogitsLoss` 实际上是：Sigmoid + BCE 的数值稳定版本  
实现权重图：  
`criterion = nn.BCEWithLogitsLoss(weight=weight_map)`  
`loss = criterion(pred, target)`

### U-Net适合的任务
U-Net 的结构特点：  
	•	Encoder（下采样）  
	•	Decoder（上采样）  
	•	Skip connections（跳跃连接）  

这种结构本质上是一种 多尺度特征融合网络，是一种形状。  
它常用于：  
	•	用作 分割网络：分割任务需要 dense prediction —— 对每个像素输出类别。U-Net的编码器提取高层语义，解码器恢复空间分辨率，跳跃连接确保低层细节不丢失，非常适合分割任务。  
	•	用作 扩散模型的去噪网络：在扩散模型中，U-Net 不再预测类别 mask，而是预测噪声（ε）或预测干净图像（x₀）`latent z + timestep t + prompt embedding`  
	•	用作 图像修复/重建网络  

![UNet结构](U-Net.png)
