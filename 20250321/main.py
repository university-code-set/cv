import cv2
import numpy
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim


image = cv2.imread("./test.jpg")

gauss = numpy.random.normal(0, 25, image.shape).astype(numpy.uint8)
noisy_image = cv2.add(image, gauss)
# 添加椒盐噪声
prob = 0.05
mask = numpy.random.choice([0, 1, 2], size=image.shape, p=[1 - prob, prob / 2, prob / 2])
noisy_image[mask == 1] = 255  # 盐噪声
noisy_image[mask == 2] = 0  # 椒噪声

mean_filtered = cv2.blur(noisy_image, (5, 5))

# 高斯滤波（σ=1.0和σ=3.0，5x5核）
gauss1 = cv2.GaussianBlur(noisy_image, (5, 5), 1.0)
gauss3 = cv2.GaussianBlur(noisy_image, (5, 5), 3.0)

# 中值滤波（5x5核）
median_filtered = cv2.medianBlur(noisy_image, 5)

# 双边滤波（d=9, sigmaColor=75, sigmaSpace=75）
bilateral = cv2.bilateralFilter(noisy_image, d=9, sigmaColor=75, sigmaSpace=75)


def evaluate_filter(filtered):
    p = psnr(image, filtered)
    s = ssim(image, filtered, channel_axis=-1)
    return p, s

# 对每个滤波结果评估
results = {
    "Mean": evaluate_filter(mean_filtered),
    "Gauss (σ=1)": evaluate_filter(gauss1),
    "Gauss (σ=3)": evaluate_filter(gauss3),
    "Median": evaluate_filter(median_filtered),
    "Bilateral": evaluate_filter(bilateral)
}

# 打印结果
print("| 滤波方法      | PSNR  | SSIM  |")
print("|--------------|-------|-------|")
for name, (p, s) in results.items():
    print(f"| {name:12} | {p:.2f} | {s:.4f} |")