# 实验一
# from ultralytics import YOLO
#
# model = YOLO()
# model.predict('./zidane.jpg')

# 实验二
# import cv2
# import matplotlib.pyplot as plt
#
#
# image = cv2.imread('bailu.png')
# # 转换为灰度图像(提高检测效率)
# gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
#
# # 2. 加载Haar特征检测器
# # 使用OpenCV自带的预训练Haar级联分类器
# face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
# # 3. 进行人脸检测
# faces = face_cascade.detectMultiScale(
#     gray,
#     scaleFactor=1.1,  # 图像缩放因子
#     minNeighbors=5,  # 检测结果的邻域数目
#     minSize=(30, 30)  # 最小人脸尺寸
# )
# # 4. 结果可视化
# for (x, y, w, h) in faces:
#     # 在原始彩色图像上绘制矩形框
#     cv2.rectangle(image, (x, y), (x + w, y + h), (255, 0, 0), 2)
# # 使用matplotlib显示结果(将BGR转换为RGB)
# plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
# plt.show()


# 实验三
import numpy as np
import dlib
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt


# 1. 准备数据：加载测试图片
image = Image.open("bailu.png")

# 2. 加载HOG特征检测器
# 使用dlib内置的HOG人脸检测器
detector = dlib.get_frontal_face_detector()

# 将PIL图像转换为numpy数组供dlib使用
img_array = np.array(image)

if img_array.ndim == 3 and img_array.shape[2] == 4:
    img_array = img_array[:, :, :3]  # 去除alpha通道
elif img_array.ndim == 2:
    # 如果是灰度图，转换为RGB
    img_array = np.stack([img_array] * 3, axis=2)

# 3. 进行人脸检测
# 第二个参数1表示上采样一次，可以检测更多的人脸
dets = detector(img_array, 1)

print(f"检测到 {len(dets)} 张人脸")

# 4. 结果可视化
draw = ImageDraw.Draw(image)

for i, d in enumerate(dets):
    # 绘制人脸框
    draw.rectangle([(d.left(), d.top()), (d.right(), d.bottom())],
                   outline=(0, 255, 0), width=2)

    # 标注人脸序号
    draw.text((d.left(), d.top() - 20), f"Face {i + 1}", fill=(255, 0, 0))

# 显示结果
plt.imshow(image)
plt.show()


if dets is not None:
    print("检测到的人脸位置坐标:")
    for i, d in enumerate(dets, 1):
        print(f"人脸 {i}: 左={d.left()}, 上={d.top()}, 右={d.right()}, 下={d.bottom()}")


# # 实验四
# import face_recognition
# from PIL import Image, ImageDraw
# import numpy as np
#
#
# known_image_path = "bailu.png"  # 已知人脸图片
# unknown_image_path = "bailu2.png"  # 待识别人脸图片
#
# known_image = face_recognition.load_image_file(known_image_path)
# unknown_image = face_recognition.load_image_file(unknown_image_path)
#
# # 2. 创建人脸编码库
# known_face_encoding = face_recognition.face_encodings(known_image)[0]
#
# known_face_encodings = [known_face_encoding]
# known_face_names = ['baimengyan']
#
# # 3. 检测待识别人脸
# unknown_face_locations = face_recognition.face_locations(unknown_image)
# unknown_face_encodings = face_recognition.face_encodings(unknown_image, unknown_face_locations)
#
# # 将numpy数组转换为PIL图像
# pil_image = Image.fromarray(unknown_image)
# draw = ImageDraw.Draw(pil_image)
#
# # 4. 人脸匹配与标注
# for (top, right, bottom, left), face_encoding in zip(unknown_face_locations, unknown_face_encodings):
#     # 计算特征距离
#     distances = face_recognition.face_distance(known_face_encodings, face_encoding)
#     min_distance = min(distances)
#     best_match_index = np.argmin(distances)
#
#     # 判断是否匹配(阈值0.6)
#     if min_distance < 0.6:
#         name = known_face_names[best_match_index]
#         match_result = f"匹配: {name} (距离: {min_distance:.2f})"
#     else:
#         name = "未知人脸"
#         match_result = f"不匹配 (最小距离: {min_distance:.2f})"
#
#     print(match_result)
#
#     # 使用PIL绘制人脸框和标注
#     draw.rectangle(((left, top), (right, bottom)), outline=(0, 255, 0), width=2)
#
#     # 绘制姓名背景框
#     text_width, text_height = draw.textsize(name)
#     draw.rectangle(((left, bottom - text_height - 10),
#                     (right, bottom)), fill=(0, 255, 0), outline=(0, 255, 0))
#
#     # 添加姓名文本
#     draw.text((left + 6, bottom - text_height - 5), name, fill=(255, 255, 255))
#
# # 显示结果
# pil_image.show()
#
# # 保存结果
# output_path = "face_recognition_result_pil.jpg"
# pil_image.save(output_path)
# print(f"结果已保存到 {output_path}")

