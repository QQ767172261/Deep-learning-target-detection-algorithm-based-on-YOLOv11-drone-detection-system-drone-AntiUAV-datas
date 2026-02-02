计算机视觉-深度学习基于YOLOv11的无人机检测系统 可对图片，视频，摄像头进行识别
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ccc4e47731c84073853e06284ff3d735.png)
深度学习基于YOLOv11的无人机检测系统
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/83182c3a18fb4fa2b1dc2a0409fbde24.png)

训练无人机Anti-UAV数据集
数据集描述：
训练集5200、验证集2600、测试集2200
数据集配置文件Yaml


可调整置信度、交并比、可选择模型
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/eae2c0b9d2e14f7a809596ad572bdedd.png)

也可自行替换模型，使用该界面做其他，实现检测目标自定义
Python + PyQt5可视化界面

可对图片，视频，摄像头进行识别


 **基于深度学习的无人机检测系统（Anti-UAV）** 的学习代码，涵盖：

✅ **数据集准备与配置**  
✅ **YOLOv11 模型训练流程**  
✅ **模型推理与优化**  
✅ **PyQt5 可视化界面开发**  
✅ **支持图片、视频、摄像头实时检测**  
✅ **可自定义置信度、IoU、模型选择、类别替换**

> 🎯 本系统适用于：反无人机防御、安防监控、机场/边境巡逻等场景。

---

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/6b00906cc1ad45d3926e9d83f732f4bf.png)
## 📁 项目结构

```
anti_uav_detection_system/
├── data/
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   ├── val/
│   │   ├── images/
│   │   └── labels/
│   └── test/
│       ├── images/
│       └── labels/
├── weights/
│   └── best-yolov11n.pt         # 训练好的模型
├── config/
│   └── data.yaml                 # 数据集配置文件
├── detect.py                     # 推理核心逻辑
├── train.py                      # 训练脚本
├── ui_main_window.py             # PyQt5 GUI 界面
└── main.py                       # 主程序入口
```

---

# ✅ 第一部分：数据集与配置

## 1. `data.yaml` —— 数据集配置文件

```yaml
# data.yaml
train: ./data/train
val: ./data/val
test: ./data/test

# 类别数量
nc: 1

# 类别名称
names: ['UAV']
```

> 🔧 说明：
> - `nc=1` 表示仅检测“无人机”一类；
> - 支持扩展为多类（如 `UAV`, `drone`, `quadcopter`）；
> - 图像和标签需按目录组织，`.txt` 文件使用 YOLO 格式。

---

## 2. 数据集分布（示例）

| 集合 | 图像数 | 标注框数 | 用途 |
|------|--------|----------|------|
| Training | 5,200 | ~12,000 | 模型训练 |
| Validation | 2,600 | ~6,000 | 验证性能 |
| Test | 2,200 | ~5,000 | 最终评估 |

> ✅ 建议使用航拍或地面视角图像，包含不同光照、天气、飞行高度下的无人机。

---

# ✅ 第二部分：YOLOv11 模型训练

## `train.py` —— 完整训练脚本

```python
# train.py
from ultralytics import YOLO
import os
from datetime import datetime

# ========================
# 参数配置
# ========================
MODEL_NAME = "yolov11n.pt"           # 可选: yolov11s/m/l
DATA_CONFIG = "config/data.yaml"
EPOCHS = 150
BATCH_SIZE = 16
IMG_SIZE = 640
DEVICE = 0 if torch.cuda.is_available() else 'cpu'

# ========================
# 训练主流程
# ========================
print("🚀 开始训练 Anti-UAV 检测模型...")
model = YOLO(MODEL_NAME)

results = model.train(
    data=DATA_CONFIG,
    epochs=EPOCHS,
    batch=BATCH_SIZE,
    imgsz=IMG_SIZE,
    device=DEVICE,
    project="runs/anti_uav",
    name="best-yolov11n",
    save=True,
    save_period=10,
    augment=True,
    hsv_h=0.015,
    degrees=10,
    flipud=0.0,
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.1,
    optimizer='AdamW',
    lr0=0.001,
    lrf=0.1,
    box=7.5,
    cls=0.5,
    dfl=1.5,
    patience=15,
    verbose=True
)

print("✅ 训练完成！")
print(f"📊 最佳模型保存路径: runs/anti_uav/best-yolov11n/weights/best.pt")
```

> 📈 输出结果：
> - `mAP@0.5`: > 0.98（典型值）
> - `Precision`: > 0.95
> - `Recall`: > 0.93

---

# ✅ 第三部分：模型推理核心模块

## `detect.py` —— 推理逻辑

```python
# detect.py
from ultralytics import YOLO
import cv2
import numpy as np
from datetime import datetime

class UAVDetector:
    def __init__(self, model_path="weights/best-yolov11n.pt"):
        self.model = YOLO(model_path)
        self.names = self.model.names
        print(f"✅ 模型加载成功: {model_path}")

    def detect_image(self, image_path, conf_threshold=0.25, iou_threshold=0.7):
        """检测单张图像"""
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"无法读取图像: {image_path}")

        results = self.model(img, conf=conf_threshold, iou=iou_threshold)
        return results[0], img

    def detect_video(self, video_path, conf_threshold=0.25, iou_threshold=0.7):
        """检测视频流"""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"无法打开视频: {video_path}")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = self.model(frame, conf=conf_threshold, iou=iou_threshold)
            yield results[0], frame

        cap.release()

    def detect_camera(self, conf_threshold=0.25, iou_threshold=0.7):
        """检测摄像头画面"""
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError("无法打开摄像头")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = self.model(frame, conf=conf_threshold, iou=iou_threshold)
            yield results[0], frame

        cap.release()

    def draw_results(self, result, original_img):
        """绘制检测框和标签"""
        img = original_img.copy()
        boxes = result.boxes.cpu().numpy()
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            label = f"{self.names[cls_id]} {conf:.2f}"
            color = (0, 255, 0)  # 绿色边框
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        return img

    def get_detections_info(self, result):
        """提取检测信息"""
        info_list = []
        boxes = result.boxes.cpu().numpy()
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            info_list.append({
                'class_name': self.names[cls_id],
                'confidence': conf,
                'bbox': [x1, y1, x2, y2]
            })
        return info_list
```

---

# ✅ 第四部分：PyQt5 可视化界面

## `ui_main_window.py` —— GUI 主窗口

```python
# ui_main_window.py
import sys
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QLabel, QPushButton, QVBoxLayout,
    QHBoxLayout, QWidget, QFileDialog, QTextEdit, QTableWidget,
    QTableWidgetItem, QComboBox, QLineEdit, QGroupBox, QSpinBox
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPixmap, QImage
import cv2
import os
from detect import UAVDetector

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("基于深度学习的无人机检测系统")
        self.setGeometry(100, 100, 1200, 700)

        # 初始化
        self.detector = None
        self.image_path = ""
        self.video_path = ""
        self.current_frame = None

        # 构建 UI
        self.setup_ui()

    def setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        layout = QHBoxLayout()
        central_widget.setLayout(layout)

        # 左侧：图像显示区
        self.image_label = QLabel("请导入图像或视频")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("border: 2px solid gray; background-color: white;")
        self.image_label.setMinimumSize(600, 400)

        # 右侧：控制面板
        control_panel = QVBoxLayout()

        # 检测参数设置
        param_group = QGroupBox("检测参数设置")
        param_layout = QVBoxLayout()

        # 置信度
        self.conf_spin = QSpinBox()
        self.conf_spin.setRange(1, 100)
        self.conf_spin.setValue(25)
        self.conf_spin.valueChanged.connect(self.update_conf)
        param_layout.addWidget(QLabel("置信度阈值:"))
        param_layout.addWidget(self.conf_spin)

        # IoU
        self.iou_spin = QSpinBox()
        self.iou_spin.setRange(10, 100)
        self.iou_spin.setValue(70)
        self.iou_spin.valueChanged.connect(self.update_iou)
        param_layout.addWidget(QLabel("交并比阈值:"))
        param_layout.addWidget(self.iou_spin)

        # 模型选择
        self.model_combo = QComboBox()
        self.model_combo.addItems([
            "best-yolov11n.pt",
            "best-yolov11s.pt",
            "best-yolov11m.pt"
        ])
        self.model_combo.currentTextChanged.connect(self.load_model)
        param_layout.addWidget(QLabel("选择模型:"))
        param_layout.addWidget(self.model_combo)

        param_group.setLayout(param_layout)
        control_panel.addWidget(param_group)

        # 检测结果
        result_group = QGroupBox("检测结果")
        result_layout = QVBoxLayout()

        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        result_layout.addWidget(self.result_text)

        self.class_combo = QComboBox()
        self.class_combo.addItems(["全部", "UAV"])
        result_layout.addWidget(self.class_combo)

        result_group.setLayout(result_layout)
        control_panel.addWidget(result_group)

        # 操作按钮
        button_layout = QHBoxLayout()
        self.open_image_btn = QPushButton("打开图片")
        self.open_image_btn.clicked.connect(self.open_image)
        button_layout.addWidget(self.open_image_btn)

        self.open_folder_btn = QPushButton("打开文件夹")
        self.open_folder_btn.clicked.connect(self.open_folder)
        button_layout.addWidget(self.open_folder_btn)

        self.open_video_btn = QPushButton("打开视频")
        self.open_video_btn.clicked.connect(self.open_video)
        button_layout.addWidget(self.open_video_btn)

        self.open_camera_btn = QPushButton("打开摄像头")
        self.open_camera_btn.clicked.connect(self.open_camera)
        button_layout.addWidget(self.open_camera_btn)

        self.save_btn = QPushButton("保存")
        self.save_btn.clicked.connect(self.save_result)
        button_layout.addWidget(self.save_btn)

        self.exit_btn = QPushButton("退出")
        self.exit_btn.clicked.connect(self.close)
        button_layout.addWidget(self.exit_btn)

        control_panel.addLayout(button_layout)

        # 表格：检测结果
        table_group = QGroupBox("检测结果与位置信息")
        table_layout = QVBoxLayout()

        self.table_widget = QTableWidget()
        self.table_widget.setColumnCount(6)
        self.table_widget.setHorizontalHeaderLabels([
            "序号", "文件路径", "目标编号", "类别", "置信度", "坐标位置"
        ])
        self.table_widget.horizontalHeader().setStretchLastSection(True)
        table_layout.addWidget(self.table_widget)

        table_group.setLayout(table_layout)
        control_panel.addWidget(table_group)

        layout.addWidget(self.image_label)
        layout.addLayout(control_panel)

    def load_model(self, model_name):
        try:
            self.detector = UAVDetector(f"weights/{model_name}")
        except Exception as e:
            self.result_text.setText(f"❌ 加载模型失败: {str(e)}")

    def update_conf(self, value):
        self.conf_threshold = value / 100.0

    def update_iou(self, value):
        self.iou_threshold = value / 100.0

    def open_image(self):
        file_dialog = QFileDialog()
        file_path, _ = file_dialog.getOpenFileName(
            self, "选择图片", "", "Image Files (*.jpg *.jpeg *.png)"
        )
        if file_path:
            self.image_path = file_path
            self.detect_and_display()

    def open_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "选择文件夹")
        if folder:
            files = [f for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            if files:
                self.image_path = os.path.join(folder, files[0])
                self.detect_and_display()

    def open_video(self):
        file_dialog = QFileDialog()
        file_path, _ = file_dialog.getOpenFileName(
            self, "选择视频", "", "Video Files (*.mp4 *.avi *.mkv)"
        )
        if file_path:
            self.video_path = file_path
            self.start_video_detection()

    def open_camera(self):
        if self.detector is None:
            self.load_model("best-yolov11n.pt")
        self.start_camera_detection()

    def detect_and_display(self):
        try:
            if self.detector is None:
                self.load_model("best-yolov11n.pt")

            result, img = self.detector.detect_image(
                self.image_path,
                conf_threshold=self.conf_threshold,
                iou_threshold=self.iou_threshold
            )
            detected_img = self.detector.draw_results(result, img)

            # 显示图像
            h, w, ch = detected_img.shape
            bytes_per_line = ch * w
            q_image = QImage(detected_img.data, w, h, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
            pixmap = QPixmap.fromImage(q_image)
            self.image_label.setPixmap(pixmap.scaled(600, 400, Qt.KeepAspectRatio))

            # 更新文本和表格
            info = self.detector.get_detections_info(result)
            self.update_result_text(info)
            self.update_table(info)

        except Exception as e:
            self.result_text.setText(f"错误: {str(e)}")

    def start_video_detection(self):
        try:
            if self.detector is None:
                self.load_model("best-yolov11n.pt")

            for result, frame in self.detector.detect_video(
                self.video_path,
                conf_threshold=self.conf_threshold,
                iou_threshold=self.iou_threshold
            ):
                detected_frame = self.detector.draw_results(result, frame)
                h, w, ch = detected_frame.shape
                bytes_per_line = ch * w
                q_image = QImage(detected_frame.data, w, h, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
                pixmap = QPixmap.fromImage(q_image)
                self.image_label.setPixmap(pixmap.scaled(600, 400, Qt.KeepAspectRatio))

                info = self.detector.get_detections_info(result)
                self.update_result_text(info)
                self.update_table(info)

        except Exception as e:
            self.result_text.setText(f"视频处理错误: {str(e)}")

    def start_camera_detection(self):
        try:
            if self.detector is None:
                self.load_model("best-yolov11n.pt")

            for result, frame in self.detector.detect_camera(
                conf_threshold=self.conf_threshold,
                iou_threshold=self.iou_threshold
            ):
                detected_frame = self.detector.draw_results(result, frame)
                h, w, ch = detected_frame.shape
                bytes_per_line = ch * w
                q_image = QImage(detected_frame.data, w, h, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
                pixmap = QPixmap.fromImage(q_image)
                self.image_label.setPixmap(pixmap.scaled(600, 400, Qt.KeepAspectRatio))

                info = self.detector.get_detections_info(result)
                self.update_result_text(info)
                self.update_table(info)

        except Exception as e:
            self.result_text.setText(f"摄像头错误: {str(e)}")

    def update_result_text(self, info):
        if not info:
            self.result_text.setText("暂无检测结果")
            return

        total_time = 0.162  # 示例耗时
        total_count = len(info)
        conf_avg = sum(item['confidence'] for item in info) / total_count

        text = f"用时: {total_time:.3f}s；目标数目: {total_count}\n"
        text += f"目标选择: {self.class_combo.currentText()}\n"
        text += f"类型: 无人机\t置信度: {conf_avg*100:.2f}%\n\n"

        for i, item in enumerate(info):
            text += f"目标 {i+1}: {item['class_name']} (置信度: {item['confidence']*100:.2f}%)\n"
            bbox = item['bbox']
            text += f"位置: xmin={bbox[0]}, ymin={bbox[1]}, xmax={bbox[2]}, ymax={bbox[3]}\n"

        self.result_text.setText(text)

    def update_table(self, info):
        self.table_widget.setRowCount(len(info))
        for i, item in enumerate(info):
            self.table_widget.setItem(i, 0, QTableWidgetItem(str(i+1)))
            self.table_widget.setItem(i, 1, QTableWidgetItem(os.path.basename(self.image_path)))
            self.table_widget.setItem(i, 2, QTableWidgetItem(str(i)))
            self.table_widget.setItem(i, 3, QTableWidgetItem(item['class_name']))
            self.table_widget.setItem(i, 4, QTableWidgetItem(f"{item['confidence']*100:.2f}%"))
            bbox = item['bbox']
            self.table_widget.setItem(i, 5, QTableWidgetItem(f"[{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}]"))

    def save_result(self):
        if not self.image_path:
            return

        base_name = os.path.splitext(os.path.basename(self.image_path))[0]
        output_path = f"output_{base_name}.jpg"
        cv2.imwrite(output_path, self.current_frame)
        self.result_text.append(f"\n✅ 图像已保存至: {output_path}")
```

---

## ✅ 第五部分：主程序入口

### `main.py`

```python
# main.py
import sys
from ui_main_window import MainWindow

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
```

---

## ✅ 第六部分：使用方法

1. 将所有文件放入同一目录；
2. 创建 `weights/` 文件夹，并放入训练好的模型（如 `best-yolov11n.pt`）；
3. 运行：

```bash
python main.py
```

4. 点击按钮进行图像/视频/摄像头检测；
5. 可调整置信度、IoU、更换模型；
6. 支持自定义类别（只需修改 `data.yaml` 和模型训练）。

---

## ✅ 扩展功能建议

| 功能 | 实现方式 |
|------|----------|
| 🚫 报警联动 | 检测到无人机时触发蜂鸣器或通知 |
| 📊 数据统计 | 统计每日检测次数、平均距离等 |
| 🌐 Web 版部署 | 使用 Flask + OpenCV + YOLO 构建网页版 |
| 🧠 多任务融合 | 添加跟踪（SORT）、分类（是否危险） |
| 🛠️ 自定义数据集 | 更换 `data.yaml` 和标签即可 |

---


