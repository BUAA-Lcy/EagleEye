import cv2
import numpy as np
import torch



class PlayerDetector:
    """
    移动物体检测器类
    使用YOLO目标检测模型检测足球场上的移动物体（包括人员、球、动物等）
    """
    
    def __init__(self, model_path=None, confidence_threshold=0.15, model_size='n', model_version='v10',
                 imgsz=1280, iou=0.65, max_det=500, augment=False, agnostic_nms=False):
        """
        初始化检测器
        
        Args:
            model_path: 预训练模型路径，如果为None则使用默认模型
            confidence_threshold: 检测置信度阈值
            model_size: 模型大小 (n, s, m, l, x)
            model_version: YOLO版本 (v8, v10)，默认使用v10
            imgsz: 推理输入尺寸，默认为1280，数值越大对小目标越友好但越慢
            iou: NMS IoU阈值，默认为0.65，适当提高有助于保留重叠的球员检测
            max_det: 单帧最大检测数量
            augment: 是否启用测试时增强（TTA）
            agnostic_nms: 类别无关的NMS
        """
        self.confidence_threshold = confidence_threshold
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.imgsz = imgsz
        self.iou = iou
        self.max_det = max_det
        self.augment = augment
        self.agnostic_nms = agnostic_nms
        
        # 加载YOLO模型
        if model_path:
            try:
                # 加载自定义模型
                print(f"正在加载模型: {model_path}")
                # 使用ultralytics包加载模型
                from ultralytics import YOLO
                self.model = YOLO(model_path)
                print(f"模型加载成功")
            except Exception as e:
                print(f"加载自定义模型失败: {e}")
                # 回退到预训练模型
                if model_version == 'v10':
                    model_name = f'yolov10{model_size}.pt'
                else:
                    model_name = f'yolov8{model_size}.pt'
                print(f"使用预训练的{model_name}模型")
                from ultralytics import YOLO
                self.model = YOLO(model_name)
        else:
            # 使用预训练的YOLO模型，默认使用YOLOv10
            if model_version == 'v10':
                model_name = f'yolov10{model_size}.pt'
                print(f"使用预训练的{model_name}模型 (YOLOv10 - 最新版本)")
            else:
                model_name = f'yolov8{model_size}.pt'
                print(f"使用预训练的{model_name}模型 (YOLOv8)")
            print(f"模型说明: n=最快但精度较低, s=平衡, m=较高精度, l=高精度但较慢, x=最高精度但最慢")
            print(f"版本说明: YOLOv10相比YOLOv8有更好的精度和速度平衡")
            from ultralytics import YOLO
            self.model = YOLO(model_name)
        
        # 打印推理参数
        print(f"推理参数: imgsz={self.imgsz}, iou={self.iou}, max_det={self.max_det}, augment={self.augment}, agnostic_nms={self.agnostic_nms}, conf={self.confidence_threshold}")
        
        # COCO数据集中相关的移动物体类别ID
        self.target_class_ids = {
            0: 'person',      # 人
            32: 'sports ball', # 运动球
            16: 'bird',       # 鸟类
            17: 'cat',        # 猫
            18: 'dog',        # 狗
            19: 'horse',      # 马
            20: 'sheep',      # 羊
            21: 'cow',        # 牛
            # 可以根据需要添加更多类别
        }
        
    def detect(self, frame):
        """
        检测图像中的足球运动员
        
        Args:
            frame: 输入图像帧
            
        Returns:
            detections: 检测结果列表，每个元素为 [x, y, w, h, confidence, team_id]
        """
        # 使用YOLO模型进行检测（显式传入推理参数以提高召回率/精度）
        results = self.model(frame, verbose=False,
                             conf=self.confidence_threshold,
                             iou=self.iou,
                             imgsz=self.imgsz,
                             max_det=self.max_det,
                             augment=self.augment,
                             agnostic_nms=self.agnostic_nms)
        
        # 提取检测结果
        detections = []
        total_detections = 0
        person_detections = 0
        for r in results:
            boxes = r.boxes
            if boxes is not None:
                for box in boxes:
                    total_detections += 1
                    cls = int(box.cls.cpu().numpy()[0])
                    conf = float(box.conf.cpu().numpy()[0])
                    
                    # 检测所有目标移动物体
                    if cls in self.target_class_ids:
                        person_detections += 1  # 重命名为moving_objects_detections会更准确
                        if conf >= self.confidence_threshold:
                            # 获取边界框坐标
                            x1, y1, x2, y2 = box.xyxy.cpu().numpy()[0]
                            x, y = int(x1), int(y1)
                            w, h = int(x2 - x1), int(y2 - y1)
                            
                            # 根据衣服颜色确定队伍ID
                            if cls == 0:  # 人员 - 使用颜色检测
                                team_id = self._determine_team(frame, x, y, w, h)
                            elif cls == 32:  # 球类
                                team_id = 1
                            else:  # 其他动物
                                team_id = 2
                            
                            # 添加检测结果 [x, y, w, h, confidence, team_id, class_name]
                            detections.append([x, y, w, h, conf, team_id, self.target_class_ids[cls]])
        
        # 输出调试信息（每30帧输出一次，避免刷屏）
        if hasattr(self, '_frame_count'):
            self._frame_count += 1
        else:
            self._frame_count = 1
            
        if self._frame_count % 30 == 0:
            # 统计各类别检测数量
            class_counts = {}
            for detection in detections:
                if len(detection) > 6:  # 包含类别名称
                    class_name = detection[6]
                    class_counts[class_name] = class_counts.get(class_name, 0) + 1
            
            class_info = ', '.join([f"{name}:{count}" for name, count in class_counts.items()])
            print(f"检测统计: 总检测={total_detections}, 移动物体检测={person_detections}, 有效物体={len(detections)}, 置信度阈值={self.confidence_threshold}")
            print(f"检测类别分布: {class_info if class_info else '无'}")
            
            # 如果没有检测到任何目标，输出更详细的调试信息
            if len(detections) == 0 and total_detections > 0:
                print(f"警告: 检测到 {total_detections} 个目标，但没有符合条件的移动物体")
                print(f"建议: 尝试降低置信度阈值 --confidence 或检查目标类别设置")
        
        return detections
    
    def detect_with_yolo_visualization(self, frame):
        """
        使用YOLO自带的可视化功能检测并绘制标注框
        
        Args:
            frame: 输入图像帧
            
        Returns:
            annotated_frame: 带有YOLO标注的图像帧
            detections: 检测结果列表
        """
        # 使用YOLO模型进行检测（显式传入推理参数）
        results = self.model(frame, verbose=False,
                             conf=self.confidence_threshold,
                             iou=self.iou,
                             imgsz=self.imgsz,
                             max_det=self.max_det,
                             augment=self.augment,
                             agnostic_nms=self.agnostic_nms)
        
        # 使用YOLO自带的plot方法绘制标注框
        annotated_frame = results[0].plot(
            conf=True,  # 显示置信度
            labels=True,  # 显示标签
            boxes=True,  # 显示边界框
            line_width=2,  # 线条宽度
            font_size=12  # 字体大小
        )
        
        # 同时提取检测结果用于追踪
        detections = []
        for r in results:
            boxes = r.boxes
            if boxes is not None:
                for box in boxes:
                    cls = int(box.cls.cpu().numpy()[0])
                    conf = float(box.conf.cpu().numpy()[0])
                    
                    # 检测所有目标移动物体
                    if cls in self.target_class_ids and conf >= self.confidence_threshold:
                        # 获取边界框坐标
                        x1, y1, x2, y2 = box.xyxy.cpu().numpy()[0]
                        x, y = int(x1), int(y1)
                        w, h = int(x2 - x1), int(y2 - y1)
                        
                        # 根据衣服颜色确定队伍ID
                        if cls == 0:  # 人员 - 使用颜色检测
                            team_id = self._determine_team(frame, x, y, w, h)
                        elif cls == 32:  # 球类
                            team_id = 1
                        else:  # 其他动物
                            team_id = 2
                        
                        # 添加检测结果
                        detections.append([x, y, w, h, conf, team_id, self.target_class_ids[cls]])
        
        return annotated_frame, detections
    
    def draw_debug_detections(self, frame, show_all=False):
        """
        在图像上绘制所有检测结果用于调试
        
        Args:
            frame: 输入图像帧
            show_all: 是否显示所有检测结果（包括低置信度的）
            
        Returns:
            debug_frame: 绘制了检测框的图像
        """
        debug_frame = frame.copy()
        
        # 使用YOLO模型进行检测
        results = self.model(frame, verbose=False,
                             conf=self.confidence_threshold if not show_all else 0.01,
                             iou=self.iou,
                             imgsz=self.imgsz,
                             max_det=self.max_det,
                             augment=self.augment,
                             agnostic_nms=self.agnostic_nms)
        
        # 绘制所有检测结果
        for r in results:
            boxes = r.boxes
            if boxes is not None:
                for box in boxes:
                    cls = int(box.cls.cpu().numpy()[0])
                    conf = float(box.conf.cpu().numpy()[0])
                    
                    # 获取边界框坐标
                    x1, y1, x2, y2 = box.xyxy.cpu().numpy()[0]
                    x, y, w, h = int(x1), int(y1), int(x2 - x1), int(y2 - y1)
                    
                    # 选择颜色
                    if cls in self.target_class_ids:
                        if conf >= self.confidence_threshold:
                            color = (0, 255, 0)  # 绿色：有效检测
                            thickness = 2
                        else:
                            color = (0, 255, 255)  # 黄色：低置信度
                            thickness = 1
                    else:
                        if show_all:
                            color = (128, 128, 128)  # 灰色：其他类别
                            thickness = 1
                        else:
                            continue
                    
                    # 绘制边界框
                    cv2.rectangle(debug_frame, (x, y), (x + w, y + h), color, thickness)
                    
                    # 绘制标签
                    label = f"{self.target_class_ids.get(cls, f'cls_{cls}')} {conf:.2f}"
                    cv2.putText(debug_frame, label, (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        return debug_frame
    
    def _determine_team(self, frame, x, y, w, h):
        """
        根据球衣颜色确定球员所属队伍
        
        Args:
            frame: 输入图像帧
            x, y, w, h: 检测框坐标
            
        Returns:
            team_id: 队伍ID (0表示绿队，1表示白队)
        """
        # 提取ROI区域
        roi = frame[y:y+h, x:x+w]
        if roi.size == 0:  # 检查ROI是否有效
            return 0
            
        # 转换为HSV颜色空间
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # 定义两种球队颜色的HSV范围
        # 绿色HSV范围
        lower_green = np.array([40, 40, 40])
        upper_green = np.array([80, 255, 255])
        
        # 白色HSV范围
        lower_white = np.array([0, 0, 200])
        upper_white = np.array([180, 30, 255])
        
        # 创建掩码
        mask_green = cv2.inRange(hsv, lower_green, upper_green)
        mask_white = cv2.inRange(hsv, lower_white, upper_white)
        
        # 计算绿色和白色像素数量
        green_pixels = cv2.countNonZero(mask_green)
        white_pixels = cv2.countNonZero(mask_white)
        
        # 0表示绿队，1表示白队
        return 0 if green_pixels > white_pixels else 1


    def _simple_color_detection(self, frame):
        """
        使用简单的颜色分割方法检测球员
        这只是一个演示用的简单方法，实际应用中应该使用更复杂的检测算法
        
        Args:
            frame: 输入图像帧
            
        Returns:
            detections: 检测结果列表，每个元素为 [x, y, w, h, confidence, class_id]
        """
        # 转换为HSV颜色空间
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # 定义两种球队颜色的HSV范围（示例值，需要根据实际情况调整）
        # 假设一队穿绿色，一队穿白色
        lower_green = np.array([40, 40, 40])
        upper_green = np.array([80, 255, 255])
        
        lower_white = np.array([0, 0, 200])
        upper_white = np.array([180, 30, 255])
        
        # 创建掩码
        mask_green = cv2.inRange(hsv, lower_green, upper_green)
        mask_white = cv2.inRange(hsv, lower_white, upper_white)
        
        # 合并掩码
        mask = cv2.bitwise_or(mask_green, mask_white)
        
        # 形态学操作去除噪点
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        # 寻找轮廓
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # 处理检测到的轮廓
        detections = []
        for contour in contours:
            # 计算轮廓面积，过滤掉太小的区域
            area = cv2.contourArea(contour)
            if area > 500:  # 面积阈值，需要根据实际情况调整
                x, y, w, h = cv2.boundingRect(contour)
                
                # 确定球队（根据颜色判断）
                roi = hsv[y:y+h, x:x+w]
                mask_roi_green = cv2.inRange(roi, lower_green, upper_green)
                mask_roi_white = cv2.inRange(roi, lower_white, upper_white)
                
                green_pixels = cv2.countNonZero(mask_roi_green)
                white_pixels = cv2.countNonZero(mask_roi_white)
                
                # 0表示绿队，1表示白队
                team_id = 0 if green_pixels > white_pixels else 1
                
                # 添加检测结果 [x, y, w, h, confidence, class_id]
                # 这里confidence设为1.0，实际应用中应该有真实的置信度
                detections.append([x, y, w, h, 1.0, team_id])
        
        return detections