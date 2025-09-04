import cv2
import numpy as np
import torch



class PlayerDetector:
    """
    足球运动员检测器类
    使用YOLO目标检测模型检测足球场上的运动员
    """
    
    def __init__(self, model_path=None, confidence_threshold=0.01):
        """
        初始化检测器
        
        Args:
            model_path: 预训练模型路径，如果为None则使用默认模型
            confidence_threshold: 检测置信度阈值
        """
        self.confidence_threshold = confidence_threshold
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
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
                print("使用预训练的YOLOv8n模型")
                from ultralytics import YOLO
                self.model = YOLO('yolov8n.pt')
        else:
            # 使用预训练的YOLOv8n模型
            print("使用预训练的YOLOv8n模型")
            from ultralytics import YOLO
            self.model = YOLO('yolov8n.pt')
        
        # 人员类别ID (COCO数据集中person的ID为0)
        self.person_class_id = 0
        
    def detect(self, frame):
        """
        检测图像中的足球运动员
        
        Args:
            frame: 输入图像帧
            
        Returns:
            detections: 检测结果列表，每个元素为 [x, y, w, h, confidence, team_id]
        """
        # 使用YOLO模型进行检测
        results = self.model(frame, verbose=False)
        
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
                    
                    # 只保留人员检测结果
                    if cls == self.person_class_id:
                        person_detections += 1
                        if conf >= self.confidence_threshold:
                            # 获取边界框坐标
                            x1, y1, x2, y2 = box.xyxy.cpu().numpy()[0]
                            x, y = int(x1), int(y1)
                            w, h = int(x2 - x1), int(y2 - y1)
                            
                            # 暂时不区分球队，统一设为队伍0
                            team_id = 0
                            
                            # 添加检测结果 [x, y, w, h, confidence, team_id]
                            detections.append([x, y, w, h, conf, team_id])
        
        # 输出调试信息（每30帧输出一次，避免刷屏）
        if hasattr(self, '_frame_count'):
            self._frame_count += 1
        else:
            self._frame_count = 1
            
        if self._frame_count % 30 == 0:
            print(f"检测统计: 总检测={total_detections}, 人员检测={person_detections}, 有效人员={len(detections)}, 置信度阈值={self.confidence_threshold}")
        
        return detections
    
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