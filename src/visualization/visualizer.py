import cv2
import numpy as np

class Visualizer:
    """
    可视化类
    负责将原始视频和俯视图可视化显示
    """
    
    def __init__(self, window_name="EagleEye", window_width=1600, window_height=800):
        """
        初始化可视化器
        
        Args:
            window_name: 窗口名称
            window_width: 窗口宽度
            window_height: 窗口高度
        """
        self.window_name = window_name
        self.window_width = window_width
        self.window_height = window_height
        self.display_image = np.zeros((window_height, window_width, 3), dtype=np.uint8)
        
        # 创建窗口
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, window_width, window_height)
    
    def update(self, original_frame, top_view_frame, tracks=None, trajectories=None):
        """
        更新可视化显示
        
        Args:
            original_frame: 原始视频帧
            top_view_frame: 俯视图视频帧
            tracks: 追踪结果字典，格式为 {object_id: (x, y, w, h, team_id)}
            trajectories: 轨迹字典，格式为 {object_id: [(x1, y1), (x2, y2), ...]}
            
        Returns:
            display_image: 合并后的显示图像
        """
        if original_frame is None or top_view_frame is None:
            return self.display_image
        
        # 调整原始帧大小
        original_height, original_width = original_frame.shape[:2]
        top_view_height, top_view_width = top_view_frame.shape[:2]
        
        # 计算调整后的尺寸，保持宽高比
        half_width = self.window_width // 2
        original_aspect_ratio = original_width / original_height
        top_view_aspect_ratio = top_view_width / top_view_height
        
        # 调整原始帧大小
        if original_aspect_ratio > 1:  # 宽大于高
            resized_original_width = half_width
            resized_original_height = int(half_width / original_aspect_ratio)
        else:  # 高大于宽
            resized_original_height = self.window_height
            resized_original_width = int(self.window_height * original_aspect_ratio)
            if resized_original_width > half_width:
                resized_original_width = half_width
                resized_original_height = int(half_width / original_aspect_ratio)
        
        # 调整俯视图帧大小
        if top_view_aspect_ratio > 1:  # 宽大于高
            resized_top_view_width = half_width
            resized_top_view_height = int(half_width / top_view_aspect_ratio)
        else:  # 高大于宽
            resized_top_view_height = self.window_height
            resized_top_view_width = int(self.window_height * top_view_aspect_ratio)
            if resized_top_view_width > half_width:
                resized_top_view_width = half_width
                resized_top_view_height = int(half_width / top_view_aspect_ratio)
        
        # 调整大小
        resized_original = cv2.resize(original_frame, (resized_original_width, resized_original_height))
        resized_top_view = cv2.resize(top_view_frame, (resized_top_view_width, resized_top_view_height))
        
        # 如果有追踪结果，在原始帧上绘制边界框
        if tracks is not None:
            # 计算缩放比例
            scale_x = resized_original_width / original_width
            scale_y = resized_original_height / original_height
            
            # 绘制边界框和ID
            for object_id, (x, y, w, h, team_id) in tracks.items():
                # 计算缩放后的坐标
                scaled_x = int(x * scale_x)
                scaled_y = int(y * scale_y)
                scaled_w = int(w * scale_x)
                scaled_h = int(h * scale_y)
                
                # 根据队伍ID选择颜色
                color = (0, 0, 255) if team_id == 0 else (255, 0, 0)  # 红队或蓝队
                
                # 绘制边界框
                cv2.rectangle(resized_original, (scaled_x, scaled_y), 
                              (scaled_x + scaled_w, scaled_y + scaled_h), color, 2)
                
                # 绘制ID
                cv2.putText(resized_original, str(object_id), (scaled_x, scaled_y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # 如果有轨迹数据，在俯视图上绘制轨迹
        if trajectories is not None:
            for object_id, trajectory in trajectories.items():
                if object_id in tracks:
                    # 获取队伍ID
                    team_id = tracks[object_id][4]
                    # 根据队伍ID选择颜色
                    color = (0, 0, 255) if team_id == 0 else (255, 0, 0)  # 红队或蓝队
                    
                    # 绘制轨迹线
                    if len(trajectory) > 1:
                        for i in range(1, len(trajectory)):
                            # 计算缩放后的坐标
                            pt1 = (int(trajectory[i-1][0] * resized_top_view_width / top_view_width),
                                  int(trajectory[i-1][1] * resized_top_view_height / top_view_height))
                            pt2 = (int(trajectory[i][0] * resized_top_view_width / top_view_width),
                                  int(trajectory[i][1] * resized_top_view_height / top_view_height))
                            
                            cv2.line(resized_top_view, pt1, pt2, color, 2)
                    
                    # 绘制当前位置
                    if len(trajectory) > 0:
                        current_pos = (int(trajectory[-1][0] * resized_top_view_width / top_view_width),
                                      int(trajectory[-1][1] * resized_top_view_height / top_view_height))
                        cv2.circle(resized_top_view, current_pos, 5, color, -1)
                        
                        # 绘制ID
                        cv2.putText(resized_top_view, str(object_id), 
                                   (current_pos[0] + 5, current_pos[1] - 5),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # 创建黑色背景
        self.display_image = np.zeros((self.window_height, self.window_width, 3), dtype=np.uint8)
        
        # 计算放置位置（居中）
        original_y = (self.window_height - resized_original_height) // 2
        original_x = (half_width - resized_original_width) // 2
        top_view_y = (self.window_height - resized_top_view_height) // 2
        top_view_x = half_width + (half_width - resized_top_view_width) // 2
        
        # 放置图像
        self.display_image[original_y:original_y+resized_original_height, 
                          original_x:original_x+resized_original_width] = resized_original
        self.display_image[top_view_y:top_view_y+resized_top_view_height, 
                          top_view_x:top_view_x+resized_top_view_width] = resized_top_view
        
        # 绘制分隔线
        cv2.line(self.display_image, (half_width, 0), (half_width, self.window_height), (200, 200, 200), 2)
        
        # 添加标题
        cv2.putText(self.display_image, "原始视频", (half_width // 2 - 50, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(self.display_image, "俯视图", (half_width + half_width // 2 - 50, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # 显示图像
        cv2.imshow(self.window_name, self.display_image)
        
        return self.display_image
    
    def close(self):
        """
        关闭窗口
        """
        cv2.destroyWindow(self.window_name)