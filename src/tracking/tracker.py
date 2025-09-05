import cv2
import numpy as np
from collections import defaultdict

class PlayerTracker:
    """
    移动物体追踪器类
    使用多目标追踪算法追踪足球场上的移动物体（包括人员、球、动物等）
    """
    
    def __init__(self, max_disappeared=30, min_distance=50):
        """
        初始化追踪器
        
        Args:
            max_disappeared: 目标消失多少帧后被认为丢失
            min_distance: 匹配时的最小距离阈值
        """
        self.next_object_id = 0
        self.objects = {}  # 格式: {object_id: centroid}
        self.disappeared = defaultdict(int)  # 记录每个ID消失的帧数
        self.team_ids = {}  # 记录每个ID所属的队伍
        self.trajectories = defaultdict(list)  # 记录每个ID的轨迹
        
        self.max_disappeared = max_disappeared
        self.min_distance = min_distance
    
    def register(self, centroid, team_id):
        """
        注册新的追踪对象
        
        Args:
            centroid: 目标中心点坐标 (x, y)
            team_id: 队伍ID
        """
        self.objects[self.next_object_id] = centroid
        self.team_ids[self.next_object_id] = team_id
        self.disappeared[self.next_object_id] = 0
        self.trajectories[self.next_object_id].append(centroid)
        self.next_object_id += 1
    
    def deregister(self, object_id):
        """
        注销追踪对象
        
        Args:
            object_id: 目标ID
        """
        del self.objects[object_id]
        del self.disappeared[object_id]
        del self.team_ids[object_id]
        # 保留轨迹数据以便后续分析
    
    def update(self, detections):
        """
        更新追踪状态
        
        Args:
            detections: 检测结果列表，每个元素为 [x, y, w, h, confidence, team_id, class_name]
            
        Returns:
            tracks: 追踪结果字典，格式为 {object_id: (x, y, w, h, team_id)}
        """
        # 如果没有检测结果
        if len(detections) == 0:
            # 所有已存在的对象消失计数器加1
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                
                # 如果对象消失太久，则注销它
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            
            # 返回当前追踪状态
            return self.get_tracks()
        
        # 初始化当前帧的中心点列表
        centroids = []
        bboxes = []
        team_ids = []
        
        # 计算每个检测框的中心点
        for detection in detections:
            # 兼容新旧格式
            if len(detection) >= 7:  # 新格式: [x, y, w, h, confidence, team_id, class_name]
                x, y, w, h, _, team_id, class_name = detection[:7]
            else:  # 旧格式: [x, y, w, h, confidence, team_id]
                x, y, w, h, _, team_id = detection
                class_name = 'unknown'
            
            cx = int(x + w / 2.0)
            cy = int(y + h / 2.0)
            centroids.append((cx, cy))
            bboxes.append((x, y, w, h))
            team_ids.append(team_id)
        
        # 如果当前没有追踪任何对象，则注册所有检测到的对象
        if len(self.objects) == 0:
            for i in range(len(centroids)):
                self.register(centroids[i], team_ids[i])
        
        # 否则，尝试将当前检测到的对象与已有的对象进行匹配
        else:
            # 获取当前追踪的对象ID和中心点
            object_ids = list(self.objects.keys())
            object_centroids = list(self.objects.values())
            
            # 计算每个现有对象中心点与每个新检测到的中心点之间的距离
            distances = np.zeros((len(object_centroids), len(centroids)))
            for i in range(len(object_centroids)):
                for j in range(len(centroids)):
                    distances[i, j] = np.sqrt(
                        (object_centroids[i][0] - centroids[j][0]) ** 2 + 
                        (object_centroids[i][1] - centroids[j][1]) ** 2
                    )
            
            # 使用匈牙利算法进行最优匹配
            # 这里使用贪婪匹配作为简化实现
            rows = distances.min(axis=1).argsort()
            cols = distances.argmin(axis=1)[rows]
            used_rows = set()
            used_cols = set()
            
            for (row, col) in zip(rows, cols):
                # 如果该行或该列已经被使用，或者距离太大，则跳过
                if row in used_rows or col in used_cols or distances[row, col] > self.min_distance:
                    continue
                
                # 否则，更新对象的中心点位置
                object_id = object_ids[row]
                self.objects[object_id] = centroids[col]
                self.disappeared[object_id] = 0
                self.trajectories[object_id].append(centroids[col])
                
                # 标记该行和该列已被使用
                used_rows.add(row)
                used_cols.add(col)
            
            # 处理未匹配的行（消失的对象）
            unused_rows = set(range(distances.shape[0])) - used_rows
            for row in unused_rows:
                object_id = object_ids[row]
                self.disappeared[object_id] += 1
                
                # 如果对象消失太久，则注销它
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            
            # 处理未匹配的列（新出现的对象）
            unused_cols = set(range(distances.shape[1])) - used_cols
            for col in unused_cols:
                self.register(centroids[col], team_ids[col])
        
        # 返回当前追踪状态
        return self.get_tracks()
    
    def get_tracks(self):
        """
        获取当前追踪状态
        
        Returns:
            tracks: 追踪结果字典，格式为 {object_id: (x, y, w, h, team_id)}
        """
        tracks = {}
        for object_id, centroid in self.objects.items():
            # 估计边界框大小（简化处理，实际应用中应该保存边界框信息）
            x = int(centroid[0] - 30)  # 假设宽度为60
            y = int(centroid[1] - 60)  # 假设高度为120
            w = 60
            h = 120
            team_id = self.team_ids[object_id]
            
            tracks[object_id] = (x, y, w, h, team_id)
        
        return tracks
    
    def get_trajectories(self):
        """
        获取所有追踪对象的轨迹
        
        Returns:
            trajectories: 轨迹字典，格式为 {object_id: [(x1, y1), (x2, y2), ...]}
        """
        return self.trajectories