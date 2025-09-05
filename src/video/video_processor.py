import cv2
import numpy as np
import threading
from queue import Queue

class VideoProcessor:
    """
    视频处理类
    负责视频的读取、处理和输出
    """
    
    def __init__(self, video_path=None, max_queue_size=30):
        """
        初始化视频处理器
        
        Args:
            video_path: 视频文件路径，如果为None则使用摄像头
            max_queue_size: 帧缓冲队列的最大大小
        """
        self.video_path = video_path
        self.cap = None
        self.is_running = False
        self.frame_queue = Queue(maxsize=max_queue_size)
        self.processed_frame_queue = Queue(maxsize=max_queue_size)
        self.thread = None
        self.fps = 0
        self.frame_width = 0
        self.frame_height = 0
        self.total_frames = 0
        self.current_frame_idx = 0
        self.input_fourcc = ""
    
    def open(self):
        """
        打开视频源
        
        Returns:
            success: 是否成功打开视频
        """
        if self.video_path is None:
            # 使用摄像头
            self.cap = cv2.VideoCapture(0)
        else:
            # 使用视频文件
            self.cap = cv2.VideoCapture(self.video_path)
        
        if not self.cap.isOpened():
            print(f"无法打开视频源: {self.video_path}")
            return False
        
        # 获取视频信息
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # 获取输入视频的FOURCC编码信息（若为摄像头可能无效）
        try:
            fourcc_int = int(self.cap.get(cv2.CAP_PROP_FOURCC))
            # 解码为四字符编码
            self.input_fourcc = "".join([
                chr((fourcc_int & 0xFF)),
                chr((fourcc_int >> 8) & 0xFF),
                chr((fourcc_int >> 16) & 0xFF),
                chr((fourcc_int >> 24) & 0xFF),
            ])
        except Exception:
            self.input_fourcc = ""
        
        return True
    
    def start(self):
        """
        开始视频处理线程
        """
        if self.cap is None and not self.open():
            return False
        
        self.is_running = True
        self.thread = threading.Thread(target=self._process_video)
        self.thread.daemon = True
        self.thread.start()
        
        return True
    
    def stop(self):
        """
        停止视频处理
        """
        self.is_running = False
        if self.thread is not None:
            self.thread.join()
        
        if self.cap is not None:
            self.cap.release()
            self.cap = None
    
    def _process_video(self):
        """
        视频处理线程的主函数
        读取视频帧并放入队列
        """
        while self.is_running:
            if self.cap is None:
                break
            
            ret, frame = self.cap.read()
            if not ret:
                # 视频结束
                self.is_running = False
                break
            
            # 如果队列已满，移除最旧的帧
            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except:
                    pass
            
            # 将新帧放入队列
            try:
                self.frame_queue.put(frame, block=False)
                self.current_frame_idx += 1
            except:
                pass
    
    def get_frame(self):
        """
        获取下一帧视频
        
        Returns:
            frame: 视频帧，如果没有可用帧则返回None
        """
        if self.frame_queue.empty():
            return None
        
        return self.frame_queue.get()
    
    def put_processed_frame(self, frame):
        """
        放入处理后的帧
        
        Args:
            frame: 处理后的视频帧
        """
        # 如果队列已满，移除最旧的帧
        if self.processed_frame_queue.full():
            try:
                self.processed_frame_queue.get_nowait()
            except:
                pass
        
        # 将新帧放入队列
        try:
            self.processed_frame_queue.put(frame, block=False)
        except:
            pass
    
    def get_processed_frame(self):
        """
        获取处理后的帧
        
        Returns:
            frame: 处理后的视频帧，如果没有可用帧则返回None
        """
        if self.processed_frame_queue.empty():
            return None
        
        return self.processed_frame_queue.get()
    
    def get_video_info(self):
        """
        获取视频信息
        
        Returns:
            info: 包含视频信息的字典
        """
        return {
            'fps': self.fps,
            'width': self.frame_width,
            'height': self.frame_height,
            'total_frames': self.total_frames,
            'current_frame': self.current_frame_idx,
            'fourcc': self.input_fourcc
        }
    
    def set_frame_position(self, frame_idx):
        """
        设置视频帧位置
        
        Args:
            frame_idx: 帧索引
            
        Returns:
            success: 是否成功设置位置
        """
        if self.cap is None:
            return False
        
        # 清空队列
        while not self.frame_queue.empty():
            self.frame_queue.get()
        
        while not self.processed_frame_queue.empty():
            self.processed_frame_queue.get()
        
        # 设置位置
        success = self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        if success:
            self.current_frame_idx = frame_idx
        
        return success