import cv2
import numpy as np
import time
import argparse

from src.detection.detector import PlayerDetector
from src.tracking.tracker import PlayerTracker
from src.video.video_processor import VideoProcessor
from src.projection.homography import HomographyTransformer
from src.visualization.visualizer import Visualizer

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='EagleEye - 足球场多目标轨迹追踪与可视化')
    parser.add_argument('--video', type=str, help='输入视频文件路径')
    parser.add_argument('--model', type=str, help='目标检测模型路径')
    parser.add_argument('--output', type=str, help='输出视频文件路径')
    args = parser.parse_args()
    
    # 初始化视频处理器
    video_processor = VideoProcessor(args.video if args.video else None)
    if not video_processor.open():
        print("无法打开视频源")
        return
    
    # 获取视频信息
    video_info = video_processor.get_video_info()
    print(f"视频信息: {video_info}")
    
    # 初始化检测器和追踪器
    detector = PlayerDetector(model_path=args.model if args.model else None)
    tracker = PlayerTracker()
    
    # 初始化单应性变换器
    transformer = HomographyTransformer()
    
    # 初始化可视化器
    visualizer = Visualizer()
    
    # 开始处理视频
    video_processor.start()
    
    # 获取第一帧用于角点选择
    first_frame = None
    while first_frame is None:
        first_frame = video_processor.get_frame()
        if first_frame is None:
            time.sleep(0.01)
    
    # Select field corners
    print("Please click to select 4 corners in the window (top-left, top-right, bottom-right, bottom-left)")
    info_frame = first_frame.copy()
    cv2.putText(info_frame, "Please click the four corners of the football field in order (TL, TR, BR, BL)", 
               (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.putText(info_frame, "Press ESC to cancel", 
               (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    
    # Explicitly create window
    cv2.namedWindow("Select Field Corners", cv2.WINDOW_AUTOSIZE)
    cv2.imshow("Select Field Corners", info_frame)
    cv2.waitKey(30)  # Wait for window to be fully created
    
    # User selects corners
    corners = []
    
    def mouse_callback(event, x, y, flags, param):
        nonlocal corners, info_frame
        if event == cv2.EVENT_LBUTTONDOWN:
            corners.append((x, y))
            print(f"Selected corner {len(corners)}: ({x}, {y})")
            # Mark corner on image
            cv2.circle(info_frame, (x, y), 5, (0, 255, 0), -1)
            cv2.putText(info_frame, f"Point {len(corners)}", (x + 10, y + 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            cv2.imshow("Select Field Corners", info_frame)
    
    cv2.setMouseCallback("Select Field Corners", mouse_callback)
    
    while len(corners) < 4:
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC key
            print("Corner selection cancelled")
            return
    
    # Set field corners
    transformer.set_field_corners(corners)
    print(f"Field corners set: {corners}")
    
    # Close corner selection window
    cv2.destroyWindow("Select Field Corners")
    
    # 自动使用画面四角的代码（已注释）
    # height, width = first_frame.shape[:2]
    # corners = [
    #     (0, 0),                    # 左上角
    #     (width-1, 0),              # 右上角
    #     (width-1, height-1),       # 右下角
    #     (0, height-1)              # 左下角
    # ]
    # transformer.set_field_corners(corners)
    # print(f"Using frame corners as field corners: {corners}")
    
    # 是否需要保存输出视频
    save_output = args.output is not None
    output_writer = None
    
    # 如果需要保存输出视频，初始化视频写入器
    if save_output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 使用mp4v编解码器，更兼容MP4格式
        output_writer = cv2.VideoWriter(
            args.output, 
            fourcc, 
            video_info['fps'], 
            (visualizer.window_width, visualizer.window_height)
        )
    
    while True:
        # 获取下一帧
        frame = video_processor.get_frame()
        if frame is None:
            # 如果没有可用帧，等待一下再试
            time.sleep(0.01)
            continue
        
        # 检测球员
        detections = detector.detect(frame)
        
        # 更新追踪器
        tracks = tracker.update(detections)
        
        # 获取轨迹
        trajectories = tracker.get_trajectories()
        
        # 转换轨迹到俯视图
        top_view_trajectories = {}
        for object_id, trajectory in trajectories.items():
            top_view_trajectory = []
            for point in trajectory:
                top_view_point = transformer.transform_point(point)
                if top_view_point is not None:
                    top_view_trajectory.append(top_view_point)
            top_view_trajectories[object_id] = top_view_trajectory
        
        # 创建俯视图
        top_view = transformer.field_template.copy()
        
        # 更新可视化
        display_image = visualizer.update(frame, top_view, tracks, top_view_trajectories)
        
        # 如果需要保存输出视频
        if save_output and output_writer is not None:
            output_writer.write(display_image)
        
        # 检查键盘输入
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC键
            break
    
    # 清理资源
    video_processor.stop()
    visualizer.close()
    if output_writer is not None:
        output_writer.release()

if __name__ == "__main__":
    main()