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
    parser.add_argument('--start-time', type=float, default=0, help='视频开始时间（分钟），默认为0')
    parser.add_argument('--duration', type=float, default=1, help='处理视频时长（秒），默认为1秒')
    parser.add_argument('--batch-mode', action='store_true', help='批处理模式：先处理完所有帧再输出视频')
    parser.add_argument('--lossless', action='store_true', help='使用无损视频编码（文件会更大）')
    parser.add_argument('--confidence', type=float, default=0.15, help='检测置信度阈值（0.0-1.0），默认为0.15')
    parser.add_argument('--debug', action='store_true', help='启用调试模式，显示检测框和详细信息')
    parser.add_argument('--model-size', type=str, default='s', choices=['n', 's', 'm', 'l', 'x'], 
                        help='YOLO模型大小 (n=最快, s=平衡, m=较高精度, l=高精度, x=最高精度), 默认为s')
    parser.add_argument('--model-version', type=str, default='v10', choices=['v8', 'v10'], 
                        help='YOLO模型版本 (v8=YOLOv8, v10=YOLOv10), 默认为v10')
    # 新增推理参数，提高小目标召回和可控性
    parser.add_argument('--imgsz', type=int, default=1280, help='推理图像尺寸，默认1280（更大的尺寸可提高小目标检测）')
    parser.add_argument('--iou', type=float, default=0.5, help='NMS IoU阈值，默认0.5（降低可减少重复检测）')
    parser.add_argument('--max-det', type=int, default=300, help='每张图像的最大检测数量，默认300')
    parser.add_argument('--augment', action='store_true', help='启用测试时数据增强（TTA），提高检测精度但降低速度')
    parser.add_argument('--agnostic-nms', action='store_true', help='启用类别无关的NMS，可能提高多类别场景的检测效果')
    args = parser.parse_args()
    
    # 初始化视频处理器
    video_processor = VideoProcessor(args.video if args.video else None)
    if not video_processor.open():
        print("无法打开视频源")
        return
    
    # 获取视频信息
    video_info = video_processor.get_video_info()
    print(f"视频信息: {video_info}")
    
    # 如果指定了开始时间，设置视频位置
    if args.start_time > 0:
        start_frame = int(args.start_time * 60 * video_info['fps'])  # 转换分钟到帧数
        if start_frame < video_info['total_frames']:
            success = video_processor.set_frame_position(start_frame)
            if success:
                print(f"视频已设置到 {args.start_time} 分钟位置（第 {start_frame} 帧）")
            else:
                print(f"无法设置视频位置到 {args.start_time} 分钟")
        else:
            print(f"指定的开始时间 {args.start_time} 分钟超出视频长度")
            return
    
    # 计算处理的最大帧数
    max_frames = int(args.duration * video_info['fps'])
    print(f"将处理最多 {max_frames} 帧（{args.duration} 秒）")
    
    # 初始化检测器和追踪器
    detector = PlayerDetector(model_path=args.model if args.model else None, 
                             confidence_threshold=args.confidence,
                             model_size=args.model_size,
                             model_version=args.model_version,
                             imgsz=args.imgsz,
                             iou=args.iou,
                             max_det=args.max_det,
                             augment=args.augment,
                             agnostic_nms=args.agnostic_nms)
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
    
    # 手动选择足球场四个角点
    print("请在窗口中依次点击足球场的四个角点（左上、右上、右下、左下）")
    info_frame = first_frame.copy()
    cv2.putText(info_frame, "Please click the four corners of the football field in order (TL, TR, BR, BL)", 
               (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.putText(info_frame, "Press ESC to cancel", 
               (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    # 创建窗口
    cv2.namedWindow("Select Field Corners", cv2.WINDOW_AUTOSIZE)
    cv2.imshow("Select Field Corners", info_frame)
    cv2.waitKey(30)  # 等待窗口完全创建
    
    # 用户选择角点
    corners = []
    
    def mouse_callback(event, x, y, flags, param):
        nonlocal corners, info_frame
        if event == cv2.EVENT_LBUTTONDOWN:
            corners.append((x, y))
            print(f"已选择角点 {len(corners)}: ({x}, {y})")
            # 在图像上标记角点
            cv2.circle(info_frame, (x, y), 5, (0, 255, 0), -1)
            cv2.putText(info_frame, f"Point {len(corners)}", (x + 10, y + 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            cv2.imshow("Select Field Corners", info_frame)
    
    cv2.setMouseCallback("Select Field Corners", mouse_callback)
    
    while len(corners) < 4:
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC键
            print("角点选择已取消")
            return
    
    # 设置场地角点
    transformer.set_field_corners(corners)
    print(f"足球场角点已设置: {corners}")
    
    # 关闭角点选择窗口
    cv2.destroyWindow("Select Field Corners")
    
    # 添加判断点是否在足球场内的函数
    def is_point_in_field(point, field_corners):
        """
        判断点是否在足球场内（使用多边形内点判断）
        
        Args:
            point: 检测点坐标 (x, y)
            field_corners: 足球场四个角点
            
        Returns:
            bool: 点是否在场地内
        """
        # 使用OpenCV的pointPolygonTest函数
        contour = np.array(field_corners, dtype=np.int32)
        result = cv2.pointPolygonTest(contour, point, False)
        return result >= 0  # >= 0 表示在多边形内或边界上
    
    # 是否需要保存输出视频
    save_output = args.output is not None
    output_writer = None
    
    # 如果需要保存输出视频，初始化视频写入器
    if save_output:
        if args.lossless:
            print("使用无损视频编码（文件会较大）")
            # 尝试使用无损编码器
            fourcc_options = [
                ('FFV1', '使用FFV1无损编码器'),
                ('RGBA', '使用未压缩RGB格式'),
                ('mp4v', '回退到mp4v编码器')
            ]
            
            output_writer = None
            for fourcc_str, desc in fourcc_options:
                try:
                    fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
                    output_writer = cv2.VideoWriter(
                        args.output, 
                        fourcc, 
                        video_info['fps'], 
                        (visualizer.window_width, visualizer.window_height)
                    )
                    if output_writer.isOpened():
                        print(f"成功初始化: {desc}")
                        break
                    else:
                        output_writer.release()
                        output_writer = None
                except Exception as e:
                    print(f"尝试 {fourcc_str} 失败: {e}")
                    if output_writer:
                        output_writer.release()
                        output_writer = None
        else:
            print("使用标准mp4v编码器")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            output_writer = cv2.VideoWriter(
                args.output, 
                fourcc, 
                video_info['fps'], 
                (visualizer.window_width, visualizer.window_height)
            )
    
    while True:
        # 批处理模式：先收集所有帧数据
        if args.batch_mode:
            print(f"批处理模式：开始收集帧数据，总共需要处理 {max_frames} 帧...")
            frames_data = []
            frame_count = 0
            
            while frame_count < max_frames:
                # 获取下一帧
                frame = video_processor.get_frame()
                if frame is None:
                    # 如果没有可用帧，等待一下再试
                    time.sleep(0.01)
                    continue
                
                # 使用YOLO检测球员（不显示可视化）
                detections = detector.detect(frame)
                
                # 过滤出只在足球场内的检测结果（只考虑人员，不过滤球）
                filtered_detections = []
                for detection in detections:
                    x, y, w, h, conf, team_id, class_name = detection
                    # 计算检测框底部中心点（人员脚部位置）
                    center_x = int(x + w / 2)
                    bottom_y = int(y + h)  # 使用底部y坐标
                    
                    # 如果是人员（class_name == 'person'），检查是否在场地内
                    if class_name == 'person':
                        if is_point_in_field((center_x, bottom_y), corners):
                            filtered_detections.append(detection)
                    else:  # 其他物体（如球）不过滤
                        filtered_detections.append(detection)
                
                # 更新追踪器（使用过滤后的检测结果）
                tracks = tracker.update(filtered_detections)
                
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
                
                # 存储帧数据
                frames_data.append({
                    'frame': frame,
                    'tracks': tracks,
                    'top_view': top_view,
                    'top_view_trajectories': top_view_trajectories
                })
                
                frame_count += 1
                
                # 显示进度（百分比）
                progress_percent = (frame_count / max_frames) * 100
                if frame_count % 30 == 0 or frame_count == max_frames:  # 每30帧或最后一帧显示进度
                    print(f"数据收集进度: {frame_count}/{max_frames} 帧 ({progress_percent:.1f}%)")
            
            print(f"数据收集完成，共处理 {len(frames_data)} 帧")
            print("开始生成输出视频...")
            
            # 生成输出视频
            for i, frame_data in enumerate(frames_data):
                # 使用YOLO自带的可视化功能重新检测（仅用于显示）
                display_frame, _ = detector.detect_with_yolo_visualization(frame_data['frame'])
                
                # 更新可视化
                display_image = visualizer.update(
                    display_frame, 
                    frame_data['top_view'], 
                    frame_data['tracks'], 
                    frame_data['top_view_trajectories']
                )
                
                # 写入输出视频
                if save_output and output_writer is not None:
                    output_writer.write(display_image)
                
                # 显示视频生成进度（百分比）
                video_progress_percent = ((i + 1) / len(frames_data)) * 100
                if (i + 1) % 30 == 0 or (i + 1) == len(frames_data):  # 每30帧或最后一帧显示进度
                    print(f"视频生成进度: {i + 1}/{len(frames_data)} 帧 ({video_progress_percent:.1f}%)")
            
            print("批处理模式完成！")
            break
        
        # 实时处理模式
        else:
            frame_count = 0
            while frame_count < max_frames:
                # 获取下一帧
                frame = video_processor.get_frame()
                if frame is None:
                    # 如果没有可用帧，等待一下再试
                    time.sleep(0.01)
                    continue
                
                # 使用YOLO自带的可视化功能检测球员
                display_frame, detections = detector.detect_with_yolo_visualization(frame)
                
                # 过滤出只在足球场内的检测结果（只考虑人员，不过滤球）
                filtered_detections = []
                for detection in detections:
                    x1, y1, x2, y2, conf, cls, team_id = detection
                    # 计算检测框底部中心点（人员脚部位置）
                    center_x = int((x1 + x2) / 2)
                    bottom_y = int(y2)  # 使用底部y坐标
                    
                    # 如果是人员（cls == 0），检查是否在场地内
                    if cls == 0:  # 人员类别
                        if is_point_in_field((center_x, bottom_y), corners):
                            filtered_detections.append(detection)
                    else:  # 其他物体（如球）不过滤
                        filtered_detections.append(detection)
                
                # 更新追踪器（使用过滤后的检测结果）
                tracks = tracker.update(filtered_detections)
                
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
                display_image = visualizer.update(display_frame, top_view, tracks, top_view_trajectories)
                
                # 如果需要保存输出视频
                if save_output and output_writer is not None:
                    output_writer.write(display_image)
                
                # 控制播放速度（根据原视频帧率，放慢4倍）
                if video_info['fps'] > 0:
                    delay = int(1000 / video_info['fps']) * 4  # 毫秒，放慢4倍
                else:
                    delay = 33 * 4  # 默认延迟，放慢4倍
                
                # 检查键盘输入
                key = cv2.waitKey(delay) & 0xFF
                if key == 27:  # ESC键
                    break
                
                frame_count += 1
            break  # 实时模式完成后也退出主循环
        
        # 清理资源
        video_processor.stop()
        visualizer.close()
        if output_writer is not None:
            output_writer.release()

if __name__ == "__main__":
    main()