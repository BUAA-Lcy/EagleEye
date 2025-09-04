import cv2
import numpy as np

class HomographyTransformer:
    """
    单应性变换类
    用于将侧面视角的足球场图像转换为俯视图
    """
    
    def __init__(self, field_width=105, field_height=68):
        """
        初始化单应性变换器
        
        Args:
            field_width: 足球场宽度（米），标准为105米
            field_height: 足球场高度（米），标准为68米
        """
        self.field_width = field_width
        self.field_height = field_height
        self.homography_matrix = None
        self.field_corners = None
        self.top_view_corners = None
        self.top_view_width = 1050  # 10像素/米
        self.top_view_height = 680  # 10像素/米
        
        # 创建俯视图足球场模板
        self.field_template = self._create_field_template()
    
    def set_field_corners(self, corners):
        """
        设置足球场的四个角点坐标（从侧面视角看）
        顺序应为：左上、右上、右下、左下
        
        Args:
            corners: 四个角点坐标列表 [(x1,y1), (x2,y2), (x3,y3), (x4,y4)]
            
        Returns:
            success: 是否成功设置
        """
        if len(corners) != 4:
            print("必须提供4个角点坐标")
            return False
        
        self.field_corners = np.array(corners, dtype=np.float32)
        
        # 设置俯视图中对应的四个角点
        self.top_view_corners = np.array([
            [0, 0],  # 左上
            [self.top_view_width, 0],  # 右上
            [self.top_view_width, self.top_view_height],  # 右下
            [0, self.top_view_height]  # 左下
        ], dtype=np.float32)
        
        # 计算单应性矩阵
        self.homography_matrix = cv2.findHomography(self.field_corners, self.top_view_corners)[0]
        
        return True
    
    def transform_point(self, point):
        """
        将侧面视角中的点转换为俯视图中的点
        
        Args:
            point: 侧面视角中的点坐标 (x, y)
            
        Returns:
            transformed_point: 俯视图中的点坐标 (x', y')
        """
        if self.homography_matrix is None:
            print("请先设置场地角点")
            return None
        
        # 转换点坐标
        point_array = np.array([[point]], dtype=np.float32)
        transformed_point = cv2.perspectiveTransform(point_array, self.homography_matrix)[0][0]
        
        return (int(transformed_point[0]), int(transformed_point[1]))
    
    def transform_image(self, image):
        """
        将侧面视角的图像转换为俯视图
        
        Args:
            image: 输入图像
            
        Returns:
            top_view: 俯视图图像
        """
        if self.homography_matrix is None:
            print("请先设置场地角点")
            return None
        
        # 应用透视变换
        top_view = cv2.warpPerspective(
            image, 
            self.homography_matrix, 
            (self.top_view_width, self.top_view_height)
        )
        
        # 将俯视图与足球场模板合并
        result = self._merge_with_template(top_view)
        
        return result
    
    def _create_field_template(self):
        """
        创建足球场俯视图模板
        
        Returns:
            template: 足球场模板图像
        """
        # 创建空白图像
        template = np.zeros((self.top_view_height, self.top_view_width, 3), dtype=np.uint8)
        
        # 绘制绿色背景（草地）
        template[:, :] = (0, 128, 0)  # 绿色
        
        # 绘制白色线条
        line_color = (255, 255, 255)  # 白色
        line_thickness = 2
        
        # 场地边界
        cv2.rectangle(
            template, 
            (0, 0), 
            (self.top_view_width - 1, self.top_view_height - 1), 
            line_color, 
            line_thickness
        )
        
        # 中线
        cv2.line(
            template, 
            (self.top_view_width // 2, 0), 
            (self.top_view_width // 2, self.top_view_height), 
            line_color, 
            line_thickness
        )
        
        # 中圈
        center_circle_radius = int(9.15 * 10)  # 中圈半径9.15米
        cv2.circle(
            template, 
            (self.top_view_width // 2, self.top_view_height // 2), 
            center_circle_radius, 
            line_color, 
            line_thickness
        )
        
        # 球门区域（左）
        penalty_area_width = int(16.5 * 10)  # 罚球区宽度16.5米
        penalty_area_height = int(40.3 * 10)  # 罚球区高度40.3米
        cv2.rectangle(
            template, 
            (0, (self.top_view_height - penalty_area_height) // 2), 
            (penalty_area_width, (self.top_view_height + penalty_area_height) // 2), 
            line_color, 
            line_thickness
        )
        
        # 球门区域（右）
        cv2.rectangle(
            template, 
            (self.top_view_width - penalty_area_width, (self.top_view_height - penalty_area_height) // 2), 
            (self.top_view_width, (self.top_view_height + penalty_area_height) // 2), 
            line_color, 
            line_thickness
        )
        
        # 球门区（左）
        goal_area_width = int(5.5 * 10)  # 球门区宽度5.5米
        goal_area_height = int(18.3 * 10)  # 球门区高度18.3米
        cv2.rectangle(
            template, 
            (0, (self.top_view_height - goal_area_height) // 2), 
            (goal_area_width, (self.top_view_height + goal_area_height) // 2), 
            line_color, 
            line_thickness
        )
        
        # 球门区（右）
        cv2.rectangle(
            template, 
            (self.top_view_width - goal_area_width, (self.top_view_height - goal_area_height) // 2), 
            (self.top_view_width, (self.top_view_height + goal_area_height) // 2), 
            line_color, 
            line_thickness
        )
        
        # 罚球点（左）
        penalty_spot_dist = int(11 * 10)  # 罚球点距离球门线11米
        cv2.circle(
            template, 
            (penalty_spot_dist, self.top_view_height // 2), 
            5, 
            line_color, 
            -1
        )
        
        # 罚球点（右）
        cv2.circle(
            template, 
            (self.top_view_width - penalty_spot_dist, self.top_view_height // 2), 
            5, 
            line_color, 
            -1
        )
        
        # 罚球弧（左）
        penalty_arc_radius = int(9.15 * 10)  # 罚球弧半径9.15米
        cv2.ellipse(
            template, 
            (penalty_spot_dist, self.top_view_height // 2), 
            (penalty_arc_radius, penalty_arc_radius), 
            0, 
            -45, 
            45, 
            line_color, 
            line_thickness
        )
        
        # 罚球弧（右）
        cv2.ellipse(
            template, 
            (self.top_view_width - penalty_spot_dist, self.top_view_height // 2), 
            (penalty_arc_radius, penalty_arc_radius), 
            0, 
            135, 
            225, 
            line_color, 
            line_thickness
        )
        
        return template
    
    def _merge_with_template(self, top_view):
        """
        将转换后的图像与足球场模板合并
        
        Args:
            top_view: 转换后的俯视图
            
        Returns:
            result: 合并后的图像
        """
        # 创建足球场模板的副本
        result = self.field_template.copy()
        
        # 提取转换图像中的非黑色部分（球员等）
        mask = cv2.cvtColor(top_view, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(mask, 10, 255, cv2.THRESH_BINARY)
        
        # 将非黑色部分合并到模板中
        result = cv2.bitwise_and(result, result, mask=cv2.bitwise_not(mask))
        top_view_masked = cv2.bitwise_and(top_view, top_view, mask=mask)
        result = cv2.add(result, top_view_masked)
        
        return result