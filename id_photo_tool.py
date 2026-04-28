# -*- coding: utf-8 -*-
"""
证件照裁剪换底工具
功能：
1. 支持自定义证件照标准尺寸（1寸、2寸等预设，也可手动输入宽高）
2. 提供手动框选裁剪、AI人脸自动居中裁剪两种模式
3. 支持一键替换背景色（红/白/蓝），边缘自然过渡
4. 处理后图片另存为新文件，支持JPG/PNG格式，不修改原图
5. 完整可运行代码，包含依赖列表、路径自动创建、异常捕获与中文日志

作者：证件照工具开发团队
日期：2026-04-28
"""

import os
import sys
import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageTk, ImageDraw
import logging
from datetime import datetime

# =============================================================================
# 配置与常量定义
# =============================================================================

# 证件照标准尺寸预设 (单位: 像素，以300dpi为标准)
# 1寸: 25mm×35mm = 295×413像素 (300dpi)
# 2寸: 35mm×49mm = 413×579像素 (300dpi)
# 小2寸: 33mm×48mm = 390×567像素 (300dpi)
# 5寸: 89mm×127mm = 1050×1500像素 (300dpi)
STANDARD_SIZES = {
    "1寸": {"width": 295, "height": 413, "ratio": 295/413},
    "2寸": {"width": 413, "height": 579, "ratio": 413/579},
    "小2寸": {"width": 390, "height": 567, "ratio": 390/567},
    "5寸": {"width": 1050, "height": 1500, "ratio": 1050/1500},
    "6寸": {"width": 1200, "height": 1800, "ratio": 1200/1800},
}

# 证件照标准背景色
STANDARD_BACKGROUNDS = {
    "白色": (255, 255, 255),
    "红色": (255, 0, 0),
    "蓝色": (67, 142, 219),  # 标准证件照蓝色
}

# 输出目录
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

# =============================================================================
# 日志配置
# =============================================================================

def setup_logging():
    """配置中文日志"""
    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    log_file = os.path.join(log_dir, f"id_photo_{datetime.now().strftime('%Y%m%d')}.log")
    
    # 创建日志处理器
    logger = logging.getLogger("IDPhotoTool")
    logger.setLevel(logging.DEBUG)
    
    # 避免重复添加处理器
    if logger.handlers:
        return logger
    
    # 文件处理器
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    
    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # 格式化器
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger

logger = setup_logging()

# =============================================================================
# 尝试导入rembg用于AI人像抠图
# =============================================================================

try:
    from rembg import remove
    REMBG_AVAILABLE = True
    logger.info("rembg库加载成功，将使用AI人像抠图")
except ImportError:
    REMBG_AVAILABLE = False
    logger.warning("rembg库未安装，将使用传统分割方法。建议安装: pip install rembg")

# =============================================================================
# 人脸检测类
# =============================================================================

class FaceDetector:
    """人脸检测类，使用OpenCV的Haar级联分类器"""
    
    def __init__(self):
        """初始化人脸检测器"""
        # 加载OpenCV自带的Haar级联分类器
        self.face_cascade = None
        self._load_cascade()
    
    def _load_cascade(self):
        """加载Haar级联分类器"""
        try:
            # 尝试从opencv-python包中加载
            cv2_path = os.path.dirname(cv2.__file__)
            cascade_path = os.path.join(
                cv2_path, 
                'data', 
                'haarcascade_frontalface_default.xml'
            )
            
            if not os.path.exists(cascade_path):
                # 尝试其他可能的路径
                cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
            logger.info(f"人脸检测器加载成功: {cascade_path}")
            
        except Exception as e:
            logger.error(f"人脸检测器加载失败: {str(e)}")
            self.face_cascade = None
    
    def detect_face(self, image_array):
        """
        检测人脸位置
        
        参数:
            image_array: numpy数组格式的图像 (BGR或RGB)
            
        返回:
            (x, y, w, h): 人脸框的坐标和宽高，未检测到返回None
        """
        if self.face_cascade is None:
            logger.warning("人脸检测器未初始化，无法进行人脸检测")
            return None
        
        try:
            # 转换为灰度图
            if len(image_array.shape) == 3:
                gray = cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY)
            else:
                gray = image_array
            
            # 检测人脸
            # scaleFactor: 每次图像缩小的比例
            # minNeighbors: 每个候选矩形需要保留的邻居数
            # minSize: 检测目标的最小尺寸
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(50, 50)
            )
            
            if len(faces) == 0:
                logger.warning("未检测到人脸")
                return None
            
            # 如果检测到多个人脸，选择最大的那个
            if len(faces) > 1:
                logger.info(f"检测到 {len(faces)} 个人脸，选择最大的一个")
                # 按面积排序，选择最大的
                faces = sorted(faces, key=lambda x: x[2] * x[3], reverse=True)
            
            x, y, w, h = faces[0]
            logger.info(f"检测到人脸: x={x}, y={y}, w={w}, h={h}")
            return (x, y, w, h)
            
        except Exception as e:
            logger.error(f"人脸检测失败: {str(e)}")
            return None
    
    def is_available(self):
        """检查人脸检测器是否可用"""
        return self.face_cascade is not None

# =============================================================================
# 图像处理类
# =============================================================================

class ImageProcessor:
    """图像处理类，包含裁剪、换底等核心功能"""
    
    def __init__(self):
        self.face_detector = FaceDetector()
    
    def load_image(self, image_path):
        """
        加载图像
        
        参数:
            image_path: 图像文件路径
            
        返回:
            PIL Image对象，失败返回None
        """
        try:
            if not os.path.exists(image_path):
                logger.error(f"图像文件不存在: {image_path}")
                return None
            
            image = Image.open(image_path)
            
            logger.info(f"成功加载图像: {image_path}, 尺寸: {image.size}, 模式: {image.mode}")
            return image
            
        except Exception as e:
            logger.error(f"加载图像失败: {str(e)}")
            return None
    
    def _get_alpha_mask_from_image(self, image):
        """
        从图像中提取alpha通道掩码
        
        参数:
            image: PIL Image对象
            
        返回:
            alpha掩码 (numpy数组，0-1浮点数)，如果没有alpha通道返回None
        """
        try:
            if image.mode == 'RGBA':
                alpha = np.array(image.split()[-1])
                alpha_mask = alpha.astype(np.float32) / 255.0
                logger.info(f"检测到RGBA图像，提取alpha通道，透明像素比例: {np.mean(alpha_mask < 0.5):.2%}")
                return alpha_mask
            elif image.mode == 'LA':
                alpha = np.array(image.split()[-1])
                alpha_mask = alpha.astype(np.float32) / 255.0
                logger.info(f"检测到LA图像，提取alpha通道")
                return alpha_mask
            elif 'transparency' in image.info:
                transparency = image.info['transparency']
                if isinstance(transparency, bytes):
                    img_rgba = image.convert('RGBA')
                    alpha = np.array(img_rgba.split()[-1])
                    alpha_mask = alpha.astype(np.float32) / 255.0
                    logger.info(f"检测到透明索引图像，提取alpha通道")
                    return alpha_mask
            
            return None
        except Exception as e:
            logger.error(f"提取alpha通道失败: {str(e)}")
            return None
    
    def calculate_crop_area(self, image_size, face_rect, target_ratio, mode='auto'):
        """
        计算裁剪区域
        
        参数:
            image_size: 原图尺寸 (width, height)
            face_rect: 人脸框 (x, y, w, h)，自动模式使用
            target_ratio: 目标宽高比 (width/height)
            mode: 裁剪模式 'auto' 或 'manual'
            
        返回:
            (left, upper, right, lower): 裁剪区域坐标
        """
        img_width, img_height = image_size
        
        if mode == 'auto' and face_rect:
            # 自动模式：根据人脸位置计算裁剪区域
            fx, fy, fw, fh = face_rect
            face_center_x = fx + fw // 2
            face_center_y = fy + fh // 2
            
            # 根据证件照规范，人脸应位于画面中心偏上位置
            # 人脸高度应占照片高度的约50%-70%
            
            # 计算目标裁剪尺寸
            if target_ratio > 1:
                # 横版
                target_height = int(fh * 2.5)
                target_width = int(target_height * target_ratio)
            else:
                # 竖版（证件照通常是竖版）
                target_height = int(fh * 2.5)
                target_width = int(target_height * target_ratio)
            
            # 确保目标尺寸不超过原图
            target_width = min(target_width, img_width)
            target_height = min(target_height, img_height)
            
            # 调整尺寸以保持宽高比
            if target_width / target_height > target_ratio:
                target_width = int(target_height * target_ratio)
            else:
                target_height = int(target_width / target_ratio)
            
            # 计算裁剪位置：人脸中心偏上
            # 人脸中心应位于照片高度的45%位置（从上往下）
            left = max(0, face_center_x - target_width // 2)
            upper = max(0, int(face_center_y - target_height * 0.45))
            
            # 确保不超出边界
            right = min(img_width, left + target_width)
            lower = min(img_height, upper + target_height)
            
            # 重新调整left和upper以确保尺寸正确
            if right - left < target_width:
                left = max(0, right - target_width)
            if lower - upper < target_height:
                upper = max(0, lower - target_height)
            
            # 再次检查边界
            left = max(0, left)
            upper = max(0, upper)
            right = min(img_width, right)
            lower = min(img_height, lower)
            
            logger.info(f"自动裁剪区域: left={left}, upper={upper}, right={right}, lower={lower}")
            return (left, upper, right, lower)
        
        else:
            # 手动模式或自动模式失败：居中裁剪
            if target_ratio > img_width / img_height:
                # 目标更宽，以高度为基准
                target_height = img_height
                target_width = int(target_height * target_ratio)
            else:
                # 目标更高，以宽度为基准
                target_width = img_width
                target_height = int(target_width / target_ratio)
            
            # 居中裁剪
            left = (img_width - target_width) // 2
            upper = (img_height - target_height) // 2
            right = left + target_width
            lower = upper + target_height
            
            logger.info(f"居中裁剪区域: left={left}, upper={upper}, right={right}, lower={lower}")
            return (left, upper, right, lower)
    
    def crop_image(self, image, crop_area, target_size=None):
        """
        裁剪图像
        
        参数:
            image: PIL Image对象
            crop_area: 裁剪区域 (left, upper, right, lower)
            target_size: 目标尺寸 (width, height)，可选
            
        返回:
            裁剪后的PIL Image对象
        """
        try:
            left, upper, right, lower = crop_area
            
            # 裁剪
            cropped = image.crop((left, upper, right, lower))
            
            # 如果指定了目标尺寸，调整大小
            if target_size:
                # 使用Lanczos插值保持质量
                cropped = cropped.resize(target_size, Image.Resampling.LANCZOS)
                logger.info(f"图像已调整大小至: {target_size}")
            
            logger.info(f"图像裁剪完成，尺寸: {cropped.size}")
            return cropped
            
        except Exception as e:
            logger.error(f"图像裁剪失败: {str(e)}")
            return image
    
    def replace_background(self, image, target_color, method='grabcut', face_rect=None):
        """
        替换图像背景
        
        参数:
            image: PIL Image对象
            target_color: 目标背景色 (R, G, B)
            method: 分割方法 'grabcut' 或 'hybrid'
            face_rect: 人脸框 (x, y, w, h)，用于优化分割
            
        返回:
            背景替换后的PIL Image对象
        """
        try:
            if REMBG_AVAILABLE:
                logger.info("使用rembg AI人像抠图...")
                result_image = self._rembg_segmentation(image, target_color)
                if result_image is not None:
                    logger.info(f"rembg背景替换完成，目标颜色: {target_color}")
                    return result_image
                else:
                    logger.warning("rembg处理失败，尝试使用现有alpha通道或传统分割方法")
            
            alpha_mask = self._get_alpha_mask_from_image(image)
            
            if image.mode == 'RGBA':
                img_rgb = image.convert('RGB')
                img_array = np.array(img_rgb)
            elif image.mode == 'RGB':
                img_array = np.array(image)
            else:
                img_rgb = image.convert('RGB')
                img_array = np.array(img_rgb)
            
            if alpha_mask is not None:
                fg_ratio = np.mean(alpha_mask > 0.1)
                bg_ratio = np.mean(alpha_mask < 0.5)
                
                logger.info(f"使用现有alpha通道: 前景比例={fg_ratio:.2%}, 背景比例={bg_ratio:.2%}")
                
                if bg_ratio > 0.05:
                    result = self._apply_alpha_mask(img_array, alpha_mask, target_color)
                    result_image = Image.fromarray(result)
                    logger.info(f"使用现有alpha通道完成背景替换")
                    return result_image
                else:
                    logger.info("alpha通道中背景比例过低，继续使用自动分割")
            
            result = self._smart_segmentation(img_array, target_color, face_rect)
            
            result_image = Image.fromarray(result)
            logger.info(f"背景替换完成，目标颜色: {target_color}")
            return result_image
            
        except Exception as e:
            logger.error(f"背景替换失败: {str(e)}")
            return image
    
    def _rembg_segmentation(self, image, target_color):
        """
        使用rembg进行AI人像抠图
        
        参数:
            image: PIL Image对象
            target_color: 目标背景色 (R, G, B)
            
        返回:
            背景替换后的PIL Image对象，失败返回None
        """
        try:
            if image.mode == 'RGBA':
                input_image = image
            elif image.mode == 'RGB':
                input_image = image
            else:
                input_image = image.convert('RGB')
            
            logger.info(f"调用rembg进行人像分割，图像模式: {input_image.mode}")
            
            result_rgba = remove(input_image)
            
            if result_rgba.mode != 'RGBA':
                logger.warning(f"rembg返回非RGBA图像: {result_rgba.mode}，尝试转换")
                if result_rgba.mode == 'RGB':
                    result_rgba = result_rgba.convert('RGBA')
                else:
                    logger.error("无法处理rembg返回的图像格式")
                    return None
            
            alpha = np.array(result_rgba.split()[-1])
            alpha_mask = alpha.astype(np.float32) / 255.0
            
            fg_ratio = np.mean(alpha_mask > 0.1)
            bg_ratio = np.mean(alpha_mask < 0.5)
            
            logger.info(f"rembg分割结果: 前景比例={fg_ratio:.2%}, 背景比例={bg_ratio:.2%}")
            
            if bg_ratio < 0.01:
                logger.warning("rembg分割结果中背景比例过低，可能检测失败")
                return None
            
            result_rgb = result_rgba.convert('RGB')
            img_array = np.array(result_rgb)
            
            result = self._apply_rembg_alpha(img_array, alpha_mask, target_color)
            
            result_image = Image.fromarray(result)
            
            logger.info("rembg人像抠图完成")
            return result_image
            
        except Exception as e:
            logger.error(f"rembg人像分割失败: {str(e)}")
            import traceback
            traceback.print_exc()
            return None
    
    def _apply_rembg_alpha(self, img_array, alpha_mask, target_color):
        """
        使用rembg生成的alpha掩码替换背景，并确保边缘平滑
        
        参数:
            img_array: RGB图像数组
            alpha_mask: alpha掩码 (0-1浮点数)
            target_color: 目标背景色
            
        返回:
            处理后的图像数组
        """
        try:
            alpha_mask = self._smooth_rembg_alpha(alpha_mask)
            
            background = np.full(img_array.shape, target_color, dtype=np.uint8)
            
            mask_3d = np.stack([alpha_mask] * 3, axis=-1)
            result = img_array.astype(np.float32) * mask_3d + \
                     background.astype(np.float32) * (1 - mask_3d)
            result = result.astype(np.uint8)
            
            result = self._refine_rembg_edges(result, img_array, alpha_mask, target_color)
            
            logger.info("应用rembg alpha掩码完成")
            return result
            
        except Exception as e:
            logger.error(f"应用rembg alpha掩码失败: {str(e)}")
            return img_array
    
    def _smooth_rembg_alpha(self, alpha_mask):
        """
        平滑rembg生成的alpha掩码，消除锯齿和硬边缘
        
        参数:
            alpha_mask: 原始alpha掩码
            
        返回:
            平滑后的alpha掩码
        """
        try:
            alpha_mask = alpha_mask.astype(np.float32)
            
            alpha_mask = np.clip(alpha_mask, 0.0, 1.0)
            
            edge_region = (alpha_mask > 0.02) & (alpha_mask < 0.98)
            
            if np.any(edge_region):
                blurred_3 = cv2.GaussianBlur(alpha_mask, (3, 3), 0)
                blurred_5 = cv2.GaussianBlur(alpha_mask, (5, 5), 0)
                
                hard_edge = (alpha_mask == 0.0) | (alpha_mask == 1.0)
                transition = ~hard_edge
                
                if np.any(transition):
                    alpha_mask = np.where(transition, blurred_5, alpha_mask)
                
                edge_3px = (alpha_mask > 0.05) & (alpha_mask < 0.95)
                if np.any(edge_3px):
                    alpha_mask = np.where(edge_3px, blurred_3, alpha_mask)
            
            contours, _ = cv2.findContours(
                (alpha_mask > 0.5).astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )
            
            if contours:
                boundary_mask = np.zeros(alpha_mask.shape, np.float32)
                cv2.drawContours(boundary_mask, contours, -1, 1, thickness=8)
                
                boundary_region = boundary_mask > 0.5
                if np.any(boundary_region):
                    blurred_boundary = cv2.GaussianBlur(alpha_mask, (7, 7), 0)
                    alpha_mask = np.where(boundary_region, blurred_boundary, alpha_mask)
            
            alpha_mask = np.clip(alpha_mask, 0.0, 1.0)
            
            return alpha_mask
            
        except Exception as e:
            logger.error(f"平滑rembg alpha掩码失败: {str(e)}")
            return alpha_mask
    
    def _refine_rembg_edges(self, result, original, alpha_mask, target_color):
        """
        优化rembg处理后的边缘，消除颜色残留和锯齿
        
        参数:
            result: 当前结果图像
            original: 原始图像
            alpha_mask: alpha掩码
            target_color: 目标背景色
            
        返回:
            优化后的图像
        """
        try:
            edge_region = (alpha_mask > 0.03) & (alpha_mask < 0.97)
            
            if not np.any(edge_region):
                return result
            
            original_float = original.astype(np.float32)
            result_float = result.astype(np.float32)
            target_float = np.array(target_color, dtype=np.float32)
            
            for i in range(3):
                color_diff = np.abs(original_float[:, :, i] - target_float[i])
                
                adjustment = 1.0 - (color_diff / 255.0) * 0.4
                
                edge_float = edge_region.astype(np.float32)
                new_alpha = alpha_mask * (1.0 - edge_float * adjustment * 0.15)
                
                result_float[:, :, i] = (
                    original_float[:, :, i] * new_alpha +
                    target_float[i] * (1.0 - new_alpha)
                )
            
            result_float = np.clip(result_float, 0, 255)
            result = result_float.astype(np.uint8)
            
            kernel_3 = np.ones((3, 3), np.float32) / 9.0
            kernel_5 = np.ones((5, 5), np.float32) / 25.0
            
            edge_3d = np.stack([edge_region.astype(np.float32)] * 3, axis=-1)
            
            strong_edge = (alpha_mask > 0.1) & (alpha_mask < 0.9)
            strong_edge_3d = np.stack([strong_edge.astype(np.float32)] * 3, axis=-1)
            
            for i in range(3):
                blurred_3 = cv2.filter2D(result[:, :, i].astype(np.float32), -1, kernel_3)
                blurred_5 = cv2.filter2D(result[:, :, i].astype(np.float32), -1, kernel_5)
                
                result[:, :, i] = (
                    result[:, :, i].astype(np.float32) * (1 - edge_3d[:, :, i] * 0.2) +
                    blurred_3 * edge_3d[:, :, i] * 0.15 +
                    blurred_5 * strong_edge_3d[:, :, i] * 0.1
                ).astype(np.uint8)
            
            return result
            
        except Exception as e:
            logger.error(f"优化rembg边缘失败: {str(e)}")
            return result
    
    def _apply_alpha_mask(self, img_array, alpha_mask, target_color):
        """
        使用alpha掩码替换背景
        
        参数:
            img_array: RGB图像数组
            alpha_mask: alpha掩码 (0-1浮点数)
            target_color: 目标背景色
            
        返回:
            处理后的图像数组
        """
        try:
            alpha_mask = self._smooth_alpha_mask(alpha_mask)
            
            background = np.full(img_array.shape, target_color, dtype=np.uint8)
            
            mask_3d = np.stack([alpha_mask] * 3, axis=-1)
            result = img_array.astype(np.float32) * mask_3d + \
                     background.astype(np.float32) * (1 - mask_3d)
            result = result.astype(np.uint8)
            
            logger.info("使用alpha掩码完成背景替换")
            return result
            
        except Exception as e:
            logger.error(f"应用alpha掩码失败: {str(e)}")
            return img_array
    
    def _smooth_alpha_mask(self, alpha_mask):
        """
        平滑alpha掩码，消除锯齿
        
        参数:
            alpha_mask: 原始alpha掩码
            
        返回:
            平滑后的alpha掩码
        """
        try:
            alpha_mask = alpha_mask.astype(np.float32)
            
            edge_region = (alpha_mask > 0.05) & (alpha_mask < 0.95)
            
            if np.any(edge_region):
                blurred = cv2.GaussianBlur(alpha_mask, (5, 5), 0)
                alpha_mask = np.where(edge_region, blurred, alpha_mask)
            
            alpha_mask = np.clip(alpha_mask, 0.0, 1.0)
            
            return alpha_mask
            
        except Exception as e:
            logger.error(f"平滑alpha掩码失败: {str(e)}")
            return alpha_mask
    
    def _smart_segmentation(self, img_array, target_color, face_rect=None):
        """
        智能分割方法 - 优先使用颜色阈值，配合GrabCut验证
        
        参数:
            img_array: RGB图像数组
            target_color: 目标背景色
            face_rect: 人脸框
            
        返回:
            处理后的图像数组
        """
        try:
            height, width = img_array.shape[:2]
            
            color_mask = self._detect_background_by_color(img_array, face_rect)
            
            fg_ratio = np.mean(color_mask)
            bg_ratio = 1 - fg_ratio
            
            logger.info(f"颜色阈值分割结果: 前景比例={fg_ratio:.2%}, 背景比例={bg_ratio:.2%}")
            
            if bg_ratio > 0.05 and bg_ratio < 0.95:
                logger.info("颜色阈值分割有效，使用该结果")
                alpha_mask = self._create_smooth_alpha(color_mask, img_array)
            else:
                logger.info("颜色阈值分割效果不佳，尝试GrabCut")
                grabcut_mask = self._improved_grabcut(img_array, face_rect)
                
                grabcut_fg = np.mean(grabcut_mask)
                grabcut_bg = 1 - grabcut_fg
                
                logger.info(f"GrabCut分割结果: 前景比例={grabcut_fg:.2%}, 背景比例={grabcut_bg:.2%}")
                
                if grabcut_bg > 0.05 and grabcut_bg < 0.95:
                    alpha_mask = self._create_smooth_alpha(grabcut_mask, img_array)
                else:
                    logger.warning("所有分割方法效果不佳，使用保守的中心区域分割")
                    conservative_mask = self._conservative_segmentation(img_array, face_rect)
                    alpha_mask = self._create_smooth_alpha(conservative_mask, img_array)
            
            background = np.full(img_array.shape, target_color, dtype=np.uint8)
            
            mask_3d = np.stack([alpha_mask] * 3, axis=-1)
            result = img_array.astype(np.float32) * mask_3d + \
                     background.astype(np.float32) * (1 - mask_3d)
            result = result.astype(np.uint8)
            
            result = self._refine_edges(result, img_array, alpha_mask, target_color)
            
            logger.info("智能分割完成")
            return result
            
        except Exception as e:
            logger.error(f"智能分割失败: {str(e)}")
            return img_array
    
    def _detect_background_by_color(self, img_array, face_rect=None):
        """
        通过颜色统计检测背景区域
        
        参数:
            img_array: RGB图像数组
            face_rect: 人脸框
            
        返回:
            前景掩码 (1=前景, 0=背景)
        """
        try:
            height, width = img_array.shape[:2]
            
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            img_hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
            img_lab = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            
            edge_width = max(5, min(width, height) // 20)
            
            edge_samples = {
                'top': img_array[0:edge_width, :].reshape(-1, 3),
                'bottom': img_array[-edge_width:, :].reshape(-1, 3),
                'left': img_array[:, 0:edge_width].reshape(-1, 3),
                'right': img_array[:, -edge_width:].reshape(-1, 3),
            }
            
            all_edge_pixels = np.vstack(list(edge_samples.values()))
            
            if len(all_edge_pixels) == 0:
                logger.warning("无法获取边缘像素")
                return np.ones((height, width), np.float32)
            
            edge_mean = np.mean(all_edge_pixels, axis=0)
            edge_std = np.std(all_edge_pixels, axis=0)
            edge_std_mean = np.mean(edge_std)
            
            logger.info(f"边缘颜色统计: 均值={edge_mean.astype(int)}, 标准差均值={edge_std_mean:.1f}")
            
            mask = np.ones((height, width), np.float32)
            
            if edge_std_mean < 40:
                logger.info("边缘颜色相对均匀，使用颜色阈值检测背景")
                
                color_threshold = max(30, int(edge_std_mean * 2))
                
                dist_r = np.abs(img_array[:, :, 0] - edge_mean[0])
                dist_g = np.abs(img_array[:, :, 1] - edge_mean[1])
                dist_b = np.abs(img_array[:, :, 2] - edge_mean[2])
                
                color_dist = np.sqrt(dist_r**2 + dist_g**2 + dist_b**2)
                
                bg_mask_color = color_dist < color_threshold
                
                img_hsv_float = img_hsv.astype(np.float32)
                edge_hsv = cv2.cvtColor(all_edge_pixels.reshape(1, -1, 3), cv2.COLOR_RGB2HSV)[0]
                edge_hsv_mean = np.mean(edge_hsv, axis=0)
                
                h_dist = np.minimum(
                    np.abs(img_hsv_float[:, :, 0] - edge_hsv_mean[0]),
                    180 - np.abs(img_hsv_float[:, :, 0] - edge_hsv_mean[0])
                )
                s_dist = np.abs(img_hsv_float[:, :, 1] - edge_hsv_mean[1])
                v_dist = np.abs(img_hsv_float[:, :, 2] - edge_hsv_mean[2])
                
                hsv_dist = np.sqrt(h_dist**2 + s_dist**2 + v_dist**2)
                bg_mask_hsv = hsv_dist < 50
                
                bg_mask = np.logical_and(bg_mask_color, bg_mask_hsv)
                
                mask = np.where(bg_mask, 0.0, 1.0)
                
                if face_rect:
                    fx, fy, fw, fh = face_rect
                    
                    expand_x = int(fw * 0.8)
                    expand_y = int(fh * 3.0)
                    
                    roi_x1 = max(0, fx - expand_x)
                    roi_y1 = max(0, fy - int(fh * 1.0))
                    roi_x2 = min(width, fx + fw + expand_x)
                    roi_y2 = min(height, fy + fh + expand_y)
                    
                    mask[roi_y1:roi_y2, roi_x1:roi_x2] = 1.0
                    logger.info(f"保护人脸区域: ({roi_x1},{roi_y1})-({roi_x2},{roi_y2})")
                
                center_x = width // 2
                center_y = height // 2
                center_radius_w = width // 4
                center_radius_h = height // 4
                
                y_coords, x_coords = np.ogrid[:height, :width]
                dist_from_center_x = (x_coords - center_x) / center_radius_w
                dist_from_center_y = (y_coords - center_y) / center_radius_h
                dist_from_center = np.sqrt(dist_from_center_x**2 + dist_from_center_y**2)
                
                center_mask = (dist_from_center <= 1.0).astype(np.float32)
                mask = np.maximum(mask, center_mask)
            else:
                logger.info("边缘颜色不均匀，无法通过颜色阈值检测背景")
                mask = self._conservative_segmentation(img_array, face_rect)
            
            return mask.astype(np.float32)
            
        except Exception as e:
            logger.error(f"颜色背景检测失败: {str(e)}")
            return np.ones(img_array.shape[:2], np.float32)
    
    def _improved_grabcut(self, img_array, face_rect=None):
        """
        改进的GrabCut分割 - 更保守的策略
        
        参数:
            img_array: RGB图像数组
            face_rect: 人脸框
            
        返回:
            前景掩码
        """
        try:
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            height, width = img_bgr.shape[:2]
            
            mask = np.zeros(img_bgr.shape[:2], np.uint8)
            bgdModel = np.zeros((1, 65), np.float64)
            fgdModel = np.zeros((1, 65), np.float64)
            
            if face_rect:
                fx, fy, fw, fh = face_rect
                
                rect_x = max(0, int(fx - fw * 0.3))
                rect_y = max(0, int(fy - fh * 0.5))
                rect_w = min(width - rect_x, int(fw * 1.6))
                rect_h = min(height - rect_y, int(fh * 3.0))
                
                rect = (rect_x, rect_y, rect_w, rect_h)
                logger.info(f"GrabCut使用人脸定义初始矩形: {rect}")
            else:
                rect_x = int(width * 0.25)
                rect_y = int(height * 0.15)
                rect_w = int(width * 0.50)
                rect_h = int(height * 0.70)
                rect = (rect_x, rect_y, rect_w, rect_h)
                logger.info(f"GrabCut使用默认初始矩形: {rect}")
            
            cv2.grabCut(
                img_bgr, mask, rect, bgdModel, fgdModel,
                5, cv2.GC_INIT_WITH_RECT
            )
            
            gc_bgd = 0
            gc_fgd = 1
            gc_pr_bgd = 2
            gc_pr_fgd = 3
            
            fg_mask = np.where(
                (mask == gc_fgd),
                1, 0
            ).astype(np.uint8)
            
            pr_fg_mask = np.where(
                (mask == gc_pr_fgd),
                1, 0
            ).astype(np.uint8)
            
            bg_mask = np.where(
                (mask == gc_bgd) | (mask == gc_pr_bgd),
                1, 0
            ).astype(np.uint8)
            
            logger.info(f"GrabCut结果: 确定前景={np.sum(fg_mask)}, 可能前景={np.sum(pr_fg_mask)}, 背景={np.sum(bg_mask)}")
            
            final_mask = fg_mask.astype(np.float32)
            
            if np.sum(pr_fg_mask) > 0 and np.sum(bg_mask) > 0:
                pr_fg_region = (pr_fg_mask == 1)
                
                img_lab = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
                
                fg_pixels = img_lab[fg_mask == 1]
                bg_pixels = img_lab[bg_mask == 1]
                
                if len(fg_pixels) > 10 and len(bg_pixels) > 10:
                    fg_mean = np.mean(fg_pixels, axis=0)
                    bg_mean = np.mean(bg_pixels, axis=0)
                    
                    pr_pixels = img_lab[pr_fg_region]
                    
                    dist_to_fg = np.sqrt(np.sum((pr_pixels - fg_mean)**2, axis=1))
                    dist_to_bg = np.sqrt(np.sum((pr_pixels - bg_mean)**2, axis=1))
                    
                    is_fg = dist_to_fg < dist_to_bg
                    
                    final_mask[pr_fg_region] = np.where(is_fg, 1.0, 0.0)
                else:
                    final_mask[pr_fg_region] = 0.5
            else:
                final_mask = np.maximum(final_mask, pr_fg_mask.astype(np.float32) * 0.3)
            
            if face_rect:
                fx, fy, fw, fh = face_rect
                expand_x = int(fw * 0.5)
                expand_y = int(fh * 2.0)
                roi_x1 = max(0, fx - expand_x)
                roi_y1 = max(0, fy - int(fh * 0.5))
                roi_x2 = min(width, fx + fw + expand_x)
                roi_y2 = min(height, fy + fh + expand_y)
                final_mask[roi_y1:roi_y2, roi_x1:roi_x2] = np.maximum(
                    final_mask[roi_y1:roi_y2, roi_x1:roi_x2], 0.8
                )
            
            return final_mask
            
        except Exception as e:
            logger.error(f"改进的GrabCut失败: {str(e)}")
            return np.ones(img_array.shape[:2], np.float32)
    
    def _conservative_segmentation(self, img_array, face_rect=None):
        """
        保守的分割方法 - 仅当其他方法都失败时使用
        
        参数:
            img_array: RGB图像数组
            face_rect: 人脸框
            
        返回:
            前景掩码
        """
        try:
            height, width = img_array.shape[:2]
            mask = np.ones((height, width), np.float32)
            
            if face_rect:
                fx, fy, fw, fh = face_rect
                
                expand_x = int(fw * 1.0)
                expand_y = int(fh * 3.5)
                
                roi_x1 = max(0, fx - expand_x)
                roi_y1 = max(0, fy - int(fh * 1.0))
                roi_x2 = min(width, fx + fw + expand_x)
                roi_y2 = min(height, fy + fh + expand_y)
                
                mask[:] = 0.0
                mask[roi_y1:roi_y2, roi_x1:roi_x2] = 1.0
                
                logger.info(f"保守分割: 使用人脸区域定义前景")
            else:
                center_x = width // 2
                center_y = height // 2
                
                roi_w = int(width * 0.6)
                roi_h = int(height * 0.8)
                
                roi_x1 = max(0, center_x - roi_w // 2)
                roi_y1 = max(0, center_y - roi_h // 2)
                roi_x2 = min(width, roi_x1 + roi_w)
                roi_y2 = min(height, roi_y1 + roi_h)
                
                mask[:] = 0.0
                mask[roi_y1:roi_y2, roi_x1:roi_x2] = 1.0
                
                logger.info(f"保守分割: 使用中心区域定义前景")
            
            return mask
            
        except Exception as e:
            logger.error(f"保守分割失败: {str(e)}")
            return np.ones(img_array.shape[:2], np.float32)
    
    def _create_smooth_alpha(self, mask, img_array):
        """
        创建平滑的alpha掩码
        
        参数:
            mask: 二值掩码 (0-1)
            img_array: RGB图像数组
            
        返回:
            平滑的alpha掩码
        """
        try:
            mask = mask.astype(np.float32)
            
            mask_uint8 = (mask * 255).astype(np.uint8)
            
            contours, _ = cv2.findContours(
                mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            
            boundary_mask = np.zeros(mask.shape, np.float32)
            if contours:
                cv2.drawContours(boundary_mask, contours, -1, 1, thickness=15)
            
            blurred_5 = cv2.GaussianBlur(mask, (5, 5), 0)
            blurred_11 = cv2.GaussianBlur(mask, (11, 11), 0)
            blurred_15 = cv2.GaussianBlur(mask, (15, 15), 0)
            
            alpha = blurred_11.copy()
            
            boundary_region = boundary_mask > 0.3
            alpha[boundary_region] = blurred_15[boundary_region]
            
            inner_region = (mask > 0.9) & (boundary_mask < 0.1)
            alpha[inner_region] = 1.0
            
            edge_region = (alpha > 0.05) & (alpha < 0.95)
            if np.any(edge_region):
                edge_blurred = cv2.GaussianBlur(alpha, (3, 3), 0)
                alpha = np.where(edge_region, edge_blurred, alpha)
            
            alpha = np.clip(alpha, 0.0, 1.0)
            
            return alpha
            
        except Exception as e:
            logger.error(f"创建平滑alpha失败: {str(e)}")
            return cv2.GaussianBlur(mask.astype(np.float32), (11, 11), 0)
    
    def _refine_edges(self, result, original, alpha_mask, target_color):
        """
        优化边缘颜色，消除锯齿和颜色残留
        
        参数:
            result: 当前结果图像
            original: 原始图像
            alpha_mask: alpha掩码
            target_color: 目标背景色
            
        返回:
            优化后的图像
        """
        try:
            edge_region = (alpha_mask > 0.05) & (alpha_mask < 0.95)
            
            if not np.any(edge_region):
                return result
            
            original_float = original.astype(np.float32)
            result_float = result.astype(np.float32)
            target_float = np.array(target_color, dtype=np.float32)
            
            for i in range(3):
                color_diff = np.abs(original_float[:, :, i] - target_float[i])
                
                adjustment = 1.0 - (color_diff / 255.0) * 0.5
                
                edge_float = edge_region.astype(np.float32)
                new_alpha = alpha_mask * (1.0 - edge_float * adjustment * 0.2)
                
                result_float[:, :, i] = (
                    original_float[:, :, i] * new_alpha +
                    target_float[i] * (1.0 - new_alpha)
                )
            
            result_float = np.clip(result_float, 0, 255)
            result = result_float.astype(np.uint8)
            
            kernel = np.ones((3, 3), np.float32) / 9.0
            edge_3d = np.stack([edge_region.astype(np.float32)] * 3, axis=-1)
            
            for i in range(3):
                blurred = cv2.filter2D(result[:, :, i].astype(np.float32), -1, kernel)
                result[:, :, i] = (
                    result[:, :, i].astype(np.float32) * (1 - edge_3d[:, :, i] * 0.25) +
                    blurred * edge_3d[:, :, i] * 0.25
                ).astype(np.uint8)
            
            return result
            
        except Exception as e:
            logger.error(f"边缘优化失败: {str(e)}")
            return result
    
    def _grabcut_segmentation_v2(self, img_array, target_color, face_rect=None):
        """
        修复版GrabCut分割 - 正确处理掩码逻辑
        
        关键修复：
        1. 正确的掩码逻辑：GC_BGD(0)和GC_PR_BGD(2)都是背景
        2. 更保守的形态学操作，避免删除人物部分
        3. 人脸区域强制保护
        4. 简化但有效的边缘过渡
        
        参数:
            img_array: RGB格式图像数组
            target_color: 目标背景色
            face_rect: 人脸框
            
        返回:
            处理后的图像数组
        """
        try:
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            height, width = img_bgr.shape[:2]
            
            mask = np.zeros(img_bgr.shape[:2], np.uint8)
            bgdModel = np.zeros((1, 65), np.float64)
            fgdModel = np.zeros((1, 65), np.float64)
            
            if face_rect:
                fx, fy, fw, fh = face_rect
                
                rect_x = max(0, int(fx - fw * 0.5))
                rect_y = max(0, int(fy - fh * 1.5))
                rect_w = min(width - rect_x, int(fw * 2.0))
                rect_h = min(height - rect_y, int(fh * 5.0))
                
                rect = (rect_x, rect_y, rect_w, rect_h)
                logger.info(f"使用人脸定义初始矩形: {rect}")
            else:
                rect = (
                    int(width * 0.15),
                    int(height * 0.05),
                    int(width * 0.70),
                    int(height * 0.90)
                )
                logger.info(f"使用默认初始矩形: {rect}")
            
            cv2.grabCut(
                img_bgr, mask, rect, bgdModel, fgdModel,
                8, cv2.GC_INIT_WITH_RECT
            )
            
            gc_bgd = 0
            gc_fgd = 1
            gc_pr_bgd = 2
            gc_pr_fgd = 3
            
            fg_mask = np.where(
                (mask == gc_fgd) | (mask == gc_pr_fgd),
                1, 0
            ).astype(np.uint8)
            
            bg_mask = np.where(
                (mask == gc_bgd) | (mask == gc_pr_bgd),
                1, 0
            ).astype(np.uint8)
            
            logger.info(f"GrabCut完成: 前景像素={np.sum(fg_mask)}, 背景像素={np.sum(bg_mask)}")
            
            fg_mask = self._refine_mask_v2(fg_mask, img_bgr, face_rect, is_foreground=True)
            
            alpha_mask = self._create_alpha_mask_v2(fg_mask, img_bgr)
            
            background = np.full(img_array.shape, target_color, dtype=np.uint8)
            
            mask_3d = np.stack([alpha_mask] * 3, axis=-1)
            result = img_array.astype(np.float32) * mask_3d + \
                     background.astype(np.float32) * (1 - mask_3d)
            result = result.astype(np.uint8)
            
            result = self._smooth_edge_v2(result, img_array, alpha_mask, target_color)
            
            logger.info("修复版GrabCut分割完成")
            return result
            
        except Exception as e:
            logger.error(f"修复版GrabCut失败: {str(e)}，使用鲁棒分割")
            return self._robust_segmentation(img_array, target_color, face_rect)
    
    def _hybrid_segmentation(self, img_array, target_color, face_rect=None):
        """
        混合分割方法：结合颜色阈值、边缘检测和形态学操作
        
        参数:
            img_array: numpy数组格式的图像 (RGB)
            target_color: 目标背景色 (R, G, B)
            face_rect: 人脸框 (x, y, w, h)
            
        返回:
            分割后的图像numpy数组
        """
        try:
            height, width = img_array.shape[:2]
            
            # 转换为不同颜色空间
            img_hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
            img_lab = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            
            # 创建初始掩码
            mask = np.zeros(gray.shape, np.uint8)
            
            # 如果有人脸信息，人脸区域肯定是前景
            if face_rect:
                fx, fy, fw, fh = face_rect
                # 扩展人脸区域
                expand_x = int(fw * 0.5)
                expand_y = int(fh * 2.0)
                roi_x1 = max(0, fx - expand_x)
                roi_y1 = max(0, fy - expand_y // 2)
                roi_x2 = min(width, fx + fw + expand_x)
                roi_y2 = min(height, fy + fh + expand_y)
                mask[roi_y1:roi_y2, roi_x1:roi_x2] = 1
                logger.info(f"基于人脸信息创建初始前景区域")
            
            # 方法1: 使用Canny边缘检测 + 轮廓
            edges = cv2.Canny(gray, 30, 100)
            
            # 使用不同大小的核进行形态学操作
            kernel_small = np.ones((3, 3), np.uint8)
            kernel_medium = np.ones((7, 7), np.uint8)
            kernel_large = np.ones((15, 15), np.uint8)
            
            # 膨胀边缘以连接断开的部分
            edges_dilated = cv2.dilate(edges, kernel_medium, iterations=2)
            
            # 查找轮廓
            contours, _ = cv2.findContours(
                edges_dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            
            # 填充轮廓
            mask_contour = np.zeros(gray.shape, np.uint8)
            if contours:
                # 按面积排序
                contours = sorted(contours, key=cv2.contourArea, reverse=True)
                # 填充较大的轮廓
                min_area = width * height * 0.01  # 至少占画面1%
                for contour in contours:
                    area = cv2.contourArea(contour)
                    if area > min_area:
                        cv2.drawContours(mask_contour, [contour], 0, 1, -1)
            
            # 方法2: 使用颜色阈值检测背景
            # 假设背景是相对均匀的颜色，采样图像边缘
            edge_samples = []
            edge_width = 20  # 采样边缘20像素宽度
            
            # 采样四个边缘
            edge_samples.extend(gray[0:edge_width, :].flatten())  # 上边
            edge_samples.extend(gray[-edge_width:, :].flatten())  # 下边
            edge_samples.extend(gray[:, 0:edge_width].flatten())  # 左边
            edge_samples.extend(gray[:, -edge_width:].flatten())  # 右边
            
            # 计算边缘颜色的统计值
            if edge_samples:
                edge_mean = np.mean(edge_samples)
                edge_std = np.std(edge_samples)
                
                # 如果边缘颜色相对均匀，使用颜色阈值
                if edge_std < 30:  # 标准差小表示颜色均匀
                    # 灰度阈值
                    lower_bg = max(0, edge_mean - 40)
                    upper_bg = min(255, edge_mean + 40)
                    
                    # 创建背景掩码
                    bg_mask_gray = cv2.inRange(gray, int(lower_bg), int(upper_bg))
                    
                    # 同时考虑HSV空间的饱和度（背景通常饱和度较低）
                    s_channel = img_hsv[:, :, 1]
                    bg_mask_sat = cv2.inRange(s_channel, 0, 60)  # 低饱和度
                    
                    # 结合两个掩码
                    bg_mask = cv2.bitwise_and(bg_mask_gray, bg_mask_sat)
                    
                    # 背景掩码取反得到前景掩码
                    mask_color = cv2.bitwise_not(bg_mask) // 255
                else:
                    # 边缘颜色不均匀，不使用颜色阈值
                    mask_color = np.ones(gray.shape, np.uint8)
            else:
                mask_color = np.ones(gray.shape, np.uint8)
            
            # 合并所有掩码
            # 人脸区域掩码 + 轮廓掩码 + 颜色掩码
            combined_mask = np.zeros(gray.shape, np.uint8)
            
            # 如果有人脸区域，优先使用
            if face_rect:
                combined_mask = mask.copy()
                # 与轮廓掩码进行或操作
                combined_mask = cv2.bitwise_or(combined_mask, mask_contour)
                # 与颜色掩码进行与操作（保留颜色掩码认为是前景的区域）
                combined_mask = cv2.bitwise_or(combined_mask, mask_color)
            else:
                # 没有人脸时，主要使用轮廓和颜色
                combined_mask = cv2.bitwise_or(mask_contour, mask_color)
            
            # 形态学优化
            combined_mask = self._refine_mask(combined_mask, cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR), face_rect)
            
            # 创建alpha掩码
            alpha_mask = self._create_alpha_mask(combined_mask, cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR))
            
            # 创建目标背景
            background = np.full(img_array.shape, target_color, dtype=np.uint8)
            
            # 混合前景和背景
            mask_3d = np.stack([alpha_mask] * 3, axis=-1)
            result = (img_array * mask_3d + background * (1 - mask_3d)).astype(np.uint8)
            
            # 边缘颜色校正
            result = self._edge_color_correction(result, img_array, alpha_mask, target_color)
            
            logger.info("混合分割完成")
            return result
            
        except Exception as e:
            logger.error(f"混合分割失败: {str(e)}")
            return img_array
    
    def _refine_mask(self, mask, img_bgr, face_rect=None):
        """
        优化掩码：使用形态学操作
        
        参数:
            mask: 输入二值掩码 (0或1)
            img_bgr: BGR格式图像
            face_rect: 人脸框
            
        返回:
            优化后的二值掩码
        """
        try:
            height, width = mask.shape[:2]
            
            # 确保掩码是uint8类型
            mask = mask.astype(np.uint8)
            
            # 创建不同大小的结构元素
            kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            kernel_medium = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            
            # 如果有人脸，确保人脸区域始终是前景
            if face_rect:
                fx, fy, fw, fh = face_rect
                # 扩展人脸区域
                expand_x = int(fw * 0.3)
                expand_y = int(fh * 1.5)
                roi_x1 = max(0, fx - expand_x)
                roi_y1 = max(0, fy - expand_y // 2)
                roi_x2 = min(width, fx + fw + expand_x)
                roi_y2 = min(height, fy + fh + expand_y)
                
                # 强制设置为前景
                mask[roi_y1:roi_y2, roi_x1:roi_x2] = 1
            
            # 形态学闭运算：填充前景中的小孔
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_medium)
            
            # 形态学开运算：去除小的前景噪点
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_small)
            
            # 移除小的连通区域
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            
            if num_labels > 1:
                # 按面积排序（跳过背景标签0）
                areas = stats[1:, cv2.CC_STAT_AREA]
                if len(areas) > 0:
                    max_area_idx = np.argmax(areas) + 1  # +1是因为跳过了背景
                    
                    # 创建新掩码，只保留最大的连通区域
                    new_mask = np.zeros(mask.shape, np.uint8)
                    new_mask[labels == max_area_idx] = 1
                    
                    # 但是如果有人脸区域，需要保留
                    if face_rect:
                        fx, fy, fw, fh = face_rect
                        roi_x1 = max(0, fx - int(fw * 0.3))
                        roi_y1 = max(0, fy - int(fh * 0.5))
                        roi_x2 = min(width, fx + fw + int(fw * 0.3))
                        roi_y2 = min(height, fy + fh + int(fh * 1.0))
                        new_mask[roi_y1:roi_y2, roi_x1:roi_x2] = 1
                    
                    mask = new_mask
            
            # 最后再做一次闭运算确保连通
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_large)
            
            return mask.astype(np.float32)
            
        except Exception as e:
            logger.error(f"掩码优化失败: {str(e)}")
            return mask.astype(np.float32)
    
    def _create_alpha_mask(self, mask, img_bgr):
        """
        创建精细的alpha掩码，实现自然的边缘过渡
        
        参数:
            mask: 二值掩码 (0或1)
            img_bgr: BGR格式图像，用于边缘检测辅助
            
        返回:
            alpha掩码 (0.0到1.0之间的浮点数)
        """
        try:
            # 确保掩码是float32
            mask = mask.astype(np.float32)
            
            # 方法1: 距离变换 + 高斯模糊
            # 计算距离变换
            dist_transform = cv2.distanceTransform(
                mask.astype(np.uint8), 
                cv2.DIST_L2, 
                5
            )
            
            # 归一化距离变换
            dist_normalized = cv2.normalize(dist_transform, None, 0, 1, cv2.NORM_MINMAX)
            
            # 方法2: 边缘检测辅助
            # 检测图像边缘
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            
            # 膨胀边缘
            kernel = np.ones((5, 5), np.uint8)
            edges_dilated = cv2.dilate(edges, kernel, iterations=2)
            
            # 方法3: 多级高斯模糊
            # 对原始掩码进行不同程度的模糊
            blurred_weak = cv2.GaussianBlur(mask, (7, 7), 0)
            blurred_medium = cv2.GaussianBlur(mask, (15, 15), 0)
            blurred_strong = cv2.GaussianBlur(mask, (31, 31), 0)
            
            # 组合多种方法
            # 核心区域：完全不透明
            # 过渡区域：基于距离和模糊
            # 边缘区域：使用图像边缘信息
            
            # 找到掩码的边界
            contours, _ = cv2.findContours(
                mask.astype(np.uint8), 
                cv2.RETR_EXTERNAL, 
                cv2.CHAIN_APPROX_SIMPLE
            )
            
            # 创建边界掩码
            boundary_mask = np.zeros(mask.shape, np.float32)
            if contours:
                cv2.drawContours(boundary_mask, contours, -1, 1, thickness=15)
            
            # 组合alpha
            # 基础：使用中等模糊
            alpha = blurred_medium.copy()
            
            # 在边界区域，使用更强的模糊以获得更平滑的过渡
            boundary_region = boundary_mask > 0.5
            alpha[boundary_region] = blurred_strong[boundary_region]
            
            # 在距离变换值高的区域（远离边界），确保完全不透明
            far_from_edge = dist_normalized > 0.3
            alpha[far_from_edge] = 1.0
            
            # 在非常接近背景的区域，使用更柔和的过渡
            near_edge = (dist_normalized > 0.05) & (dist_normalized <= 0.2)
            alpha[near_edge] = blurred_weak[near_edge] * 0.7 + alpha[near_edge] * 0.3
            
            # 确保alpha在0-1范围内
            alpha = np.clip(alpha, 0.0, 1.0)
            
            # 最后再做一次轻微的整体模糊，确保过渡自然
            alpha = cv2.GaussianBlur(alpha, (3, 3), 0)
            alpha = np.clip(alpha, 0.0, 1.0)
            
            return alpha
            
        except Exception as e:
            logger.error(f"创建alpha掩码失败: {str(e)}")
            # 降级到简单模糊
            return cv2.GaussianBlur(mask.astype(np.float32), (15, 15), 0)
    
    def _edge_color_correction(self, result, original, alpha_mask, target_color):
        """
        边缘颜色校正：消除边缘处的颜色残留
        
        参数:
            result: 当前结果图像
            original: 原始图像
            alpha_mask: alpha掩码
            target_color: 目标背景色
            
        返回:
            颜色校正后的图像
        """
        try:
            # 找到边缘区域（alpha在0.1到0.9之间的区域）
            edge_region = (alpha_mask > 0.1) & (alpha_mask < 0.9)
            
            if not np.any(edge_region):
                return result
            
            # 对边缘区域进行颜色修正
            # 将边缘像素与目标背景色进行更自然的混合
            
            # 计算原始颜色与目标颜色的差异
            original_float = original.astype(np.float32)
            target_float = np.array(target_color, dtype=np.float32)
            
            # 对每个边缘像素，根据其与背景色的相似性调整alpha
            # 计算颜色距离（简化版）
            for i in range(3):
                color_diff = np.abs(original_float[:, :, i] - target_float[i])
                # 颜色越接近目标色，越应该被视为背景
                adjustment = 1.0 - (color_diff / 255.0) * 0.5
                
                # 只在边缘区域应用
                adjustment_mask = edge_region.astype(np.float32)
                adjusted_alpha = alpha_mask * (1.0 - adjustment_mask * adjustment * 0.3)
                
                # 重新混合
                result_float = result.astype(np.float32)
                result_float[:, :, i] = (
                    original_float[:, :, i] * adjusted_alpha + 
                    target_float[i] * (1.0 - adjusted_alpha)
                )
                
                result = result_float.astype(np.uint8)
            
            return result
            
        except Exception as e:
            logger.error(f"边缘颜色校正失败: {str(e)}")
            return result
    
    def _refine_mask_v2(self, mask, img_bgr, face_rect=None, is_foreground=True):
        """
        修复版掩码优化 - 更保守的策略，保护人物身体部分
        
        关键改进：
        1. 不激进地删除连通区域
        2. 优先保护人脸和中心区域
        3. 更保守的形态学操作
        
        参数:
            mask: 输入二值掩码
            img_bgr: BGR图像
            face_rect: 人脸框
            is_foreground: 是否是前景掩码
            
        返回:
            优化后的掩码
        """
        try:
            height, width = mask.shape[:2]
            mask = mask.astype(np.uint8)
            
            kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            kernel_medium = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            
            if face_rect:
                fx, fy, fw, fh = face_rect
                expand_x = int(fw * 0.5)
                expand_y = int(fh * 3.0)
                roi_x1 = max(0, fx - expand_x)
                roi_y1 = max(0, fy - int(fh * 1.0))
                roi_x2 = min(width, fx + fw + expand_x)
                roi_y2 = min(height, fy + fh + expand_y)
                
                mask[roi_y1:roi_y2, roi_x1:roi_x2] = 1
                logger.info(f"保护人脸区域: ({roi_x1},{roi_y1})-({roi_x2},{roi_y2})")
            
            center_x = width // 2
            center_y = height // 2
            center_radius = min(width, height) // 4
            
            y_coords, x_coords = np.ogrid[:height, :width]
            dist_from_center = np.sqrt((x_coords - center_x)**2 + (y_coords - center_y)**2)
            center_mask = (dist_from_center <= center_radius).astype(np.uint8)
            
            mask = cv2.bitwise_or(mask, center_mask)
            
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_medium)
            mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel_small)
            
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            
            if num_labels > 1:
                areas = stats[1:, cv2.CC_STAT_AREA]
                if len(areas) > 0:
                    min_area = height * width * 0.02
                    
                    new_mask = np.zeros(mask.shape, np.uint8)
                    
                    for i in range(1, num_labels):
                        if stats[i, cv2.CC_STAT_AREA] >= min_area:
                            new_mask[labels == i] = 1
                    
                    if face_rect:
                        fx, fy, fw, fh = face_rect
                        roi_x1 = max(0, fx - int(fw * 0.3))
                        roi_y1 = max(0, fy - int(fh * 0.5))
                        roi_x2 = min(width, fx + fw + int(fw * 0.3))
                        roi_y2 = min(height, fy + fh + int(fh * 1.5))
                        new_mask[roi_y1:roi_y2, roi_x1:roi_x2] = 1
                    
                    mask = new_mask
            
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_medium)
            
            logger.info(f"掩码优化完成: 前景像素={np.sum(mask)}")
            return mask.astype(np.float32)
            
        except Exception as e:
            logger.error(f"掩码优化v2失败: {str(e)}")
            return mask.astype(np.float32)
    
    def _create_alpha_mask_v2(self, mask, img_bgr):
        """
        简化但更有效的alpha掩码创建
        
        参数:
            mask: 二值掩码
            img_bgr: BGR图像
            
        返回:
            alpha掩码 (0.0-1.0)
        """
        try:
            mask = mask.astype(np.float32)
            
            kernel_5 = (5, 5)
            kernel_11 = (11, 11)
            kernel_15 = (15, 15)
            
            blurred_5 = cv2.GaussianBlur(mask, kernel_5, 0)
            blurred_11 = cv2.GaussianBlur(mask, kernel_11, 0)
            blurred_15 = cv2.GaussianBlur(mask, kernel_15, 0)
            
            contours, _ = cv2.findContours(
                mask.astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )
            
            boundary_mask = np.zeros(mask.shape, np.float32)
            if contours:
                cv2.drawContours(boundary_mask, contours, -1, 1, thickness=20)
            
            alpha = blurred_11.copy()
            
            boundary_region = boundary_mask > 0.3
            alpha[boundary_region] = blurred_15[boundary_region]
            
            inner_region = (mask > 0.9) & (boundary_mask < 0.1)
            alpha[inner_region] = 1.0
            
            edge_region = (alpha > 0.05) & (alpha < 0.95)
            alpha_edge = alpha[edge_region]
            alpha_edge = cv2.GaussianBlur(alpha_edge.reshape(-1, 1), (1, 3), 0).flatten()
            alpha[edge_region] = alpha_edge
            
            alpha = np.clip(alpha, 0.0, 1.0)
            
            alpha = cv2.GaussianBlur(alpha, (3, 3), 0)
            alpha = np.clip(alpha, 0.0, 1.0)
            
            return alpha
            
        except Exception as e:
            logger.error(f"创建alpha掩码v2失败: {str(e)}")
            return cv2.GaussianBlur(mask.astype(np.float32), (11, 11), 0)
    
    def _smooth_edge_v2(self, result, original, alpha_mask, target_color):
        """
        简化版边缘平滑 - 减少锯齿和颜色残留
        
        参数:
            result: 当前结果
            original: 原始图像
            alpha_mask: alpha掩码
            target_color: 目标背景色
            
        返回:
            处理后的图像
        """
        try:
            edge_region = (alpha_mask > 0.05) & (alpha_mask < 0.95)
            
            if not np.any(edge_region):
                return result
            
            original_float = original.astype(np.float32)
            result_float = result.astype(np.float32)
            target_float = np.array(target_color, dtype=np.float32)
            
            for i in range(3):
                color_diff = np.abs(original_float[:, :, i] - target_float[i])
                
                adjustment = 1.0 - (color_diff / 255.0) * 0.6
                
                edge_float = edge_region.astype(np.float32)
                new_alpha = alpha_mask * (1.0 - edge_float * adjustment * 0.25)
                
                result_float[:, :, i] = (
                    original_float[:, :, i] * new_alpha +
                    target_float[i] * (1.0 - new_alpha)
                )
            
            result_float = np.clip(result_float, 0, 255)
            result = result_float.astype(np.uint8)
            
            kernel = np.ones((3, 3), np.float32) / 9.0
            
            edge_3d = np.stack([edge_region.astype(np.float32)] * 3, axis=-1)
            
            for i in range(3):
                blurred = cv2.filter2D(result[:, :, i].astype(np.float32), -1, kernel)
                result[:, :, i] = (
                    result[:, :, i].astype(np.float32) * (1 - edge_3d[:, :, i] * 0.3) +
                    blurred * edge_3d[:, :, i] * 0.3
                ).astype(np.uint8)
            
            return result
            
        except Exception as e:
            logger.error(f"边缘平滑v2失败: {str(e)}")
            return result
    
    def _robust_segmentation(self, img_array, target_color, face_rect=None):
        """
        鲁棒分割方法 - 当GrabCut失败时使用
        
        结合多种方法：
        1. 人脸区域保护
        2. 颜色统计分析
        3. 边缘检测
        4. 形态学操作
        
        参数:
            img_array: RGB图像数组
            target_color: 目标背景色
            face_rect: 人脸框
            
        返回:
            处理后的图像
        """
        try:
            height, width = img_array.shape[:2]
            
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            img_hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
            
            mask = np.zeros(gray.shape, np.uint8)
            
            if face_rect:
                fx, fy, fw, fh = face_rect
                
                expand_x = int(fw * 0.8)
                expand_y = int(fh * 3.5)
                
                roi_x1 = max(0, fx - expand_x)
                roi_y1 = max(0, fy - int(fh * 1.5))
                roi_x2 = min(width, fx + fw + expand_x)
                roi_y2 = min(height, fy + fh + expand_y)
                
                mask[roi_y1:roi_y2, roi_x1:roi_x2] = 1
                logger.info(f"鲁棒分割: 基于人脸创建初始掩码")
            else:
                center_x = width // 2
                center_y = height // 2
                roi_w = int(width * 0.6)
                roi_h = int(height * 0.8)
                
                roi_x1 = max(0, center_x - roi_w // 2)
                roi_y1 = max(0, center_y - roi_h // 2)
                roi_x2 = min(width, roi_x1 + roi_w)
                roi_y2 = min(height, roi_y1 + roi_h)
                
                mask[roi_y1:roi_y2, roi_x1:roi_x2] = 1
                logger.info(f"鲁棒分割: 基于中心创建初始掩码")
            
            edges = cv2.Canny(gray, 30, 100)
            
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            edges_dilated = cv2.dilate(edges, kernel, iterations=2)
            
            contours, _ = cv2.findContours(
                edges_dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            
            if contours:
                contours = sorted(contours, key=cv2.contourArea, reverse=True)
                
                min_area = height * width * 0.01
                
                for contour in contours:
                    area = cv2.contourArea(contour)
                    if area > min_area:
                        temp_mask = np.zeros(gray.shape, np.uint8)
                        cv2.drawContours(temp_mask, [contour], 0, 1, -1)
                        mask = cv2.bitwise_or(mask, temp_mask)
            
            mask = self._refine_mask_v2(mask, img_bgr, face_rect, is_foreground=True)
            
            alpha_mask = self._create_alpha_mask_v2(mask, img_bgr)
            
            background = np.full(img_array.shape, target_color, dtype=np.uint8)
            
            mask_3d = np.stack([alpha_mask] * 3, axis=-1)
            result = img_array.astype(np.float32) * mask_3d + \
                     background.astype(np.float32) * (1 - mask_3d)
            result = result.astype(np.uint8)
            
            result = self._smooth_edge_v2(result, img_array, alpha_mask, target_color)
            
            logger.info("鲁棒分割完成")
            return result
            
        except Exception as e:
            logger.error(f"鲁棒分割失败: {str(e)}")
            return img_array
    
    def save_image(self, image, output_path, format='JPEG', quality=95):
        """
        保存图像
        
        参数:
            image: PIL Image对象
            output_path: 输出文件路径
            format: 输出格式 'JPEG' 或 'PNG'
            quality: JPEG质量 (1-95)
            
        返回:
            成功返回True，失败返回False
        """
        try:
            # 确保输出目录存在
            output_dir = os.path.dirname(output_path)
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)
                logger.info(f"创建输出目录: {output_dir}")
            
            # 保存图像
            if format.upper() == 'PNG':
                # PNG使用无损压缩
                image.save(output_path, 'PNG')
            else:
                # JPEG指定质量
                image.save(output_path, 'JPEG', quality=quality, optimize=True)
            
            logger.info(f"图像已保存: {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"保存图像失败: {str(e)}")
            return False
    
    def pil_to_cv2(self, pil_image):
        """将PIL Image转换为OpenCV格式（BGR）"""
        try:
            if pil_image.mode == 'RGBA':
                rgb_image = pil_image.convert('RGB')
                return cv2.cvtColor(np.array(rgb_image), cv2.COLOR_RGB2BGR)
            elif pil_image.mode == 'RGB':
                return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
            elif pil_image.mode == 'LA':
                rgb_image = pil_image.convert('RGB')
                return cv2.cvtColor(np.array(rgb_image), cv2.COLOR_RGB2BGR)
            elif pil_image.mode == 'L':
                return cv2.cvtColor(np.array(pil_image), cv2.COLOR_GRAY2BGR)
            else:
                rgb_image = pil_image.convert('RGB')
                return cv2.cvtColor(np.array(rgb_image), cv2.COLOR_RGB2BGR)
        except Exception as e:
            logger.error(f"PIL转OpenCV失败: {str(e)}")
            rgb_image = pil_image.convert('RGB')
            return cv2.cvtColor(np.array(rgb_image), cv2.COLOR_RGB2BGR)
    
    def cv2_to_pil(self, cv2_image):
        """将OpenCV格式转换为PIL Image"""
        return Image.fromarray(cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB))

# =============================================================================
# GUI界面类
# =============================================================================

class IDPhotoApp:
    """证件照工具主界面类"""
    
    def __init__(self, root):
        """
        初始化GUI界面
        
        参数:
            root: tkinter根窗口
        """
        self.root = root
        self.root.title("证件照裁剪换底工具 v1.0")
        self.root.geometry("1000x700")
        self.root.resizable(True, True)
        
        # 初始化图像处理类
        self.processor = ImageProcessor()
        
        # 状态变量
        self.original_image = None  # 原始PIL图像
        self.processed_image = None  # 处理后的PIL图像
        self.current_image_path = None  # 当前图像路径
        self.crop_rect = None  # 裁剪框 (left, upper, right, lower)
        self.face_rect = None  # 人脸检测框 (x, y, w, h)
        self.display_scale = 1.0  # 显示缩放比例
        
        # 创建界面
        self._create_menu()
        self._create_main_layout()
        self._bind_events()
        
        logger.info("GUI界面初始化完成")
    
    def _create_menu(self):
        """创建菜单栏"""
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        # 文件菜单
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="文件", menu=file_menu)
        file_menu.add_command(label="打开图片", command=self._open_image)
        file_menu.add_separator()
        file_menu.add_command(label="保存处理结果", command=self._save_image)
        file_menu.add_separator()
        file_menu.add_command(label="退出", command=self.root.quit)
        
        # 帮助菜单
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="帮助", menu=help_menu)
        help_menu.add_command(label="使用说明", command=self._show_help)
        help_menu.add_command(label="关于", command=self._show_about)
    
    def _create_main_layout(self):
        """创建主布局"""
        # 主框架
        main_frame = ttk.Frame(self.root, padding="5")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # 左侧控制面板容器（带滚动条）
        left_container = ttk.LabelFrame(main_frame, text="控制面板", padding="2")
        left_container.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 5))
        
        # 创建Canvas用于滚动
        self.left_canvas = tk.Canvas(left_container, width=290, highlightthickness=0)
        scrollbar = ttk.Scrollbar(left_container, orient="vertical", command=self.left_canvas.yview)
        
        # 内部框架（实际内容）
        self.left_inner_frame = ttk.Frame(self.left_canvas, padding="8")
        
        # 配置滚动
        self.left_inner_frame.bind(
            "<Configure>",
            lambda e: self.left_canvas.configure(scrollregion=self.left_canvas.bbox("all"))
        )
        
        # 创建窗口项
        self.left_canvas.create_window((0, 0), window=self.left_inner_frame, anchor="nw", width=280)
        self.left_canvas.configure(yscrollcommand=scrollbar.set)
        
        # 打包组件
        self.left_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # 绑定鼠标滚轮
        self.left_canvas.bind("<Enter>", self._bind_mousewheel)
        self.left_canvas.bind("<Leave>", self._unbind_mousewheel)
        
        # 右侧图像显示区域
        right_frame = ttk.LabelFrame(main_frame, text="图像显示", padding="5")
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # ===== 左侧控制面板内容 =====
        
        # 1. 图像操作区
        image_frame = ttk.LabelFrame(self.left_inner_frame, text="图像操作", padding="5")
        image_frame.pack(fill=tk.X, pady=5)
        
        ttk.Button(image_frame, text="打开图片", command=self._open_image).pack(fill=tk.X, pady=2)
        ttk.Button(image_frame, text="重置为原图", command=self._reset_image).pack(fill=tk.X, pady=2)
        
        # 图像信息显示
        self.image_info_label = ttk.Label(image_frame, text="未加载图像", wraplength=250)
        self.image_info_label.pack(fill=tk.X, pady=5)
        
        # 2. 尺寸设置区
        size_frame = ttk.LabelFrame(self.left_inner_frame, text="证件照尺寸设置", padding="5")
        size_frame.pack(fill=tk.X, pady=5)
        
        # 预设尺寸
        ttk.Label(size_frame, text="预设尺寸:").pack(anchor=tk.W)
        self.size_preset_var = tk.StringVar(value="2寸")
        size_preset = ttk.Combobox(
            size_frame, 
            textvariable=self.size_preset_var,
            values=list(STANDARD_SIZES.keys()),
            state="readonly"
        )
        size_preset.pack(fill=tk.X, pady=2)
        size_preset.bind("<<ComboboxSelected>>", self._on_size_preset_changed)
        
        # 自定义尺寸
        ttk.Label(size_frame, text="或自定义尺寸 (像素):").pack(anchor=tk.W, pady=(5, 0))
        
        custom_size_frame = ttk.Frame(size_frame)
        custom_size_frame.pack(fill=tk.X, pady=2)
        
        ttk.Label(custom_size_frame, text="宽:").pack(side=tk.LEFT)
        self.width_var = tk.StringVar(value="413")
        ttk.Entry(custom_size_frame, textvariable=self.width_var, width=8).pack(side=tk.LEFT, padx=2)
        
        ttk.Label(custom_size_frame, text="高:").pack(side=tk.LEFT, padx=(5, 0))
        self.height_var = tk.StringVar(value="579")
        ttk.Entry(custom_size_frame, textvariable=self.height_var, width=8).pack(side=tk.LEFT, padx=2)
        
        # 当前比例显示
        self.ratio_label = ttk.Label(size_frame, text="宽高比: 0.71 (2寸)")
        self.ratio_label.pack(anchor=tk.W, pady=2)
        
        # 3. 裁剪模式区
        crop_frame = ttk.LabelFrame(self.left_inner_frame, text="裁剪模式", padding="5")
        crop_frame.pack(fill=tk.X, pady=5)
        
        self.crop_mode_var = tk.StringVar(value="auto")
        ttk.Radiobutton(
            crop_frame, text="AI人脸自动居中裁剪", 
            variable=self.crop_mode_var, value="auto",
            command=self._on_crop_mode_changed
        ).pack(anchor=tk.W, pady=2)
        
        ttk.Radiobutton(
            crop_frame, text="手动框选裁剪", 
            variable=self.crop_mode_var, value="manual",
            command=self._on_crop_mode_changed
        ).pack(anchor=tk.W, pady=2)
        
        # 裁剪按钮
        ttk.Button(crop_frame, text="执行裁剪", command=self._execute_crop).pack(fill=tk.X, pady=5)
        
        # 手动裁剪提示
        self.manual_crop_hint = ttk.Label(
            crop_frame, 
            text="提示: 选择手动模式后，\n可在图像上拖动鼠标框选裁剪区域",
            foreground="gray",
            justify=tk.CENTER
        )
        self.manual_crop_hint.pack(fill=tk.X, pady=2)
        self.manual_crop_hint.pack_forget()  # 初始隐藏
        
        # 4. 背景替换区
        bg_frame = ttk.LabelFrame(self.left_inner_frame, text="背景替换", padding="5")
        bg_frame.pack(fill=tk.X, pady=5)
        
        # 背景色选择
        ttk.Label(bg_frame, text="选择背景色:").pack(anchor=tk.W)
        
        bg_color_frame = ttk.Frame(bg_frame)
        bg_color_frame.pack(fill=tk.X, pady=2)
        
        self.bg_color_var = tk.StringVar(value="白色")
        
        # 白色按钮
        ttk.Radiobutton(
            bg_color_frame, text="白色", 
            variable=self.bg_color_var, value="白色"
        ).pack(side=tk.LEFT, padx=5)
        
        # 红色按钮
        ttk.Radiobutton(
            bg_color_frame, text="红色", 
            variable=self.bg_color_var, value="红色"
        ).pack(side=tk.LEFT, padx=5)
        
        # 蓝色按钮
        ttk.Radiobutton(
            bg_color_frame, text="蓝色", 
            variable=self.bg_color_var, value="蓝色"
        ).pack(side=tk.LEFT, padx=5)
        
        # 颜色预览
        color_preview_frame = ttk.Frame(bg_frame)
        color_preview_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(color_preview_frame, text="颜色预览:").pack(side=tk.LEFT)
        
        self.color_preview = tk.Canvas(color_preview_frame, width=50, height=20, bg='white', relief=tk.SUNKEN)
        self.color_preview.pack(side=tk.LEFT, padx=5)
        self._update_color_preview()
        
        # 绑定颜色变化
        self.bg_color_var.trace('w', lambda *args: self._update_color_preview())
        
        # 替换按钮
        ttk.Button(bg_frame, text="一键替换背景", command=self._replace_background).pack(fill=tk.X, pady=5)
        
        # 5. 输出设置区
        output_frame = ttk.LabelFrame(self.left_inner_frame, text="输出设置", padding="5")
        output_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(output_frame, text="输出格式:").pack(anchor=tk.W)
        
        self.output_format_var = tk.StringVar(value="JPG")
        format_frame = ttk.Frame(output_frame)
        format_frame.pack(fill=tk.X, pady=2)
        
        ttk.Radiobutton(
            format_frame, text="JPG", 
            variable=self.output_format_var, value="JPG"
        ).pack(side=tk.LEFT, padx=5)
        
        ttk.Radiobutton(
            format_frame, text="PNG", 
            variable=self.output_format_var, value="PNG"
        ).pack(side=tk.LEFT, padx=5)
        
        # 质量设置（仅JPG）
        ttk.Label(output_frame, text="JPG质量 (1-95):").pack(anchor=tk.W, pady=(5, 0))
        self.quality_var = tk.IntVar(value=95)
        quality_scale = ttk.Scale(
            output_frame, 
            from_=1, to=95, 
            variable=self.quality_var,
            orient=tk.HORIZONTAL
        )
        quality_scale.pack(fill=tk.X, pady=2)
        
        self.quality_label = ttk.Label(output_frame, text="当前: 95")
        self.quality_label.pack(anchor=tk.W)
        self.quality_var.trace('w', lambda *args: self.quality_label.config(text=f"当前: {self.quality_var.get()}"))
        
        # 保存按钮
        ttk.Button(output_frame, text="保存处理结果", command=self._save_image).pack(fill=tk.X, pady=5)
        
        # 6. 状态信息
        status_frame = ttk.LabelFrame(self.left_inner_frame, text="状态信息", padding="5")
        status_frame.pack(fill=tk.X, pady=5)
        
        self.status_label = ttk.Label(
            status_frame, 
            text="就绪，请打开一张图片开始处理",
            wraplength=250,
            foreground="green"
        )
        self.status_label.pack(fill=tk.X)
        
        # ===== 右侧图像显示区域 =====
        
        # 创建Canvas用于显示图像
        self.canvas = tk.Canvas(right_frame, bg='gray50', highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        # 添加滚动条（可选，这里使用自适应缩放）
        # 实际使用中，图像会自动缩放到适应Canvas大小
    
    def _bind_events(self):
        """绑定事件"""
        # Canvas事件
        self.canvas.bind("<Button-1>", self._on_canvas_click)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_release)
        self.canvas.bind("<Configure>", self._on_canvas_resize)
        
        # 其他事件
        self.root.bind("<Control-o>", lambda e: self._open_image())
        self.root.bind("<Control-s>", lambda e: self._save_image())
    
    def _bind_mousewheel(self, event):
        """绑定鼠标滚轮事件"""
        self.left_canvas.bind_all("<MouseWheel>", self._on_mousewheel)
    
    def _unbind_mousewheel(self, event):
        """解绑鼠标滚轮事件"""
        self.left_canvas.unbind_all("<MouseWheel>")
    
    def _on_mousewheel(self, event):
        """鼠标滚轮滚动处理"""
        self.left_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
    
    def _update_color_preview(self):
        """更新颜色预览"""
        color_name = self.bg_color_var.get()
        color = STANDARD_BACKGROUNDS.get(color_name, (255, 255, 255))
        # 转换为十六进制颜色
        hex_color = f"#{color[0]:02x}{color[1]:02x}{color[2]:02x}"
        self.color_preview.config(bg=hex_color)
    
    def _on_size_preset_changed(self, event=None):
        """尺寸预设改变时的回调"""
        preset = self.size_preset_var.get()
        if preset in STANDARD_SIZES:
            size_info = STANDARD_SIZES[preset]
            self.width_var.set(str(size_info["width"]))
            self.height_var.set(str(size_info["height"]))
            ratio = size_info["ratio"]
            self.ratio_label.config(text=f"宽高比: {ratio:.2f} ({preset})")
            
            # 如果已加载图像，更新显示
            if self.original_image:
                self._update_display()
    
    def _on_crop_mode_changed(self):
        """裁剪模式改变时的回调"""
        mode = self.crop_mode_var.get()
        if mode == "manual":
            self.manual_crop_hint.pack(fill=tk.X, pady=2)
            self._set_status("已切换到手动裁剪模式，请在图像上拖动鼠标框选区域")
        else:
            self.manual_crop_hint.pack_forget()
            self._set_status("已切换到AI自动裁剪模式，将自动检测人脸并居中")
    
    def _on_canvas_resize(self, event):
        """Canvas大小改变时的回调"""
        if self.processed_image or self.original_image:
            self._update_display()
    
    def _on_canvas_click(self, event):
        """Canvas点击事件 - 开始框选"""
        if self.crop_mode_var.get() != "manual":
            return
        
        if not self.processed_image and not self.original_image:
            return
        
        # 记录起始位置
        self._crop_start_x = event.x
        self._crop_start_y = event.y
        
        # 删除旧的裁剪框
        if self.crop_rect:
            self.canvas.delete("crop_rect")
        
        # 创建新的裁剪框
        self._crop_rect_id = self.canvas.create_rectangle(
            event.x, event.y, event.x, event.y,
            outline='red', width=2, tags="crop_rect"
        )
    
    def _on_canvas_drag(self, event):
        """Canvas拖动事件 - 调整框选大小"""
        if self.crop_mode_var.get() != "manual":
            return
        
        if not hasattr(self, '_crop_start_x'):
            return
        
        # 更新裁剪框
        self.canvas.coords(
            self._crop_rect_id,
            self._crop_start_x, self._crop_start_y,
            event.x, event.y
        )
    
    def _on_canvas_release(self, event):
        """Canvas释放事件 - 完成框选"""
        if self.crop_mode_var.get() != "manual":
            return
        
        if not hasattr(self, '_crop_start_x'):
            return
        
        # 获取框选坐标
        x1, y1 = self._crop_start_x, self._crop_start_y
        x2, y2 = event.x, event.y
        
        # 确保x1 < x2, y1 < y2
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        
        # 检查框选区域大小
        if x2 - x1 < 10 or y2 - y1 < 10:
            self._set_status("框选区域太小，请重新选择", is_error=True)
            self.canvas.delete("crop_rect")
            return
        
        # 转换为原图坐标
        image = self.processed_image if self.processed_image else self.original_image
        if not image:
            return
        
        # 获取图像在Canvas上的位置和缩放
        img_width, img_height = image.size
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        
        # 计算显示缩放比例
        scale_x = canvas_width / img_width
        scale_y = canvas_height / img_height
        scale = min(scale_x, scale_y)
        
        # 计算图像在Canvas上的偏移（居中显示）
        offset_x = (canvas_width - img_width * scale) / 2
        offset_y = (canvas_height - img_height * scale) / 2
        
        # 转换框选坐标到原图坐标
        # 先减去偏移，再除以缩放比例
        img_x1 = max(0, int((x1 - offset_x) / scale))
        img_y1 = max(0, int((y1 - offset_y) / scale))
        img_x2 = min(img_width, int((x2 - offset_x) / scale))
        img_y2 = min(img_height, int((y2 - offset_y) / scale))
        
        # 保存裁剪区域
        self.crop_rect = (img_x1, img_y1, img_x2, img_y2)
        logger.info(f"手动框选裁剪区域: {self.crop_rect}")
        
        # 调整裁剪框到正确比例
        self._adjust_crop_rect_to_ratio()
        
        self._set_status(f"已框选裁剪区域: {self.crop_rect}，点击'执行裁剪'进行裁剪")
    
    def _adjust_crop_rect_to_ratio(self):
        """调整裁剪框以符合目标宽高比"""
        if not self.crop_rect:
            return
        
        try:
            # 获取目标宽高比
            width = int(self.width_var.get())
            height = int(self.height_var.get())
            target_ratio = width / height
            
            x1, y1, x2, y2 = self.crop_rect
            current_width = x2 - x1
            current_height = y2 - y1
            current_ratio = current_width / current_height
            
            # 调整以符合目标比例
            if current_ratio > target_ratio:
                # 当前太宽，需要增加高度
                new_height = int(current_width / target_ratio)
                delta = (new_height - current_height) // 2
                y1 = max(0, y1 - delta)
                y2 = y1 + new_height
                
                # 确保不超出图像
                image = self.processed_image if self.processed_image else self.original_image
                if image and y2 > image.size[1]:
                    y2 = image.size[1]
                    y1 = y2 - new_height
            else:
                # 当前太高，需要增加宽度
                new_width = int(current_height * target_ratio)
                delta = (new_width - current_width) // 2
                x1 = max(0, x1 - delta)
                x2 = x1 + new_width
                
                # 确保不超出图像
                image = self.processed_image if self.processed_image else self.original_image
                if image and x2 > image.size[0]:
                    x2 = image.size[0]
                    x1 = x2 - new_width
            
            self.crop_rect = (int(x1), int(y1), int(x2), int(y2))
            logger.info(f"调整后裁剪区域: {self.crop_rect}")
            
            # 更新显示
            self._update_display()
            
        except ValueError as e:
            logger.error(f"调整裁剪框比例失败: {str(e)}")
    
    def _open_image(self):
        """打开图像文件"""
        try:
            file_path = filedialog.askopenfilename(
                title="选择图片文件",
                filetypes=[
                    ("图片文件", "*.jpg;*.jpeg;*.png;*.bmp;*.gif"),
                    ("JPEG文件", "*.jpg;*.jpeg"),
                    ("PNG文件", "*.png"),
                    ("所有文件", "*.*")
                ]
            )
            
            if not file_path:
                return
            
            # 加载图像
            self._set_status("正在加载图像...")
            self.original_image = self.processor.load_image(file_path)
            
            if self.original_image is None:
                self._set_status("图像加载失败，请检查文件格式", is_error=True)
                messagebox.showerror("错误", "无法加载图像，请检查文件是否损坏或格式不支持")
                return
            
            self.current_image_path = file_path
            self.processed_image = None
            self.crop_rect = None
            self.face_rect = None
            
            # 更新图像信息
            img_width, img_height = self.original_image.size
            file_size = os.path.getsize(file_path)
            file_size_str = self._format_file_size(file_size)
            
            info_text = (
                f"文件名: {os.path.basename(file_path)}\n"
                f"尺寸: {img_width} × {img_height} 像素\n"
                f"大小: {file_size_str}"
            )
            self.image_info_label.config(text=info_text)
            
            # 自动检测人脸
            self._detect_face()
            
            # 更新显示
            self._update_display()
            
            self._set_status(f"成功加载图像: {os.path.basename(file_path)}")
            logger.info(f"用户打开图像: {file_path}")
            
        except Exception as e:
            logger.error(f"打开图像失败: {str(e)}")
            self._set_status(f"打开图像失败: {str(e)}", is_error=True)
            messagebox.showerror("错误", f"打开图像时发生错误:\n{str(e)}")
    
    def _detect_face(self):
        """检测人脸"""
        if self.original_image is None:
            return
        
        self._set_status("正在检测人脸...")
        
        # 转换为OpenCV格式
        img_cv2 = self.processor.pil_to_cv2(self.original_image)
        
        # 检测人脸
        self.face_rect = self.processor.face_detector.detect_face(img_cv2)
        
        if self.face_rect:
            x, y, w, h = self.face_rect
            self._set_status(f"检测到人脸: 位置({x},{y})，大小({w}×{h})")
        else:
            self._set_status("未检测到人脸，将使用居中裁剪", is_error=True)
    
    def _reset_image(self):
        """重置为原图"""
        if self.original_image is None:
            self._set_status("没有可重置的图像", is_error=True)
            return
        
        self.processed_image = None
        self.crop_rect = None
        self._update_display()
        self._set_status("已重置为原图")
        logger.info("用户重置图像为原图")
    
    def _update_display(self):
        """更新图像显示"""
        if not self.original_image and not self.processed_image:
            return
        
        # 选择要显示的图像
        image = self.processed_image if self.processed_image else self.original_image
        if image is None:
            return
        
        # 获取Canvas大小
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        
        if canvas_width < 10 or canvas_height < 10:
            # Canvas还未完全初始化，稍后重试
            self.root.after(100, self._update_display)
            return
        
        # 计算缩放比例
        img_width, img_height = image.size
        scale_x = canvas_width / img_width
        scale_y = canvas_height / img_height
        scale = min(scale_x, scale_y)
        
        # 计算新的显示尺寸
        display_width = int(img_width * scale)
        display_height = int(img_height * scale)
        
        # 保存缩放比例供后续使用
        self.display_scale = scale
        
        # 缩放图像用于显示（保持高质量）
        display_image = image.resize(
            (display_width, display_height),
            Image.Resampling.LANCZOS
        )
        
        # 在图像上绘制人脸框和裁剪框
        draw = ImageDraw.Draw(display_image)
        
        # 绘制人脸框（绿色）
        if self.face_rect and self.crop_mode_var.get() == "auto":
            fx, fy, fw, fh = self.face_rect
            # 转换为显示坐标
            fx_d = int(fx * scale)
            fy_d = int(fy * scale)
            fw_d = int(fw * scale)
            fh_d = int(fh * scale)
            draw.rectangle(
                [fx_d, fy_d, fx_d + fw_d, fy_d + fh_d],
                outline='green', width=2
            )
            # 绘制文字标签
            draw.text((fx_d + 5, fy_d + 5), "人脸", fill='green')
        
        # 绘制裁剪框（红色）
        if self.crop_rect and self.crop_mode_var.get() == "manual":
            x1, y1, x2, y2 = self.crop_rect
            # 转换为显示坐标
            x1_d = int(x1 * scale)
            y1_d = int(y1 * scale)
            x2_d = int(x2 * scale)
            y2_d = int(y2 * scale)
            draw.rectangle(
                [x1_d, y1_d, x2_d, y2_d],
                outline='red', width=2
            )
            # 绘制文字标签
            draw.text((x1_d + 5, y1_d + 5), "裁剪区域", fill='red')
        
        # 转换为PhotoImage
        self._display_photo = ImageTk.PhotoImage(display_image)
        
        # 清除Canvas
        self.canvas.delete("all")
        
        # 计算居中位置
        x_offset = (canvas_width - display_width) // 2
        y_offset = (canvas_height - display_height) // 2
        
        # 绘制图像
        self.canvas.create_image(
            x_offset, y_offset,
            anchor=tk.NW,
            image=self._display_photo
        )
        
        # 绘制网格线（可选，帮助对齐）
        # 绘制三分线
        grid_color = 'rgba(255, 255, 255, 0.3)'
        # 垂直线
        self.canvas.create_line(
            x_offset + display_width // 3, y_offset,
            x_offset + display_width // 3, y_offset + display_height,
            fill='white', dash=(2, 2), tags="grid"
        )
        self.canvas.create_line(
            x_offset + display_width * 2 // 3, y_offset,
            x_offset + display_width * 2 // 3, y_offset + display_height,
            fill='white', dash=(2, 2), tags="grid"
        )
        # 水平线
        self.canvas.create_line(
            x_offset, y_offset + display_height // 3,
            x_offset + display_width, y_offset + display_height // 3,
            fill='white', dash=(2, 2), tags="grid"
        )
        self.canvas.create_line(
            x_offset, y_offset + display_height * 2 // 3,
            x_offset + display_width, y_offset + display_height * 2 // 3,
            fill='white', dash=(2, 2), tags="grid"
        )
    
    def _execute_crop(self):
        """执行裁剪"""
        if not self.original_image:
            self._set_status("请先打开一张图片", is_error=True)
            messagebox.showwarning("警告", "请先打开一张图片")
            return
        
        try:
            # 获取目标尺寸
            target_width = int(self.width_var.get())
            target_height = int(self.height_var.get())
            target_ratio = target_width / target_height
            
            if target_width <= 0 or target_height <= 0:
                raise ValueError("宽度和高度必须大于0")
            
            self._set_status("正在执行裁剪...")
            
            # 确定使用的图像（原图或处理后的图像）
            source_image = self.processed_image if self.processed_image else self.original_image
            img_width, img_height = source_image.size
            
            # 根据模式计算裁剪区域
            mode = self.crop_mode_var.get()
            
            if mode == "manual":
                # 手动模式：使用用户框选的区域
                if not self.crop_rect:
                    self._set_status("请先在图像上框选裁剪区域", is_error=True)
                    messagebox.showwarning("警告", "请先在图像上拖动鼠标框选裁剪区域")
                    return
                
                crop_area = self.crop_rect
                
            else:
                # 自动模式：根据人脸计算
                if not self.face_rect:
                    self._set_status("未检测到人脸，将使用居中裁剪", is_error=True)
                    # 使用居中裁剪
                    crop_area = self.processor.calculate_crop_area(
                        source_image.size, None, target_ratio, mode='manual'
                    )
                else:
                    crop_area = self.processor.calculate_crop_area(
                        source_image.size, self.face_rect, target_ratio, mode='auto'
                    )
            
            # 执行裁剪
            self.processed_image = self.processor.crop_image(
                source_image,
                crop_area,
                target_size=(target_width, target_height)
            )
            
            # 清除裁剪框和人脸框
            self.crop_rect = None
            self.face_rect = None
            
            # 更新显示
            self._update_display()
            
            self._set_status(f"裁剪完成！新尺寸: {target_width} × {target_height} 像素")
            logger.info(f"裁剪完成: 目标尺寸 {target_width}×{target_height}")
            
        except ValueError as e:
            self._set_status(f"参数错误: {str(e)}", is_error=True)
            messagebox.showerror("错误", f"参数错误:\n{str(e)}")
        except Exception as e:
            logger.error(f"裁剪失败: {str(e)}")
            self._set_status(f"裁剪失败: {str(e)}", is_error=True)
            messagebox.showerror("错误", f"裁剪时发生错误:\n{str(e)}")
    
    def _replace_background(self):
        """替换背景"""
        if not self.original_image and not self.processed_image:
            self._set_status("请先打开一张图片", is_error=True)
            messagebox.showwarning("警告", "请先打开一张图片")
            return
        
        try:
            # 获取目标颜色
            color_name = self.bg_color_var.get()
            target_color = STANDARD_BACKGROUNDS.get(color_name, (255, 255, 255))
            
            self._set_status(f"正在替换背景为{color_name}...")
            
            # 确定使用的图像
            source_image = self.processed_image if self.processed_image else self.original_image
            
            # 检测人脸用于优化分割
            # 如果是裁剪后的图像，需要重新检测人脸
            face_rect_for_bg = None
            
            if self.processed_image:
                # 对处理后的图像重新检测人脸
                img_cv2 = self.processor.pil_to_cv2(source_image)
                face_rect_for_bg = self.processor.face_detector.detect_face(img_cv2)
                if face_rect_for_bg:
                    logger.info(f"对处理后的图像检测到人脸: {face_rect_for_bg}")
            else:
                # 使用原图的人脸检测结果
                face_rect_for_bg = self.face_rect
            
            # 执行背景替换（传递人脸信息）
            self.processed_image = self.processor.replace_background(
                source_image,
                target_color,
                method='grabcut',
                face_rect=face_rect_for_bg
            )
            
            # 更新显示
            self._update_display()
            
            self._set_status(f"背景替换完成！已替换为{color_name}背景")
            logger.info(f"背景替换完成: {color_name}")
            
        except Exception as e:
            logger.error(f"背景替换失败: {str(e)}")
            self._set_status(f"背景替换失败: {str(e)}", is_error=True)
            messagebox.showerror("错误", f"背景替换时发生错误:\n{str(e)}")
    
    def _save_image(self):
        """保存处理后的图像"""
        if not self.processed_image and not self.original_image:
            self._set_status("没有可保存的图像", is_error=True)
            messagebox.showwarning("警告", "没有可保存的图像")
            return
        
        try:
            # 确定要保存的图像
            image_to_save = self.processed_image if self.processed_image else self.original_image
            
            # 生成默认文件名
            if self.current_image_path:
                base_name = os.path.splitext(os.path.basename(self.current_image_path))[0]
            else:
                base_name = "id_photo"
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            default_name = f"{base_name}_processed_{timestamp}"
            
            # 获取输出格式
            output_format = self.output_format_var.get()
            if output_format == "JPG":
                ext = ".jpg"
                format_name = "JPEG"
            else:
                ext = ".png"
                format_name = "PNG"
            
            # 打开保存对话框
            file_path = filedialog.asksaveasfilename(
                title="保存图片",
                initialdir=OUTPUT_DIR,
                initialfile=f"{default_name}{ext}",
                filetypes=[
                    (f"{output_format}文件", f"*{ext}"),
                    ("所有文件", "*.*")
                ],
                defaultextension=ext
            )
            
            if not file_path:
                return
            
            self._set_status("正在保存图像...")
            
            # 保存图像
            quality = self.quality_var.get() if output_format == "JPG" else 95
            
            success = self.processor.save_image(
                image_to_save,
                file_path,
                format=format_name,
                quality=quality
            )
            
            if success:
                self._set_status(f"图像已保存到: {file_path}")
                logger.info(f"图像已保存: {file_path}")
                messagebox.showinfo("成功", f"图像已成功保存到:\n{file_path}")
            else:
                self._set_status("保存图像失败", is_error=True)
                messagebox.showerror("错误", "保存图像失败，请检查路径权限")
                
        except Exception as e:
            logger.error(f"保存图像失败: {str(e)}")
            self._set_status(f"保存图像失败: {str(e)}", is_error=True)
            messagebox.showerror("错误", f"保存图像时发生错误:\n{str(e)}")
    
    def _set_status(self, message, is_error=False):
        """设置状态信息"""
        if is_error:
            self.status_label.config(text=message, foreground="red")
            logger.warning(message)
        else:
            self.status_label.config(text=message, foreground="green")
            logger.info(message)
    
    def _format_file_size(self, size_bytes):
        """格式化文件大小"""
        for unit in ['B', 'KB', 'MB', 'GB']:
            if size_bytes < 1024:
                return f"{size_bytes:.2f} {unit}"
            size_bytes /= 1024
        return f"{size_bytes:.2f} TB"
    
    def _show_help(self):
        """显示帮助"""
        help_text = """
证件照裁剪换底工具 - 使用说明

【基本操作】
1. 点击"打开图片"选择要处理的照片
2. 选择证件照尺寸（预设或自定义）
3. 选择裁剪模式并执行裁剪
4. 选择背景色并替换背景
5. 保存处理后的图片

【裁剪模式】
• AI人脸自动居中：自动检测人脸并居中放置，符合证件照规范
• 手动框选裁剪：在图像上拖动鼠标框选裁剪区域

【证件照标准尺寸】
• 1寸: 295×413像素
• 2寸: 413×579像素
• 小2寸: 390×567像素（护照用）

【背景色】
• 白色：一般证件照
• 红色：社保、医保等
• 蓝色：驾驶证、护照等

【快捷键】
• Ctrl+O: 打开图片
• Ctrl+S: 保存图片

注意：本工具不会修改原图，所有处理结果都将另存为新文件。
        """
        messagebox.showinfo("使用说明", help_text)
    
    def _show_about(self):
        """显示关于"""
        about_text = f"""
证件照裁剪换底工具 v1.0

功能特点：
• 支持多种证件照标准尺寸
• AI人脸自动检测与居中裁剪
• 手动框选裁剪，灵活自由
• 一键替换背景色（红/白/蓝）
• 边缘自然过渡，无生硬锯齿
• 不修改原图，所有操作另存为

开发环境：
• Python 3.x
• Pillow 图像处理库
• OpenCV 计算机视觉库
• Tkinter GUI界面

当前时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        """
        messagebox.showinfo("关于", about_text)

# =============================================================================
# 主函数
# =============================================================================

def main():
    """主函数"""
    try:
        # 确保输出目录存在
        if not os.path.exists(OUTPUT_DIR):
            os.makedirs(OUTPUT_DIR)
            logger.info(f"创建输出目录: {OUTPUT_DIR}")
        
        # 创建主窗口
        root = tk.Tk()
        
        # 设置窗口图标（如果有的话）
        # root.iconbitmap('icon.ico')
        
        # 创建应用实例
        app = IDPhotoApp(root)
        
        logger.info("应用程序启动成功")
        
        # 主事件循环
        root.mainloop()
        
        logger.info("应用程序正常退出")
        
    except Exception as e:
        logger.critical(f"应用程序启动失败: {str(e)}", exc_info=True)
        messagebox.showerror("致命错误", f"应用程序启动失败:\n{str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
