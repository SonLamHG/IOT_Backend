import cv2
import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Tuple, Optional
import json
import time


class AIProcessor(ABC):
    """Base class cho các AI model processor"""
    
    def __init__(self, model_path: str = None, config: Dict[str, Any] = None):
        self.model_path = model_path
        self.config = config or {}
        self.model = None
        self.is_loaded = False
        self.processing_time = 0
        
    @abstractmethod
    def load_model(self) -> bool:
        """Load AI model - cần implement trong subclass"""
        pass
    
    @abstractmethod
    def process_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Xử lý frame và trả về kết quả
        
        Args:
            frame: OpenCV frame (numpy array)
            
        Returns:
            Dict chứa kết quả AI: {
                'detections': [...],  # Danh sách phát hiện
                'annotations': [...], # Thông tin để vẽ overlay
                'metadata': {...}     # Thông tin thêm
            }
        """
        pass
    
    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """Tiền xử lý frame trước khi đưa vào model"""
        # Override nếu cần custom preprocessing
        return frame
    
    def postprocess_results(self, raw_results: Any) -> Dict[str, Any]:
        """Hậu xử lý kết quả từ model"""
        # Override nếu cần custom postprocessing
        return raw_results
    
    def annotate_frame(self, frame: np.ndarray, results: Dict[str, Any]) -> np.ndarray:
        """Vẽ kết quả AI lên frame"""
        annotated_frame = frame.copy()
        
        if 'annotations' in results:
            for annotation in results['annotations']:
                self._draw_annotation(annotated_frame, annotation)
                
        return annotated_frame
    
    def _draw_annotation(self, frame: np.ndarray, annotation: Dict[str, Any]):
        """Vẽ một annotation lên frame"""
        ann_type = annotation.get('type', 'bbox')
        
        if ann_type == 'bbox':
            self._draw_bbox(frame, annotation)
        elif ann_type == 'point':
            self._draw_point(frame, annotation)
        elif ann_type == 'line':
            self._draw_line(frame, annotation)
        elif ann_type == 'polygon':
            self._draw_polygon(frame, annotation)
    
    def _draw_bbox(self, frame: np.ndarray, annotation: Dict[str, Any]):
        """Vẽ bounding box"""
        x1, y1, x2, y2 = annotation['bbox']
        label = annotation.get('label', '')
        confidence = annotation.get('confidence', 0)
        color = annotation.get('color', (0, 255, 0))
        
        # Vẽ rectangle
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        
        # Vẽ label
        if label:
            text = f"{label}: {confidence:.2f}" if confidence > 0 else label
            cv2.putText(frame, text, (int(x1), int(y1-10)), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    def _draw_point(self, frame: np.ndarray, annotation: Dict[str, Any]):
        """Vẽ điểm"""
        x, y = annotation['point']
        color = annotation.get('color', (0, 0, 255))
        radius = annotation.get('radius', 5)
        
        cv2.circle(frame, (int(x), int(y)), radius, color, -1)
    
    def _draw_line(self, frame: np.ndarray, annotation: Dict[str, Any]):
        """Vẽ đường thẳng"""
        points = annotation['points']
        color = annotation.get('color', (255, 0, 0))
        thickness = annotation.get('thickness', 2)
        
        for i in range(len(points) - 1):
            cv2.line(frame, tuple(map(int, points[i])), 
                    tuple(map(int, points[i+1])), color, thickness)
    
    def _draw_polygon(self, frame: np.ndarray, annotation: Dict[str, Any]):
        """Vẽ polygon"""
        points = np.array(annotation['points'], np.int32)
        color = annotation.get('color', (255, 255, 0))
        thickness = annotation.get('thickness', 2)
        
        cv2.polylines(frame, [points], True, color, thickness)


class DummyAIProcessor(AIProcessor):
    """Dummy AI processor để test - phát hiện motion/edges"""
    
    def __init__(self):
        super().__init__()
        self.prev_frame = None
        
    def load_model(self) -> bool:
        """Dummy model không cần load gì"""
        self.is_loaded = True
        return True
    
    def process_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        """Phát hiện motion và edges đơn giản"""
        start_time = time.time()
        
        # Convert sang grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        
        results = {
            'detections': [],
            'annotations': [],
            'metadata': {
                'timestamp': time.time(),
                'frame_size': frame.shape[:2]
            }
        }
        
        # Motion detection
        if self.prev_frame is not None:
            frame_delta = cv2.absdiff(self.prev_frame, gray)
            thresh = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)[1]
            thresh = cv2.dilate(thresh, None, iterations=2)
            
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                if cv2.contourArea(contour) > 500:  # Lọc noise
                    x, y, w, h = cv2.boundingRect(contour)
                    
                    results['detections'].append({
                        'type': 'motion',
                        'bbox': [x, y, x+w, y+h],
                        'area': cv2.contourArea(contour)
                    })
                    
                    results['annotations'].append({
                        'type': 'bbox',
                        'bbox': [x, y, x+w, y+h],
                        'label': 'Motion',
                        'color': (0, 255, 0),
                        'confidence': 0.8
                    })
        
        # Edge detection
        edges = cv2.Canny(gray, 50, 150)
        edge_count = np.sum(edges > 0)
        
        results['metadata']['edge_density'] = edge_count / (frame.shape[0] * frame.shape[1])
        results['metadata']['motion_objects'] = len(results['detections'])
        
        self.prev_frame = gray
        self.processing_time = time.time() - start_time
        results['metadata']['processing_time'] = self.processing_time
        
        return results


class ModelRegistry:
    """Registry để quản lý các AI model"""
    
    def __init__(self):
        self.processors = {}
        
    def register(self, name: str, processor_class, **kwargs):
        """Đăng ký AI processor"""
        try:
            processor = processor_class(**kwargs)
            if processor.load_model():
                self.processors[name] = processor
                return True
        except Exception as e:
            print(f"Lỗi đăng ký processor {name}: {e}")
        return False
    
    def get_processor(self, name: str) -> Optional[AIProcessor]:
        """Lấy processor theo tên"""
        return self.processors.get(name)
    
    def list_processors(self) -> List[str]:
        """Liệt kê các processor có sẵn"""
        return list(self.processors.keys())


# Global registry
model_registry = ModelRegistry()

# Đăng ký dummy processor mặc định
model_registry.register('dummy', DummyAIProcessor)