from .ai_base import AIProcessor, model_registry
from django.conf import settings
import cv2
import numpy as np
import time

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False


class FireDetectionProcessor(AIProcessor):
    """Processor dùng YOLO model (fire.pt) để phát hiện cháy"""
    def __init__(self, model_path=None, confidence_threshold=0.4):
        super().__init__(model_path=model_path or getattr(settings, 'FIRE_MODEL_PATH', 'fire.pt'))
        self.confidence_threshold = confidence_threshold
        self.model_type = 'yolo'
        self.class_filter = {'fire', 'flame', 'smoke'}  # tùy theo label model

    def load_model(self) -> bool:
        if not ULTRALYTICS_AVAILABLE:
            print("[FireDetectionProcessor] Ultralytics YOLO chưa được cài đặt. 'pip install ultralytics'")
            return False
        from pathlib import Path
        model_path = Path(self.model_path)
        if not model_path.exists():
            print(f"[FireDetectionProcessor] File model không tồn tại: {model_path}")
            return False
        try:
            self.model = YOLO(str(model_path))
            self.is_loaded = True
            print(f"[FireDetectionProcessor] Đã load model fire từ {model_path}")
            return True
        except Exception as e:
            print(f"[FireDetectionProcessor] Lỗi load fire model: {e}")
            return False

    def process_frame(self, frame: np.ndarray):
        start_time = time.time()
        results = {
            'detections': [],
            'annotations': [],
            'metadata': {
                'timestamp': time.time(),
                'frame_size': frame.shape[:2],
                'model': 'fire-yolo'
            }
        }
        if not self.is_loaded or self.model is None:
            results['metadata']['warning'] = 'Model chưa load'
            return results

        try:
            # Run inference
            yolo_results = self.model(frame, verbose=False)
            if not yolo_results:
                return results
            yres = yolo_results[0]
            boxes = yres.boxes
            names = self.model.names if hasattr(self.model, 'names') else {}

            for box in boxes:
                cls_id = int(box.cls[0].item()) if box.cls is not None else -1
                conf = float(box.conf[0].item()) if box.conf is not None else 0.0
                if conf < self.confidence_threshold:
                    continue
                label = names.get(cls_id, str(cls_id))
                if self.class_filter and label.lower() not in self.class_filter:
                    # Nếu muốn giữ tất cả thì bỏ điều kiện này
                    pass  # có thể bỏ continue nếu muốn hiển thị tất cả
                xyxy = box.xyxy[0].tolist()
                x1, y1, x2, y2 = xyxy
                detection = {
                    'type': 'fire',
                    'bbox': [x1, y1, x2, y2],
                    'confidence': conf,
                    'label': label
                }
                results['detections'].append(detection)
                results['annotations'].append({
                    'type': 'bbox',
                    'bbox': [x1, y1, x2, y2],
                    'label': f'{label}',
                    'confidence': conf,
                    'color': (0, 0, 255) if label.lower() == 'fire' else (255, 140, 0)
                })

            results['metadata']['detection_count'] = len(results['detections'])
        except Exception as e:
            results['metadata']['error'] = str(e)
        finally:
            results['metadata']['processing_time'] = time.time() - start_time
        return results


def register_fire_model():
    if ULTRALYTICS_AVAILABLE:
        ok = model_registry.register('fire', FireDetectionProcessor)
        if ok:
            print("Fire model đã đăng ký thành công (fire)")
        else:
            print("Fire model không thể đăng ký")
    else:
        print("Không có ultralytics - bỏ qua đăng ký fire model")
