import cv2
import numpy as np
import requests
from io import BytesIO
from PIL import Image
import threading
import time
from django.conf import settings


class StreamCapture:
    """Service để lấy frame từ MJPEG stream của ESP32-CAM"""
    
    def __init__(self, stream_url=None):
        self.stream_url = stream_url or getattr(settings, 'CAMERA_STREAM_URL', '')
        self.current_frame = None
        self.is_running = False
        self.capture_thread = None
        self.frame_lock = threading.Lock()
        
    def start_capture(self):
        """Bắt đầu capture stream trong background thread"""
        if self.is_running:
            return
            
        self.is_running = True
        self.capture_thread = threading.Thread(target=self._capture_loop)
        self.capture_thread.daemon = True
        self.capture_thread.start()
        
    def stop_capture(self):
        """Dừng capture stream"""
        self.is_running = False
        if self.capture_thread:
            self.capture_thread.join(timeout=5)
            
    def _capture_loop(self):
        """Loop capture frame từ MJPEG stream"""
        try:
            # Sử dụng OpenCV VideoCapture cho MJPEG stream
            cap = cv2.VideoCapture(self.stream_url)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Giảm buffer để real-time
            
            while self.is_running:
                ret, frame = cap.read()
                if ret:
                    with self.frame_lock:
                        self.current_frame = frame.copy()
                else:
                    # Fallback: thử dùng requests nếu OpenCV không hoạt động
                    self._capture_with_requests()
                    
                time.sleep(0.033)  # ~30 FPS
                
        except Exception as e:
            print(f"Lỗi capture stream: {e}")
            # Fallback sang requests
            self._capture_with_requests()
        finally:
            if 'cap' in locals():
                cap.release()
    
    def _capture_with_requests(self):
        """Fallback method dùng requests để lấy frame"""
        try:
            response = requests.get(self.stream_url, stream=True, timeout=5)
            if response.status_code == 200:
                # Xử lý MJPEG stream boundary
                boundary = None
                for line in response.iter_lines():
                    if b'boundary=' in line:
                        boundary = line.split(b'boundary=')[1].strip()
                        break
                
                if boundary:
                    buffer = b''
                    for chunk in response.iter_content(chunk_size=1024):
                        buffer += chunk
                        # Tìm JPEG frame trong buffer
                        start = buffer.find(b'\xff\xd8')  # JPEG start
                        end = buffer.find(b'\xff\xd9')    # JPEG end
                        
                        if start != -1 and end != -1:
                            jpeg_data = buffer[start:end+2]
                            try:
                                # Convert JPEG bytes thành OpenCV frame
                                nparr = np.frombuffer(jpeg_data, np.uint8)
                                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                                if frame is not None:
                                    with self.frame_lock:
                                        self.current_frame = frame
                            except Exception as e:
                                print(f"Lỗi decode JPEG: {e}")
                            
                            buffer = buffer[end+2:]
                            
        except Exception as e:
            print(f"Lỗi capture với requests: {e}")
            time.sleep(1)  # Chờ trước khi retry
    
    def get_latest_frame(self):
        """Lấy frame mới nhất"""
        with self.frame_lock:
            return self.current_frame.copy() if self.current_frame is not None else None
    
    def get_frame_as_jpeg(self):
        """Lấy frame dưới dạng JPEG bytes"""
        frame = self.get_latest_frame()
        if frame is not None:
            _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            return buffer.tobytes()
        return None


# Global instance
stream_capture = StreamCapture()