import threading
import time
from typing import Dict, Any, Optional
from .stream_capture import stream_capture
from .ai_base import model_registry

class ProcessingManager:
    """Quản lý vòng lặp lấy frame + chạy AI nền để tránh nhiều request đè lên camera"""
    def __init__(self):
        self.thread: Optional[threading.Thread] = None
        self.running = False
        self.interval = 0.5  # giây giữa các lần xử lý (2 FPS)
        self.lock = threading.Lock()
        self.cache: Dict[str, Dict[str, Any]] = {}
        self.last_updated: Dict[str, float] = {}
        self.default_processors = ['dummy', 'fire']  # chạy các model này nếu có

    def start(self, processors: Optional[list] = None, interval: float = None):
        if self.running:
            return
        if interval:
            self.interval = interval
        self.running = True
        self.processors = processors or self.default_processors
        stream_capture.start_capture()  # đảm bảo camera chạy một lần
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=5)

    def _loop(self):
        while self.running:
            frame = stream_capture.get_latest_frame()
            if frame is None:
                time.sleep(0.2)
                continue
            for name in list(self.processors):
                processor = model_registry.get_processor(name)
                if not processor or not processor.is_loaded:
                    continue
                try:
                    results = processor.process_frame(frame)
                    annotated = processor.annotate_frame(frame, results)
                    # Lưu cache
                    with self.lock:
                        self.cache[name] = {
                            'results': results,
                            'annotated_frame': annotated,
                        }
                        self.last_updated[name] = time.time()
                except Exception as e:
                    with self.lock:
                        self.cache[name] = {
                            'results': {'error': str(e)},
                            'annotated_frame': None,
                        }
                        self.last_updated[name] = time.time()
            time.sleep(self.interval)

    def get_cached(self, name: str):
        with self.lock:
            data = self.cache.get(name)
            ts = self.last_updated.get(name)
            return data, ts

    def list_cached(self):
        with self.lock:
            return {k: {'age': time.time() - self.last_updated.get(k, 0)} for k in self.cache.keys()}

processing_manager = ProcessingManager()
