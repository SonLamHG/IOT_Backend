from django.apps import AppConfig


class AiProcessorConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'ai_processor'

    def ready(self):
        # Auto đăng ký fire model nếu module tồn tại
        try:
            from .fire_processor import register_fire_model
            register_fire_model()
        except Exception as e:
            print(f"[ai_processor] Không thể đăng ký fire model: {e}")
