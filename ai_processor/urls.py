from django.urls import path
from . import views

urlpatterns = [
    # Stream control
    path('start/', views.start_stream_capture, name='start_stream'),
    path('stop/', views.stop_stream_capture, name='stop_stream'),
    path('frame/', views.get_current_frame, name='current_frame'),
    
    # AI processing
    path('api/process/', views.process_frame, name='process_frame'),
    path('api/processors/', views.list_processors, name='list_processors'),
    path('api/processing/start/', views.start_processing, name='start_processing'),
    path('api/processing/stop/', views.stop_processing, name='stop_processing'),
    path('api/processing/status/', views.processing_status, name='processing_status'),
    
    # Dashboard
    path('dashboard/', views.ai_dashboard, name='ai_dashboard'),
]