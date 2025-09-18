import json
import cv2
import base64
from django.http import JsonResponse, HttpResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from django.shortcuts import render
from .stream_capture import stream_capture
from .ai_base import model_registry
from .processing_manager import processing_manager
import time
import numpy as np


def start_stream_capture(request):
    """Bắt đầu capture stream"""
    try:
        stream_capture.start_capture()
        return JsonResponse({'status': 'success', 'message': 'Stream capture started'})
    except Exception as e:
        return JsonResponse({'status': 'error', 'message': str(e)})


def stop_stream_capture(request):
    """Dừng capture stream"""
    try:
        stream_capture.stop_capture()
        return JsonResponse({'status': 'success', 'message': 'Stream capture stopped'})
    except Exception as e:
        return JsonResponse({'status': 'error', 'message': str(e)})


def get_current_frame(request):
    """Lấy frame hiện tại dưới dạng JPEG"""
    try:
        jpeg_bytes = stream_capture.get_frame_as_jpeg()
        if jpeg_bytes:
            return HttpResponse(jpeg_bytes, content_type='image/jpeg')
        else:
            return HttpResponse('No frame available', status=404)
    except Exception as e:
        return HttpResponse(f'Error: {str(e)}', status=500)


@csrf_exempt
@require_http_methods(["POST", "GET"])
def process_frame(request):
    """API endpoint để xử lý frame với AI (có dùng cache nếu processing nền đang chạy)"""
    try:
        # Lấy processor name từ request
        processor_name = request.GET.get('processor', 'dummy')
        processor = model_registry.get_processor(processor_name)
        
        if not processor:
            return JsonResponse({
                'error': f'Processor "{processor_name}" not found',
                'available_processors': model_registry.list_processors()
            }, status=400)
        
        # Nếu nền đang chạy và không ép buộc realtime thì trả cache
        force = request.GET.get('force', 'false').lower() == 'true'
        if processing_manager.running and not force and request.method == 'GET':
            cached, ts = processing_manager.get_cached(processor_name)
            if cached:
                results = cached['results']
                if request.GET.get('annotate', 'false').lower() == 'true' and cached['annotated_frame'] is not None:
                    _, buffer = cv2.imencode('.jpg', cached['annotated_frame'], [cv2.IMWRITE_JPEG_QUALITY, 80])
                    annotated_base64 = base64.b64encode(buffer.tobytes()).decode('utf-8')
                    results['annotated_frame'] = annotated_base64
                return JsonResponse({
                    'status': 'success',
                    'processor': processor_name,
                    'results': results,
                    'cached': True,
                    'age': time.time() - ts if ts else None
                })

        if request.method == 'POST':
            # Xử lý frame được upload
            if 'frame' in request.FILES:
                # Frame từ file upload
                file_data = request.FILES['frame'].read()
                nparr = np.frombuffer(file_data, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            else:
                # Frame từ base64
                data = json.loads(request.body)
                if 'frame_base64' in data:
                    frame_data = base64.b64decode(data['frame_base64'])
                    nparr = np.frombuffer(frame_data, np.uint8)
                    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                else:
                    return JsonResponse({'error': 'No frame data provided'}, status=400)
        else:
            # GET: Lấy frame từ stream hiện tại
            frame = stream_capture.get_latest_frame()
            if frame is None:
                return JsonResponse({'error': 'No current frame available'}, status=404)
        
        # Xử lý frame với AI
        results = processor.process_frame(frame)
        
        # Tùy chọn: trả về frame đã annotate
        if request.GET.get('annotate', 'false').lower() == 'true':
            annotated_frame = processor.annotate_frame(frame, results)
            _, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            annotated_base64 = base64.b64encode(buffer.tobytes()).decode('utf-8')
            results['annotated_frame'] = annotated_base64
        
        return JsonResponse({
            'status': 'success',
            'processor': processor_name,
            'results': results
        })
        
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


def ai_dashboard(request):
    """Dashboard để monitor AI processing"""
    context = {
        'available_processors': model_registry.list_processors(),
        'stream_url': getattr(stream_capture, 'stream_url', ''),
    }
    return render(request, 'ai_processor/dashboard.html', context)


def list_processors(request):
    """API để liệt kê các processor có sẵn"""
    processors = {}
    for name in model_registry.list_processors():
        processor = model_registry.get_processor(name)
        processors[name] = {
            'loaded': processor.is_loaded if processor else False,
            'processing_time': getattr(processor, 'processing_time', 0)
        }
    
    return JsonResponse({
        'status': 'success',
        'processors': processors
    })


def start_processing(request):
    interval = request.GET.get('interval')
    try:
        interval = float(interval) if interval else None
    except ValueError:
        interval = None
    processing_manager.start(interval=interval)
    return JsonResponse({'status': 'success', 'message': 'Processing manager started', 'interval': processing_manager.interval})


def stop_processing(request):
    processing_manager.stop()
    return JsonResponse({'status': 'success', 'message': 'Processing manager stopped'})


def processing_status(request):
    return JsonResponse({
        'status': 'success',
        'running': processing_manager.running,
        'cache': processing_manager.list_cached(),
        'interval': processing_manager.interval
    })
