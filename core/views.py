from django.conf import settings
from django.shortcuts import render


def home(request):
	return render(request, 'core/home.html', {
		'camera_url': getattr(settings, 'CAMERA_STREAM_URL', ''),
	})
