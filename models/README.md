# Model Files

Đặt các file model AI tại đây.

## Fire Detection Model
- Tên file: `fire.pt`
- Kiểu: YOLO (ultralytics)
- Đường dẫn hiện tại được cấu hình trong `settings.py` là: `BASE_DIR / 'fire.pt'`

### Hai cách sử dụng
1. Đơn giản: chép thẳng `fire.pt` vào thư mục gốc dự án (cùng cấp `manage.py`).
2. Gọn gàng: chép `fire.pt` vào thư mục `models/` rồi chỉnh `settings.py`:
   ```python
   FIRE_MODEL_PATH = BASE_DIR / 'models' / 'fire.pt'
   ```

Sau khi thêm model, restart server:
```powershell
.venv\Scripts\Activate.ps1
python manage.py runserver
```

Nếu vẫn báo không tìm thấy file, kiểm tra:
```powershell
dir .
dir models
```
