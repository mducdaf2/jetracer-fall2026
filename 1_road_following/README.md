# 1_road_following

Pipeline tự build cho xe tự hành JetRacer, kế thừa ý tưởng của
`jetracer/notebooks/interactive_regression.ipynb` và `road_following.ipynb`, nhưng tách thành
4 bước rõ ràng và **dùng ONNX** thay vì torch2trt:

```
collect/label (Jetson)  ->  train (PC/Jetson)  ->  export ONNX  ->  run on Jetson
```

Toàn bộ path trong `configs/default.json` được tính tương đối với thư mục `1_road_following/`,
nên copy config sang Jetson vẫn chạy nguyên.

## Cấu trúc

| Đường dẫn | Vai trò |
| --- | --- |
| `configs/default.json` | Cấu hình dataset, model, train, camera, runtime |
| `common/` | `XYDataset`, model ResNet18, preprocessing, đọc config/checkpoint |
| `tools/collect_live.py` | Chụp ảnh từ camera + click label apex ngay trên Jetson |
| `tools/label_offline.py` | Mở lại ảnh đã chụp, sửa tọa độ apex / xoá ảnh |
| `tools/check_dataset.py` | Thống kê + ảnh contact sheet để kiểm tra label |
| `tools/train.py` | Train/val split, MSE trên (x,y), early stopping, checkpoint |
| `tools/export_onnx.py` | Xuất ONNX + so sánh output PyTorch vs ONNX |
| `tools/benchmark_onnx.py` | Đo ms/frame và FPS theo execution provider |
| `runtime/run.py` | Vòng lặp camera -> ONNX -> `NvidiaRacecar` |
| `runtime/onnx_runner.py` | ONNX Runtime, tự fallback TensorRT -> CUDA -> CPU |
| `runtime/camera.py` | `CSICamera` / `USBCamera` / `cv2.VideoCapture` |
| `runtime/vehicle.py` | Điều khiển xe, có chế độ `--dry-run` |
| `data/`, `runs/` | Dataset và output (checkpoint, ONNX, log) |

## Quy ước dữ liệu (giữ nguyên sample)

- Ảnh nằm ở `data/<category>/<x>_<y>_<uuid>.jpg`, ví dụ `data/apex/112_87_uuid.jpg`.
- `x` là toạ độ ngang, `y` là toạ độ dọc tính bằng pixel trên ảnh gốc.
- Target đưa về `[-1, 1]`: `x = 2*(px/W - 0.5)`, `y = 2*(py/H - 0.5)`.
- Model output `2 * số category`: với category thứ `i` lấy `output[2i], output[2i+1]`.
- Ảnh BGR từ camera được đưa qua `PIL.fromarray` rồi resize + normalize ImageNet —
  **giống hệt** `notebooks/utils.py` của repo gốc. Nếu đổi sang thật sự BGR->RGB,
  đặt `bgr_to_rgb: true` trong config và train lại từ đầu.

## 0. Cài đặt

Trên PC (train/export), Python 3.8+:

```bash
pip install -r requirements_pc.txt
```

Trên Jetson (chạy model) dùng image JetCard/JetPack 4.5.1 có sẵn `torch`, `torchvision`,
`jetcam`, `jetracer`, `onnxruntime`. Nếu cần cài thêm:

```bash
pip install -r requirements_jetson.txt
```

> `onnxruntime-gpu` trên Jetson cần bản build phù hợp JetPack. Nếu không có EP GPU,
> code tự chạy CPUExecutionProvider — vẫn đúng output nhưng chậm hơn.

## 1. Thu thập & label

### 1a. Trực tiếp trên Jetson (cửa sổ OpenCV)

Cần display (`ssh -X jetson@...` nếu chạy từ xa):

```bash
python tools/collect_live.py --category apex --camera csi
```

- **Click trái**: lưu khung hình hiện tại với điểm apex vừa click.
- `+` / `-`: đổi category (nếu config có nhiều category).
- `q` hoặc `Esc`: thoát.

### 1b. Không có display: dùng notebook widget

Mở `notebooks/collect_label_widget.ipynb` trong Jupyter Lab trên Jetson. Cần thêm
`jupyter_clickable_image_widget` (`pip install jupyter_clickable_image_widget`).

### 1c. Sửa label offline (trên PC hoặc Jetson)

```bash
python tools/label_offline.py --category apex --max-width 960
```

- Click trái = diểm apex mới, file tự đổi tên theo toạ độ.
- `n`/`space` ảnh tiếp, `p` ảnh trước, `d` xoá (ấn 2 lần), `r` reload, `q` thoát.

Kiểm tra nhanh:

```bash
python tools/check_dataset.py --output runs/dataset_preview.jpg
```

> Mẹo như notebook gốc: chụp đa góc, ánh sáng khác nhau; thêm flip ngang và color jitter
> đã được bật mặc định trong `configs/default.json`.

## 2. Train

```bash
python tools/train.py --epochs 30
python tools/train.py --resume runs/checkpoints/last.pth --device cuda
```

Kết quả:

- `runs/checkpoints/best.pth` (val loss thấp nhất), `last.pth`
- `runs/logs/train_history.csv` (epoch, train MSE, val MSE, lỗi pixel trung bình)

Có thể override không cần sửa config: `--batch-size`, `--lr`, `--val-fraction`,
`--out-dir`, `--amp`. Loss là MSE giữa output của đúng category và target `(x, y)`.

## 3. Xuất ONNX

```bash
python tools/export_onnx.py
python tools/export_onnx.py --checkpoint runs/checkpoints/best.pth --output runs/models/road_following.onnx --opset 11
```

Script tự kiểm tra cấu trúc bằng `onnx.checker` và so sánh output PyTorch/ONNX
(`max abs diff` nên < 1e-3). Tuỳ chọn `--simplify` (cần `onnxsim`).

Đo tốc độ trên Jetson:

```bash
python tools/benchmark_onnx.py --iters 100
```

## 4. Chạy trên phần cứng

Copy `1_road_following/` (đặc biệt `configs/` và `runs/models/`) sang Jetson, sau đó:

```bash
# 1) Test pipeline, KHÔNG điều khiển servo/ESC
python runtime/run.py --dry-run --camera cv2 --max-frames 30

# 2) Test bằng CSI camera nhưng vẫn chưa cho xe chạy
python runtime/run.py --dry-run --max-frames 30

# 3) Chạy thật (bắt đầu throttle thấp)
python runtime/run.py --throttle 0.10
```

Tham số chỉnh trực tiếp lúc chạy: `--steering-gain`, `--bias`, `--smoothing`,
`--fps`, `--camera`, `--onnx`, `--no-preview`. Mặc định lấy từ config.

- Nếu xe **lắc ngang**: giảm `steering_gain` hoặc tăng `steering_smoothing`.
- Nếu xe **vào cua muộn**: tăng `steering_gain`.
- Nếu xe **lệch phải**: giảm `bias` (ví dụ `-0.05`); lệch trái thì tăng `bias`.
- `NvidiaRacecar` cũng có gain phần cứng (`steering_gain=-0.65` mặc định); config
  `runtime.steering_gain` là hệ số nhân thêm từ output mạng, giống `STEERING_GAIN`
  trong notebook gốc.

Luôn giữ tay gần nút nguồn/ESC khi chạy lần đầu. `q` hoặc `Ctrl+C` sẽ đưa steering
về 0 và tắt throttle trong block `finally`.

## Troubleshooting

| Triệu chứng | Cách xử lý |
| --- | --- |
| Camera CSI lỗi `nvargus` | `sudo systemctl restart nvargus-daemon` |
| `onnxruntime` không có TensorRT EP | Kiểm tra `python -c "import onnxruntime; print(onnxruntime.get_available_providers())"`; code tự fallback CUDA/CPU |
| Output ONNX khác PyTorch | So sánh lại preprocessing, `--opset`, và category order trong checkpoint |
| `cv2.imshow` lỗi khi SSH | Dùng `--no-preview` hoặc notebook widget |
| Train lỗi tải weights ImageNet | Đặt `model.pretrained: false` trong config (máy không có mạng) |
| Xe chạy ngược hướng steering | Đổi dấu `runtime.steering_gain` (ví dụ `0.75` -> `-0.75`) |
