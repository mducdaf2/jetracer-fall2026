# Dataset layout

```
data/
└── <category>/          # mặc định: apex
    └── <x>_<y>_<uuid>.jpg
```

`x`, `y` là toạ độ pixel của điểm apex trên ảnh gốc (góc trên bên trái là `(0, 0)`).
Ví dụ `apex/112_87_6c1f...jpg`. Các tool trong `tools/` tự đọc và tự đổi tên khi sửa label.
