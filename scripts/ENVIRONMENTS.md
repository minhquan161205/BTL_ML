# Môi trường hiện tại

Mặc định setup.cmd chuẩn bị `.venv-web`, Python3.14 và sklearn1.8.0 theo scripts/environments/web.txt. Web, Ridge, Tree, RF và **bản xuất Linear1.8** cùng dùng profile này. Không thay thư viện Python toàn máy.

Linear gốc được tạo bằng sklearn1.7.0 và vẫn giữ nguyên. Hai bản xuất trong runtime/linear_1_8 dựng lại đối tượng spline native từ knots/hệ số đã học, không fit; đã nạp lại nghiêm ngặt và khớp29.280 dự báo May/June, sai khác tối đa1.14e-13. Manifest ghi nguồn và cảnh báo khi nhập bản cũ. Không gọi checkpoint gốc1.7 là tương thích native1.8.

```powershell
setup.cmd
start.cmd
run_model.cmd core runtime/linear.py --service yellow --input Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly/Ket_qua_v2/Yellow/03_Test/yellow_test.parquet --output outputs/linear_predictions.csv
```

Nếu cần dùng đúng checkpoint gốc1.7, cài Python3.13 và chạy `setup.cmd --profile linear`, rồi `run_model.cmd linear scripts/verify_linear_runtime.py`. Đây là profile legacy tùy chọn; venv cài dở đã xóa khi tinh gọn. `--profile all` vẫn yêu cầu cả hai. Không bỏ qua cảnh báo phiên bản để ghi PASS.

Web xem kết quả không cần Torch. Suy luận RF–Chronos/đa bước dùng Python3.14 với requirements09/10 và weights trong outputs/pretrained. Thư viện/weights hiện có trên máy này; khi chuyển máy cần cài/tải theo manifest07. Tab Bản đồ gọi tiến trình Python suy luận riêng khi cần, chia sẻ Chronos CPU giữa hai dịch vụ. Python mặc định là nền của .venv-web; đặt TAXI_INFERENCE_PYTHON để chọn interpreter khác. Chế độ xem kết quả lưu không cần Torch.

Việc chuyển runtime và dựng lại snapshot chỉ là đối chiếu chức năng cần thiết cho sửa lỗi. Chưa chạy thêm holdout/browser hoặc đánh giá tổng quát hóa trong lượt tinh gọn.
