# Rà soát nền tảng dùng chung bước 1–6

Ngày kiểm tra: 02/12/2026. Kết luận thực thi phải xem `status` trong `ket_qua_tong_kiem_tra.json` cùng thư mục; báo cáo này giải thích phạm vi và các con số đối chiếu.

## Nội dung kiểm tra

| Bước | Nội dung đối chiếu |
|---|---|
| 1. Kiểm tra nguồn | Đủ 12 file Yellow/Green tháng 1–6/2023; schema, thời gian, vùng, thống kê lỗi; SHA-256 trước/sau |
| 2. Làm sạch, gom giờ | Số gốc = giữ lại + cách ly; số lượt tổng hợp khớp lượt hợp lệ; đếm độc lập từ nguồn bằng ma trận NumPy, so từng ô của 263 vùng × 4.343 giờ × 2 dịch vụ |
| 3. Chọn vùng | Chỉ dùng tháng 1; kiểm tra điều kiện và thứ tự chọn; cố định 10 vùng riêng cho mỗi dịch vụ; bảng chọn đúng là tập con của bước 2 |
| 4. Đặc trưng | So toàn bộ 86.860 dòng trước lọc lịch sử bằng tra timestamp cho lag và tổng tích lũy cho rolling; kiểm tra lịch, DST, cờ chất lượng, các mẫu loại và schema |
| 5. Chia tập, tiền xử lý | Đủ 18 file; train/validation/test theo thời gian; CV mở rộng; khóa không trùng, không rơi mẫu; scaler chỉ fit train từng fold; X không chứa nhãn/cờ chất lượng |
| 6. Baseline, đánh giá | Đủ 40 bảng dự đoán; đối chiếu khóa, nhãn, công thức baseline, lỗi và MAE/RMSE với sklearn; CV mean/std, lỗi theo nhóm, lựa chọn bằng validation; không chấm test tháng 6 |

Ngoài kiểm tra dữ liệu thật, chạy đủ 43 unit test. Thử sao chép phần huấn luyện sang thư mục mới, kiểm tra import, CV, fit/predict và lưu/nạp Pipeline bằng DummyRegressor. Đây chỉ là thử giao diện, chưa huấn luyện bốn mô hình của nhóm.

## Số liệu chốt để bàn giao

| Đại lượng | Yellow | Green |
|---|---:|---:|
| Bản ghi nguồn | 19.493.620 | 405.180 |
| Lượt hợp lệ sau làm sạch | 19.269.389 | 403.973 |
| Bản ghi cách ly | 224.231 | 1.207 |
| Ô vùng–giờ được đếm lại độc lập | 1.142.209 | 1.142.209 |
| Vùng sử dụng | 10 | 10 |
| Mẫu đủ lịch sử | 41.750 | 41.750 |
| Train tháng 1–4 | 27.110 | 27.110 |
| Validation tháng 5 | 7.440 | 7.440 |
| Test tháng 6 | 7.200 | 7.200 |

Hai bộ bằng số mẫu vì cùng lưới giờ và cùng số vùng; số chuyến trong từng mẫu khác nhau. Không giảm Yellow xuống bằng số chuyến Green. Mỗi mẫu dự đoán số lượt của một vùng trong một giờ, không phải một chuyến taxi riêng.

Ba fold CV có train/validation lần lượt: 5.760/6.720; 12.480/7.430; 19.910/7.200 mẫu cho mỗi dịch vụ. Tất cả mô hình dùng cùng tập, cùng nhóm đặc trưng được chọn và cùng cách chấm để so sánh công bằng.

Baseline được chọn trên tháng 5 là `lag_168` cho cả hai bộ. Yellow: MAE 30,768817; RMSE 48,503046. Green: MAE 2,436828; RMSE 3,999227. Đây là mốc đối chiếu trên validation, không phải kết quả test hay kết quả thuật toán học máy của nhóm. Không so chất lượng hai dịch vụ chỉ bằng MAE tuyệt đối vì quy mô lượt đón khác nhau.

## Quy ước cần giữ khi làm mô hình

- Dùng `split_data.load_split` để lấy X/y/khóa, `preprocessing.make_model_pipeline` để tạo pipeline chưa fit; mỗi fold fit pipeline riêng trên train.
- Dùng `evaluation.make_scorers` cho tìm tham số; sklearn trả điểm âm cho loss, đổi dấu khi trình bày MAE/RMSE trung bình.
- Dự đoán âm được chặn về 0, không làm tròn trước khi tính điểm. Dùng cùng quy tắc cho mọi mô hình.
- Dự báo từng giờ, cho phép dùng số lượt các giờ trước đã quan sát. Đây không phải dự báo toàn bộ tháng khi chưa biết lịch sử trong tháng đó.
- Chốt tham số và cách xử lý bằng CV/validation trước khi đánh giá cuối trên test. Kiểm tra tính toàn vẹn file test không đồng nghĩa dùng test để chọn mô hình.

## Điều chỉnh và giới hạn

Đã bổ sung bộ kiểm tra toàn chuỗi, phép đếm độc lập và thử gói ở thư mục mới; cập nhật hướng dẫn chạy. Một ghi chú cũ trong bộ kiểm tra riêng bước 1–4 được sửa để không còn nói bước 5–6 chưa triển khai. Các đối chiếu trước/sau được lưu trong JSON, không chỉ dựa vào việc chương trình chạy không báo lỗi.

Giờ không có lượt được điền 0 khi nguồn có quan sát toàn cục trong giờ đó, theo giả định nguồn đầy đủ đã ghi cờ. Không thể chứng minh tất cả chuyến thực tế đều được ghi nhận. Không có mã chuyến duy nhất nên không khẳng định phát hiện được mọi bản ghi trùng.

`lag_24` và `lag_168` là 24/168 giờ đã trôi qua, không luôn cùng giờ địa phương khi đổi giờ mùa hè. Kết luận chỉ áp dụng 10 vùng hoạt động cao đã chọn của mỗi dịch vụ trong phạm vi dữ liệu hiện tại. Các vùng giữa Yellow và Green không nhất thiết giống nhau.

Đã thử trên môi trường Python hiện tại và lưu phiên bản tại `requirements_verified.txt`; chưa kiểm chứng cài mới trên Colab. Không có kết luận về độ chính xác bốn mô hình hoặc điểm môn học. Khi các giai đoạn đều đạt, nền tảng này đủ để bắt đầu phần huấn luyện riêng theo thiết kế hiện tại.

## Chạy lại

Từ thư mục dự án:

```text
python Chuan_bi_chung/07_Kiem_tra_va_ban_giao/kiem_tra_nen_tang_1_den_6.py
```

Cần 12 nguồn gốc và đầu ra hiện có. Chương trình tái tạo bước 1–6, lưu log từng giai đoạn, dừng nếu lỗi. Nguồn gốc không bị chỉnh sửa. Không dùng lệnh này đồng thời với quá trình khác đang ghi các đầu ra trên.
