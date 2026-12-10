# Kết quả cảnh báo tầng 1

- Phản ánh A1–A7 (NEG/MIX): **557**.
- A8 đã chốt: **3**; trạng thái: {"CAN_XEM_XET":3}.
- Tổng số dòng cảnh báo: **560**.
- Số nhận xét có ít nhất một cảnh báo: **366**.
- Nguồn nhãn A1–A7: {"model":557}.
- Mức độ A1–A7 theo luật: {"unknown":437,"light":114,"serious":6}.

## Cách đọc kết quả

- Một nhận xét có thể có nhiều dòng A1–A7 và thêm một dòng A8; không cộng các dòng thành số nhận xét.
- Mức độ A1–A7 là gợi ý từ luật, severity_verified=false; chưa có đánh giá độ chính xác độc lập.
- evidence_text/evidence_spans_json giữ bằng chứng nguồn. severity_evidence_text là ngữ cảnh luật, lưu riêng.
- Đoạn thiếu, cắt từ, quá ngắn, vị trí mơ hồ hoặc MIX máy chưa tách khen/chê: chưa tự xếp mức độ.
- unknown là chưa xác định mức độ, không có nghĩa bình thường hoặc đã loại cảnh báo.
- A8 DA_DUYET/CAN_XEM_XET giữ quyết định gán nhãn; chưa phải trạng thái giải quyết công việc của quản lý.
- Không thêm dự đoán A8 ngoài danh sách system. Nhãn 0 đã duyệt bị loại; phần chưa duyệt không tự đổi thành 0.
- Chưa tạo tầng 2, chưa xây giao diện, không huấn luyện hoặc chạy lại mô hình.

## Các lý do cần xem xét của A1–A7

| Lý do | Số dòng |
|---|---:|
| Bằng chứng cần kiểm tra | 557 |
| Bằng chứng chưa đủ điều kiện xếp mức độ | 219 |
| Đoạn trích cắt giữa từ | 15 |
| Điểm dự đoán thấp | 40 |
| Thiếu bằng chứng | 7 |
| Thiếu bằng chứng hoặc chưa xác định được vị trí | 7 |
| MIX máy chưa tách đoạn khen và chê | 182 |
| Ngữ cảnh phủ định hoặc mơ hồ | 2 |
| Chưa khớp luật mức độ của khía cạnh | 209 |
| Nhãn cảm xúc chưa được người đọc xác nhận | 557 |
| Hai nhãn có điểm gần nhau | 14 |
| Đoạn trích quá ngắn | 65 |

Một dòng có thể có nhiều lý do; không cộng cột này thành tổng cảnh báo.
