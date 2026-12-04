# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (dùng thống nhất cho baseline và cả ba vòng `round0`, `round1`, `round2` với cùng cấu hình 50 epoch, kích thước ảnh 640, `freeze=23`).
- **Số ảnh test và số box theo từng lớp:** 30 ảnh test thuộc 3 đoạn ghi (`R04`, `R05`, `R06`, mỗi đoạn 10 ảnh), gồm tổng cộng **105 box**: `car`: **86**, `truck`: **7**, `pedestrian`: **12**. *(Tham khảo dữ liệu train tích lũy đến hết vòng 2: 50 ảnh với 176 box, gồm `car`: 138, `truck`: 25, `pedestrian`: 13.)*
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Chạy `python tools/al.py init --seed 42` và giữ nguyên 20 ảnh gợi ý trong `selections/round0.txt`. Danh sách này lấy đều trên cả 7 đoạn ghi của tập pool (`R01`, `R02`, `R03`, `R07`, `R08`, `R09` mỗi đoạn 3 ảnh; `R10` 2 ảnh) và tự động cách nhau tối thiểu 3 giây giữa hai ảnh cùng đoạn. Lý do giữ danh sách này là để tập train khởi đầu có độ đa dạng bối cảnh cao (ánh sáng, góc camera, mật độ xe) và tránh trùng lặp khung hình liên tiếp.
- **Quy ước tôi tự thêm khi gán nhãn:**
  - Với xe bán tải (pickup) giữ thùng thấp tiêu chuẩn nhưng gắn thêm khung/giá sắt mở cao hơn cabin và kéo rơ-moóc (ví dụ `d19_037.jpg`): chỉ gán **`car`** ôm phần thân xe bán tải nhìn thấy, không gán rơ-moóc; chỉ gán `truck` khi xe đã lắp thùng chuyên dụng/thùng kín cao hơn cabin.
  - Áp dụng nhất quán quy tắc bỏ hẳn người đang đạp xe đạp (ví dụ `d19_253.jpg`) và bỏ các vật có chiều cao dưới 16 px trên ảnh gốc 480 × 300.

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.649 | 0.827 | 0.771 | 0.798 | 0.861 | 0.358 | 0.728 |
| round0 | 20 | 0.750 | 0.867 | 0.810 | 0.837 | 0.915 | 0.642 | 0.694 |
| round1 | 35 | 0.751 | 0.850 | 0.867 | 0.858 | 0.922 | 0.595 | 0.735 |
| round2 | 50 | 0.763 | 0.822 | 0.838 | 0.830 | 0.920 | 0.661 | 0.709 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 56 / 10 / 2 / 12 / 9 | `d19_085.jpg` (độ bất định 0.9314): ngã tư có nhiều xe đỗ xa chồng lấn ở bên trái và một người đi bộ đi ngang cắt đôi thân chiếc SUV xám ở phía phải khiến pre-label tách 1 xe thành 2 box riêng và tạo box trùng ở nhóm xe xa; `d19_060.jpg` (0.8847): nhiều xe lớn và xe tải đứng gần nhau dễ nhầm ranh giới `car`/`truck`. |
| round2 | 15 / 15 | 31 / 10 / 3 / 2 / 4 | `d19_107.jpg` (độ bất định 0.7835): cảnh ngược sáng hoàng hôn với bóng râm kéo dài, các xe ngược chiều ở xa chồng nhau (van trắng sát xe tối màu) và một xe bị cắt ở sát mép phải sau bụi cây; `d19_153.jpg` (0.6627): nhiều phương tiện đan xen khiến pre-label bỏ sót 1 `truck`. |

Nhìn chung, từ `round1` sang `round2`, số box phải thêm mới giảm mạnh (từ 12 xuống 2) và số box thừa phải xóa cũng giảm hơn một nửa (từ 9 xuống 4), cho thấy chất lượng pre-label của model được cải thiện rõ rệt sau khi học thêm 15 ảnh khó ở vòng 1.

## 4. Phân tích

- **So sánh model sau train với baseline COCO:**
  - Sau 3 lượt huấn luyện (50 ảnh train), **mAP50** tăng liên tục từ **0.649** (baseline) lên **0.750** (`round0`, +0.101), **0.751** (`round1`) và đạt **0.763** ở `round2` (+0.114 so với baseline). **Recall** cải thiện rõ từ **0.771** lên **0.867** (`round1`) và **0.838** (`round2`); **F1** đạt đỉnh **0.858** ở `round1` và giữ **0.830** ở `round2` (cao hơn baseline 0.798), trong khi **Precision** ở `round2` (**0.822**) gần tương đương baseline (**0.827**).
  - Xét **AP50 từng lớp** (baseline → `round0` → `round1` → `round2`):
    - `car`: `0.861` → `0.915` → `0.922` → `0.920` (+0.059); số FN giảm gần một nửa (17 xuống 9).
    - `truck`: `0.358` → `0.642` → `0.595` → `0.661` (+0.303); Precision cải thiện so với baseline (`0.333` → `0.385`, FP giảm từ 10 xuống 8) trong khi Recall ổn định ở `0.714` (5/7).
    - `pedestrian`: `0.728` → `0.694` → `0.735` → `0.709` (-0.019); ở `round2`, Recall giảm từ `0.583` xuống `0.500` (6 TP, 6 FN).
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất là `truck`** (+0.303 AP50, từ `0.358` lên `0.661`). Nguyên nhân là trọng số COCO baseline có định nghĩa `truck` lệch với guideline bài lab (dễ nhận nhầm xe bán tải, SUV lớn hoặc xe chuyên dụng thành `truck`, gây 10 FP trên bộ test). Khi được fine-tune với 25 box `truck` (trong đó vòng 1 bổ sung tới 12 box), model điều chỉnh lại ranh giới phân biệt tốt hơn nhiều. AP50 `truck` giảm nhẹ ở `round1` (`0.595`) rồi tăng trở lại ở `round2` (`0.661`) do bộ test chỉ có 7 box `truck`, nên chỉ thay đổi độ tin cậy hoặc 1–2 FP đã làm đường cong PR dao động lớn.
  - **Cải thiện kém nhất là `pedestrian`** (AP50 giảm nhẹ từ `0.728` xuống `0.709` ở `round2`, dù từng nhích lên `0.735` ở `round1`). Nguyên nhân chủ yếu là **mất cân bằng dữ liệu nặng**: toàn bộ 50 ảnh train chỉ có **13 box `pedestrian`** (`round0`: 7, `round1`: 3, `round2`: 3) so với 138 box `car`. Vì trọng số COCO gốc đã học lớp `person` trên dữ liệu rất lớn, việc fine-tune đầu phát hiện trên quá ít mẫu `pedestrian` (nhiều mẫu nhỏ, xa) khiến model khó tổng quát cho các tư thế khó trên tập test. *(Nếu xét giá trị AP50 tuyệt đối ở `round2`, `truck` vẫn là lớp có điểm thấp nhất ở mức `0.661` do còn 8 FP.)*
- **Lỗi theo ID ảnh (từ `results/round2/test_predictions.csv`, `metrics.json` và `preview.jpg`):**
  - **Ví dụ bỏ sót (FN):** `d19_266.jpg` — model `round2` bỏ sót cả 3 `pedestrian` đang đứng quanh cốp xe mở ở lề phải (chiều cao 45 px, 21 px và 18 px tại `[277, 144, 298, 189]`, `[311, 139, 322, 160]` và `[324, 135, 339, 153]`). *Giả thuyết:* một người đang cúi gập vào cốp xe (tư thế khác thường), hai người còn lại mặc đồ tối đứng trong bóng râm đậm sát hàng rào cây và bị che một phần bởi thân xe/hành lý; đồng thời tập train chỉ có 13 mẫu `pedestrian` nên model thiếu ví dụ tương tự để nhận diện.
  - **Ví dụ nhận nhầm (FP):**
    - `d19_037.jpg` — model dự đoán `truck` (độ tin cậy `0.512`, tọa độ `[162.7, 117.6, 406.0, 214.4]`, IoU `0.95` với nhãn thật `car`) lên chiếc xe bán tải trắng gắn khung sắt mở đang kéo rơ-moóc (đồng thời tạo 1 FN cho `car`). *Giả thuyết:* kích thước thân xe dài cùng khung giá sắt cao hơn cabin khiến đặc trưng hình ảnh rất giống xe tải công trình trong COCO, trong khi tập train chưa đủ mẫu pickup có giá sắt để model học chắc ranh giới theo guideline.
    - `d19_253.jpg` — model dự đoán `pedestrian` (độ tin cậy `0.625`, tọa độ `[440.7, 123.2, 465.7, 181.6]`) lên một người đang đạp xe đạp màu vàng ở mép phải. *Giả thuyết:* COCO gán người đạp xe là `person`, còn guideline của lab loại bỏ người đang ngồi trên xe đạp; với lượng mẫu âm tính dạng cyclist rất ít trong 50 ảnh train, model chưa loại bỏ được thiên lệch từ trọng số pretrained.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - Vòng 0 phân bố đều trên cả 7 đoạn ghi trong pool với mật độ thấp (**2.50 box/ảnh**, tổng 50 box / 20 ảnh), chứa nhiều khung hình thoáng và dễ nhận diện.
  - Các vòng active learning không trải đều mà dồn vào những đoạn có nhiều tình huống khó (`R07` chiếm 6/15 ảnh ở `round1`; `R01` và `R03` chiếm 8/15 ảnh ở `round2`) và có mật độ vật thể cao hơn rõ rệt (**5.33 box/ảnh** ở `round1` với 80 box; **3.07 box/ảnh** ở `round2` với 46 box). Nhiều ảnh có cảnh chồng lấn ở ngã tư, ngược sáng, bóng râm hoặc xe lớn dễ nhầm lớp. Tuy nhiên, chiến lược chọn theo độ bất định trung bình top-3 box bị chi phối mạnh bởi các cảnh đông `car`, nên số mẫu `pedestrian` được kéo vào rất ít (chỉ 3 box ở mỗi vòng 1 và vòng 2).

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**
  - **Cỡ mẫu quá nhỏ ở các lớp thiểu số:** `truck` chỉ có 7 box và `pedestrian` chỉ có 12 box (so với 86 box `car`). Chỉ cần thay đổi dự đoán trên 1–2 vật thể là AP50 của các lớp này đã biến động mạnh, kéo theo mAP50 (trung bình đều 3 lớp) dao động lớn. Vì vậy, chênh lệch nhỏ giữa `round0` (`0.750`), `round1` (`0.751`) và `round2` (`0.763`) hay việc F1 cao nhất ở `round1` (`0.858`) rồi giảm ở `round2` (`0.830`) có thể chịu ảnh hưởng lớn của nhiễu mẫu nhỏ chứ chưa chắc phản ánh chênh lệch thực sự trên dữ liệu lớn hơn.
  - **Độ đa dạng bối cảnh hạn chế:** 30 ảnh chỉ đến từ 3 đoạn ghi (`R04`, `R05`, `R06`), mỗi đoạn 10 khung hình có sự tương đồng về ánh sáng, tuyến đường và kiểu phương tiện, nên không đo được khả năng tổng quát trong các điều kiện khác như trời mưa, ban đêm, cao tốc hay khu vực đông người đi bộ.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - Tôi dừng ở **`round2`** (50 ảnh train) vì đã hoàn thành đầy đủ các vòng bắt buộc của pipeline, mAP50 đã tăng rõ so với baseline (`0.649` → `0.763`) và biên độ cải thiện bắt đầu chậm lại (`+0.101` ở vòng 0, `+0.001` ở vòng 1, `+0.012` ở vòng 2), nên dành phần thời gian còn lại cho việc phân tích lỗi và hoàn thiện báo cáo.
  - Nếu có thêm hai giờ, tôi sẽ: (1) Gán và train tiếp **`round3`** (15 ảnh đã có trong `selections/round3.txt`) để kiểm tra xu hướng hội tụ của `truck` và `pedestrian`; (2) Ở một nhánh thử nghiệm riêng, bổ sung tiêu chí **ưu tiên theo lớp thiểu số** (class-balanced uncertainty sampling) để chọn thêm các ảnh có dự đoán `pedestrian` và `truck` bất định thay vì để cảnh đông `car` áp đảo; (3) Thử nghiệm tách thêm tập validation từ pool để so sánh việc giảm `freeze` (mở khóa thêm tầng backbone) hoặc thử `yolo26s.pt` nhằm giảm lỗi nhầm pickup/`truck` và cyclist/`pedestrian`, đảm bảo không dùng điểm bộ test để chọn cấu hình.

