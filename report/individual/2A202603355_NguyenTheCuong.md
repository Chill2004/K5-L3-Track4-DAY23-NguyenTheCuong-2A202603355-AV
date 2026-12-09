# Day 23 · Báo cáo · nhánh AV

- Họ tên: Nguyễn Thế Cường
- MSSV: 2A202603355
- Nhánh chính: AV
- Dùng AI thế nào (nếu có): Dùng Claude Code (trợ lý lập trình) để đọc tài liệu lab, viết và giải thích code 7 TODO và bonus `oru_reupdate` trong `solution.py` (tôi chạy test sau mỗi TODO và đọc lại từng dòng), giải thích ý nghĩa lưới A–C và đọc số kết quả, và soạn bản nháp báo cáo này từ `results.json`. Các dự đoán A–D được trợ lý AI gợi ý để soạn trước từng thí nghiệm và được lưu trong `results.json`. Tôi chạy các thí nghiệm. Trợ lý AI cũng hỗ trợ rà soát báo cáo.

## 1. TODO

Kết quả `python -m pytest -q tests` (dán dòng cuối): <!-- điền --> (gồm cả 2 test bonus ORU).

Điểm dễ sai trong TODO 4 là lọc các cặp vượt gate sau khi giải Hungarian. Với ma trận chi phí [[0.49, 0.51], [0, 0.49]] và ngưỡng 0.5, cách đó chỉ giữ được một cặp hợp lệ. Đặt chi phí của ô 0.51 thành INF_COST trước khi giải giúp giữ được cả hai cặp ở đường chéo.

## 2. Bộ lọc · thí nghiệm A

**Dự đoán ban đầu** (chép nguyên văn `predictions.A.text` trong `results.json`): "Tôi đoán HOTA trên tập tuning ở chế độ normal sẽ cao nhất tại sigma_a=4, r_scale=2. Q ở mức này giúp track bám theo khi xe đổi vận tốc, còn R tăng giúp giảm khả năng gate loại nhầm phép đo đúng. Tôi dự đoán NIS_mean của cấu hình mặc định (sigma_a=1, r_scale=1) sẽ lớn hơn 2 vì nhiễu đo thực tế lớn hơn mức bộ lọc giả định. Tôi đoán cấu hình có NIS_mean gần 2 nhất có thể khác cấu hình có HOTA cao nhất, vì gate rộng hơn có thể giữ được nhiều phép đo đúng nhưng cũng dễ ghép nhầm giữa các xe chạy gần nhau."

| | cấu hình | HOTA tuning | HOTA eval | NIS_mean eval |
|---|---|---:|---:|---:|
| mặc định | σa 1 · σR×1 | 0.462 | 0.391 | 2.699 |
| chọn | σa 4 · σR×3 | 0.623 | 0.577 | 0.577 |

(normal, trung bình 4 seed; HOTA tuning lấy từ `A.tuning_means`, eval từ `A.eval_means`.)

- **NIS của cấu hình chọn so với 2:** NIS_mean eval = 0.577, nhỏ hơn nhiều so với 2 và dưới ngưỡng 0.8 × 2 = 1.6. Theo `nis_check`, bộ lọc **quá thận trọng (underconfident)**: S khai báo lớn hơn sai lệch thật của phần lớn phép đo. Ngược lại, cấu hình mặc định có NIS_mean = 2.699 > 1.2 × 2 = 2.4, tức **tự tin quá mức (overconfident)**. Trong cả lưới, chỉ σa 8 · σR×1 có NIS trong khoảng "consistent" (2.328, tuning), nhưng HOTA tuning của nó chỉ 0.574. Vậy **HOTA và NIS không chọn cùng một ô.** Lý do:
  1. Nhiễu thật không Gauss mà có đuôi dày (xe máy lượn, vật bị che một phần). Ở mặc định, NIS_mean = 2.699 nhưng `NIS_in95` vẫn là 0.924, gần 0.95: phần lớn mẫu bình thường, chỉ một ít mẫu ở đuôi rất lớn kéo trung bình lên.
  2. Với R nhỏ, gate χ² 9.21 chặt nên loại các phép đo đúng nhưng lệch xa đó. Track mất dấu và đổi ID: IDSW tuning 62.75 ở mặc định so với 7.0 ở cấu hình chọn.
  3. NIS chỉ tính trên các cặp **đã qua gate và được ghép**. Khi gate rộng, các phép đo bình thường cho NIS rất nhỏ, kéo trung bình xuống dưới 2, dù việc ghép cặp tốt hơn.
- **Hai ô cùng tỉ lệ σa / σR** (tuning, normal): σa 2 · σR×1 → σa 4 · σR×2 cho HOTA 0.499 → 0.619 và NIS 2.578 → 0.910. Tương tự, σa 4 · σR×1 → σa 8 · σR×2 cho HOTA 0.532 → 0.619 và NIS 2.432 → 0.817. Giải thích: nhân cả Q (∝ σa²) và R (∝ σR²) với cùng một hệ số k² thì Kalman gain K = P Hᵀ S⁻¹ giữ nguyên nếu hiệp phương sai P cũng tăng cùng hệ số và chuỗi phép đo được ghép giống nhau. RMSE_pos thể hiện đúng điều này: 0.251 so với 0.248, và 0.261 so với 0.264. Nhưng P và S lớn lên k² lần, nên:
  - NIS = yᵀS⁻¹y giảm. Nó giảm ít hơn 4 lần vì P khởi tạo không nhân theo, và gate rộng hơn cho thêm cặp lệch xa vào phép tính.
  - Gate Mahalanobis (cố định 9.21 theo d²) rộng ra theo mét, nên ghép được nhiều phép đo hơn.

  HOTA đổi là do **việc ghép cặp**, không phải do độ chính xác ước lượng.
- **Dự đoán đúng hay sai:**
  - Đúng: NIS mặc định > 2 (2.702 tuning), và NIS với HOTA chọn khác ô.
  - Gần đúng: ô tôi đoán (σa 4 · σR×2) đạt HOTA tuning 0.619, chỉ kém ô thắng σa 4 · σR×3 0.004. Bốn ô σa 4–8 · σR×2–3 đều nằm trong 0.619–0.623, gần như hoà.
  - Đoán thiếu: nhiễu thật lớn hơn tôi nghĩ, nên tăng R tới ×3 vẫn có lợi. Ô thắng nằm ở rìa lưới (r_scale = 3 lớn nhất), nên điểm tối ưu thật có thể còn xa hơn.
  - Về đánh đổi tôi đoán (gate rộng dễ ghép nhầm): có thấy ở σa 8 · σR×3, FP tuning tăng lên 9.5, so với 3.25 ở ô thắng.

## 3. Liên kết · thí nghiệm B

**Dự đoán ban đầu** (chép nguyên văn `predictions.B.text`): "Tôi dự đoán HOTA tăng mạnh nhất khi chuyển từ bậc 3 lên bậc 4 trên split eval, mật độ dense. Ở cảnh đông, xe bị che khuất thường chỉ còn vài điểm LiDAR nên detection dễ có điểm tin cậy thấp. Tầng ghép thứ hai của ByteTrack có thể dùng các detection này để nối tiếp những track chưa được ghép ở tầng đầu, nhờ đó giảm đứt track và đổi ID. Tôi đoán mức tăng ở normal sẽ nhỏ hơn vì xe ít bị che khuất hơn."

| bậc | HOTA eval normal | IDF1 | IDSW | HOTA eval dense |
|---|---:|---:|---:|---:|
| 1. Euclid 2 m · greedy · 1 tầng | 0.554 | 0.635 | 6.75 | 0.506 |
| 2. Mahalanobis · greedy · 1 tầng | 0.545 | 0.621 | 11.5 | 0.518 |
| 3. Mahalanobis · Hungarian · 1 tầng | 0.545 | 0.623 | 11.75 | 0.525 |
| 4. + ByteTrack 2 tầng | 0.577 | 0.675 | 6.75 | 0.560 |
| 5. Euclid 2 m · Hungarian · 2 tầng (đối chứng) | 0.582 | 0.682 | 5.25 | 0.526 |

(eval, trung bình 4 seed, σa 4 · σR×3; IDF1 và IDSW là của normal.)

- **Bậc tăng HOTA nhiều nhất và cơ chế:** bậc 3 → 4 (thêm ByteTrack hai tầng): +0.033 ở normal (0.545 → 0.577) và +0.035 ở dense (0.525 → 0.560).
  - Ở normal, IDF1 tăng 0.623 → 0.675, MOTA 0.518 → 0.576, IDSW giảm 11.75 → 6.75. Nhưng AssA gần như không đổi (0.614 → 0.615, B.eval_means).
  - Vậy phần tăng chủ yếu đến từ **phát hiện**. Xe sau xe buýt hoặc xe ở xa chỉ còn vài điểm LiDAR điểm thấp (0.1–0.5). Ở bậc 3, những detection này bị bỏ, track chỉ dự đoán và không được xuất ra. Tầng 2 cho track đã confirmed dùng chúng (với gate chặt 5.99), nên track tiếp tục được update và được xuất ra. Track ít đứt hơn thì cũng ít đổi ID hơn.
  - Cái giá: FP eval normal tăng 1.75 → 6.75, do một số bóng ma điểm thấp bị ghép vào track.
- **Hungarian so với greedy** (bậc 2 → 3): chênh −0.0004 HOTA ở normal (0.5449 → 0.5445) và +0.008 ở dense (0.518 → 0.525). Chênh ít vì sau gate Mahalanobis, mỗi track thường chỉ còn **một** detection ứng viên. Không có tranh chấp thì greedy và Hungarian chọn cùng một cặp; hai cách chỉ khác nhau khi hai track cùng giành một detection. Ở dense có nhiều xe máy sát nhau hơn nên tranh chấp xảy ra nhiều hơn, và Hungarian hơn rõ hơn một chút.
- **`dense` có đổi kết luận không:**
  - Bậc ByteTrack thắng lớn nhất ở cả hai mật độ, nên kết luận chính không đổi. Phần "normal tăng ít hơn" trong dự đoán của tôi chỉ đúng trên giấy (+0.033 so với +0.035, coi như bằng nhau). Lý do: xe buýt dừng 7 s che làn phải ở cả hai mật độ, nên detection điểm thấp sau vật che xuất hiện cả ở normal.
  - Dense **đổi kết luận về Mahalanobis so với Euclid** (bậc 4 so với bậc 5, cùng Hungarian và 2 tầng). Ở normal, Euclid 2 m hơn một chút: 0.582 so với 0.577. Ở dense, Mahalanobis hơn rõ: 0.560 so với 0.526, +0.035.
  - Cơ chế: khi R đã nới ×3, gate Mahalanobis rộng khoảng 2 m, gần bằng gate Euclid, nên ở cảnh thưa không còn lợi thế. Khi xe máy đi sát nhau, gate Mahalanobis theo hình dạng của P (kéo dài theo hướng chuyển động, hẹp theo chiều ngang) tách được hai xe, còn hình tròn 2 m thì không.
  - Ghi chú trung thực: trên tuning normal, ByteTrack (0.623) và Euclid đối chứng (0.622) gần như hoà; runner chọn ByteTrack theo tuning, và trên eval normal thứ tự đảo lại.

## 4. Vòng đời · thí nghiệm C

**Dự đoán ban đầu** (chép nguyên văn `predictions.C.text`): "Tôi dự đoán HOTA trên split tuning, mật độ normal, cao nhất ở n_init=3, max_age=10. Với n_init=1, track thật được xuất sớm hơn nhưng FP có thể tăng vì các detection nhiễu cũng được xác nhận ngay. Với n_init=5, FP có thể giảm, nhưng track thật dễ mất các khung đầu, nhất là khi xe vừa ló ra rồi lại bị che. Tôi đoán max_age=3 sẽ làm IDSW tăng vì track dễ bị xóa sau một quãng che ngắn và được tạo lại với ID mới. max_age=40 có thể giữ ID qua những quãng che ngắn hơn 4 giây, nhưng vẫn hết hạn nếu xe bị che đủ 7 giây. Trong lúc thiếu phép đo, P tăng làm gate rộng ra, nên track cũ dễ ghép nhầm và gây IDSW sau quãng mất dấu dài. Với output_coast=0, kéo dài max_age không trực tiếp làm tăng FP vì track chỉ đang dự đoán sẽ không được xuất ra."

- **Cấu hình chọn: n_init 1 · max_age 10** (HOTA tuning 0.651). So với mặc định n_init 3 · max_age 10, trên eval normal (trung bình 4 seed):
  - HOTA 0.577 → 0.603, IDF1 0.675 → 0.697, MOTA 0.576 → 0.615.
  - FP 6.75 → 16.5, IDSW 6.75 → 11.5, FN 1266.0 → 1131.75.

  Tôi đoán đúng `max_age = 10`, **sai `n_init`** (đoán 3, thực tế 1).
- **Đánh đổi:**
  - **n_init nhỏ thì phát hiện sớm hơn, đổi lại có thêm FP.** Trong tracker, track tentative chỉ được ghép với detection điểm cao và bị xoá ngay khi hụt một khung. ByteTrack tầng 2 lại chỉ dùng cho track confirmed. Với n_init 3, xe máy có detection chập chờn liên tục bị xoá rồi tạo lại, mỗi lần mất vài khung đầu và không được dùng detection điểm thấp. Với n_init 1, track confirmed ngay nên được ByteTrack hỗ trợ từ khung đầu. FN giảm trung bình 134.25 lượt bỏ sót, nhiều hơn hẳn số FP tăng thêm (+9.75), nên HOTA và MOTA đều tăng. Phần dự đoán "n_init 1 làm FP tăng" là đúng; tôi chỉ đánh giá thấp phần lợi về recall.
  - **n_init 5:** FP thấp nhất (1.0–2.5 ở max_age 3–10, tuning), nhưng HOTA chỉ 0.548–0.583 vì mất các khung đầu, đúng như dự đoán.
  - **max_age ngắn thì đổi ID sau quãng che ngắn.** Với n_init 1, max_age 3 cho IDSW 17.0 và HOTA 0.588 (tuning). Đúng dự đoán: track bị xoá rồi mở lại với ID mới.
  - **max_age dài thì ghép nhầm.** n_init 1 · max_age 40 cho IDSW 19.0 và **FP 49.25** (tuning). Dự đoán về IDSW đúng. Phần dự đoán về FP mới xét đến việc xuất track đang dự đoán và bỏ sót khả năng FP tăng khi track cũ ghép lại. Track đang chỉ dự đoán có P phình to (σa = 4) nên gate rộng, nó "vớ" được bóng ma hoặc detection của vật khác. Ngay khung đó track được update và được xuất ra, thành FP gián tiếp dù `output_coast = 0`. Xe buýt che 70 bước (7 s ở 10 Hz), nên 40 bước cũng không giữ nổi ID qua quãng đó, mà lại gây thêm lỗi.

## 5. Lỗi còn lại · diagnose và trình xem

Bảng `diagnose` (cấu hình cuối D thu-2, tuning, normal, tổng 4 seed tuning; từ `results/diagnose_tuning.csv`):

| id_changes | swap_0gap | gap_2_10 | gap_11plus | bike | car_bus | pair_bikes | after_occlusion |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 27 | 5 | 12 | 10 | 23 | 4 | 2 | 2 |

- **Loại đổi ID nhiều nhất:** nhóm **gap_2_10** (12/27), tiếp theo là gap_11plus (10/27). **Xe máy chiếm 23/27.** Hai cờ ngữ cảnh đều ít (pair_bikes 2, after_occlusion 2), nghĩa là phần lớn lỗi không đến từ cặp xe máy song song dựng sẵn hay từ xe buýt. Chúng đến từ xe máy lượn giữa các làn: xe máy nhỏ, có ít điểm LiDAR nên detection chập chờn vài khung (gap 2–10). Khi nó xuất hiện lại gần một xe máy khác, gate Mahalanobis (đã được nới rộng vì R ×3) chứa cả hai, và vị trí là thông tin duy nhất để phân biệt. Nhóm gap_11plus gồm các quãng mất dấu dài hơn `max_age` = 10, ví dụ 128 và 175 bước ở seed 901744: track cũ đã bị xoá nên vật nhận ID mới.
- **Ví dụ cụ thể:** seed **522251** (`--index 2`), từ **4.1 s đến 4.5 s**. Theo `diagnose_tuning_events.csv`, hai xe máy actor 11 và actor 12 đổi ID qua lại 5 lần:
  - 4.1 s: actor 11, ID 7 → 9 (gap 2 bước)
  - 4.3 s: actor 12, ID 7 → 9
  - 4.4 s: actor 12, ID 9 → 7
  - 4.5 s: actor 11, ID 9 → 7; cùng lúc actor 12, ID 7 → 9

  Không lần nào có cờ pair_bikes hay after_occlusion. Xem bằng `python run_lab.py view --mssv 2A202603355 --index 2` (`results/view_tuning2_normal.html`). Ở khung 4.5 s, hai xe máy chạy sát nhau, với hai hộp track màu xanh và hai cụm điểm LiDAR màu cam nằm cạnh nhau. Chuỗi đổi ID 7 ↔ 9 được xác định từ CSV chẩn đoán.

  ![Seed 522251 ở 4.5 s, hai xe máy chạy sát nhau](img/seed522251_4s.png)
- **Tracker cần thêm thông tin gì:**
  - Với hai xe máy sát nhau, vị trí 2D không đủ. Cần đặc trưng hình dạng của cụm LiDAR (kích thước, hướng, số điểm, cường độ phản xạ) làm "ngoại hình" để phân biệt, cùng với ràng buộc làn hoặc hướng chuyển động.
  - Với quãng mất dấu dài (gap_11plus, ví dụ seed 901744 lúc 15.7 s, actor 11, ID 11 → 15 sau 128 bước bị che), cần bộ nhớ re-ID giữ track đã xoá lâu hơn `max_age`, ghép lại bằng đặc trưng trên cộng với vị trí dự đoán hợp lý theo làn đường.

## 6. Thí nghiệm D (mở)

- **Giả thuyết** (chép `predictions.D.text`): "Giả thuyết: Trên split tuning, mật độ normal, tăng new_thresh từ 0.6 lên 0.7 sẽ giảm FP và tăng nhẹ HOTA so với cấu hình C (n_init=1, max_age=10). Với n_init=1, detection chưa ghép đủ điểm có thể tạo ngay một track confirmed. Ngưỡng cao hơn sẽ lọc bớt bóng ma có điểm từ 0.6 đến dưới 0.7 trước khi chúng tạo track. Tôi dự đoán FN sẽ tăng nhẹ vì một số xe thật, nhất là xe máy vừa ló ra sau vật che, có thể phải chờ thêm vài khung mới đủ điểm để mở track. Tôi kỳ vọng mức giảm FP đủ bù số khung thật bị bỏ lỡ, nên HOTA sẽ tăng."
- **Các lần thử trên tuning** (chỉ đổi một khoá `new_thresh`; HOTA tuning normal, trung bình 4 seed; C-chosen = 0.651):
  - `thu-1`: `new_thresh` 0.7. HOTA 0.629, FP 24.0 → 9.5, FN 952.25 → 1088.0.
  - `thu-2`: `new_thresh` 0.65. HOTA 0.643, FP 24.0 → 10.0, FN 952.25 → 1037.0.

  Tôi chọn `thu-2` để chạy `--final` vì có HOTA tuning normal cao hơn. Ở normal, hai mức ngưỡng cho FP gần như bằng nhau (10.0 so với 9.5): phần lớn bóng ma ở cảnh normal có điểm 0.6–0.65, và nâng tiếp lên 0.7 chỉ làm mất thêm xe thật.
- **Thay đổi** (nội dung `configs/my.json`): `{"new_thresh": 0.65}`

| | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense | IDSW eval normal |
|---|---:|---:|---:|---:|---:|
| C-chosen | 0.651 | 0.585 | 0.603 | 0.583 | 11.5 |
| của bạn (nhãn đã `--final`: thu-2) | 0.643 | 0.576 | 0.595 | 0.566 | 9.25 |

- **Kết luận và cơ chế:** giả thuyết **đúng ở cơ chế FP, sai ở HOTA**.
  - **FP giảm:** eval normal 16.5 → 6.75 (−59 %); eval dense 27.0 → 23.25 (chỉ −14 %).
  - **IDSW giảm:** eval normal 11.5 → 9.25; eval dense 12.75 → 10.5.
  - **Nhưng HOTA giảm:** −0.008 (eval normal) và −0.017 (eval dense). MOTA eval normal cũng giảm, 0.615 → 0.606.
  - Phần giảm nằm ở **phát hiện**, không phải liên kết. DetA eval normal giảm 0.590 → 0.579 và FN tăng 1131.75 → 1171.5, trong khi AssA gần như không đổi (0.626 → 0.621). Trên tuning normal, AssA còn tăng 0.691 → 0.700 nhờ ít track giả tranh detection.
  - Nhiều xe thật, nhất là xe máy ở xa hoặc bị che một phần, có điểm LiDAR trong khoảng 0.6–0.65. Nâng ngưỡng làm chúng mở track muộn vài khung, và mỗi khung bị bỏ lỡ đều là FN. Số FN tăng thêm (khoảng +40 khung, eval normal) lớn hơn số FP bớt đi (−9.75 khung).
  - Ở dense, nhiều bóng ma có điểm trên 0.65 nên ngưỡng lọc được ít, trong khi lượng xe máy thật bị chậm mở track tăng theo mật độ. Vì vậy dense thiệt nhiều hơn.
  - Phần "FN tăng nhẹ" trong dự đoán của tôi đã đánh giá thấp phần mất này. Chỉ dựa vào điểm tin cậy thì không tách được bóng ma khỏi xe máy thật ở xa. Muốn giảm FP mà không mất recall, cần thông tin khác như hình dạng hoặc kích thước cụm điểm, hoặc chỉ lọc chặt ở các vùng hay có bóng ma (gần biển báo, vùng bụi nước).
  - Bằng chứng từ `diagnose` với cấu hình D: tổng id_changes 27, ít hơn 38 với cấu hình C, cùng 4 seed tuning, normal. Điều này khớp với IDSW giảm.

## 7. Metric

Ở thang B (eval, normal, trung bình 4 seed), chuyển từ **bậc 1** (Euclid 2 m · greedy) sang **bậc 2** (Mahalanobis · greedy), hai nhóm metric chỉ **ngược hướng nhau**:

- MOTA tăng nhẹ, 0.515 → 0.519: theo MOTA thì Mahalanobis "tốt hơn".
- IDF1 giảm 0.635 → 0.621, HOTA giảm 0.554 → 0.545, IDSW tăng 6.75 → 11.5: theo IDF1 và HOTA thì "kém hơn".

Lý do: MOTA = 1 − (FN + FP + IDSW) / GT, và GT là khoảng 3009 khung vật. Mỗi lần đổi ID chỉ bị trừ **một** đơn vị, nên thêm khoảng 5 lần IDSW gần như không ảnh hưởng tới MOTA, còn FN giảm 16.0 đủ kéo MOTA lên. IDF1 và HOTA (qua AssA) thì đo **độ dài đoạn bám đúng một ID**: một lần đổi ID giữa quãng sẽ cắt đôi đoạn bám, có thể làm mất nhiều IDTP. Vì vậy cùng một thay đổi, MOTA khen còn IDF1 và HOTA chê.

Ví dụ thứ hai, cùng hiện tượng: ở thí nghiệm C (eval normal), n_init 1 làm IDSW tăng 6.75 → 11.5, nhưng IDF1 vẫn tăng 0.675 → 0.697 và HOTA tăng 0.577 → 0.603. Ở đây ID bị đứt nhiều hơn, nhưng các đoạn bám được nối dài ra nhờ track sinh sớm (FN giảm trung bình 134.25 lượt bỏ sót), nên tổng IDTP vẫn tăng. Số lần đổi ID một mình không nói lên chất lượng liên kết.

## 8. Bonus · ORU (oru_reupdate)

**Cài đặt:** `oru_reupdate` qua cả 2 test bonus (`python -m pytest -q tests -k bonus`: `2 passed`). Khi một track được ghép lại sau `gap ≥ 2` bước thiếu phép đo, hàm quay về trạng thái đã lưu ngay sau lần update thật cuối (`x_last`, `P_last`). Sau đó nó chạy lại `gap` bước, mỗi bước predict rồi update với phép đo ảo `z_i = z_last + (z_new − z_last)·i/gap` nằm trên đoạn thẳng nối hai phép đo thật. Nhờ vậy, vận tốc được ước lượng lại từ quãng đường xe thực sự đi trong lúc bị che, thay vì giữ vận tốc cũ đã trôi.

**Đo:** bật `{"oru": true}` (`configs/oru.json`, nhãn `oru`), chỉ đổi khoá này so với cấu hình C (n_init 1 · max_age 10 · σa 4 · σR×3). Tuning, trung bình 4 seed:

| tuning | HOTA | AssA | IDF1 | MOTA | IDSW | FP | RMSE_vel |
|---|---:|---:|---:|---:|---:|---:|---:|
| C-chosen · normal | 0.651 | 0.691 | 0.744 | 0.641 | 9.0 | 24.0 | 1.192 |
| oru · normal | 0.648 | 0.685 | 0.745 | 0.641 | 9.0 | 22.75 | 1.183 |
| C-chosen · dense | 0.585 | 0.631 | 0.663 | 0.576 | 13.0 | 23.25 | 1.454 |
| oru · dense | 0.588 | 0.626 | 0.670 | 0.582 | 11.25 | 23.25 | 1.420 |

**Không có số eval cho ORU.** `D --final` chỉ được chạy một lần và tôi đã dùng nó cho thay đổi chính của D (`new_thresh` 0.65, nhãn `thu-2`) trước khi làm bonus. Runner từ chối chạy eval lần thứ hai, và tôi không chạy eval cho ORU bằng cách khác. Vì vậy kết luận dưới đây chỉ dựa trên tuning.

**Kết luận: ORU gần như không giúp trong kịch bản này.**
- Normal: HOTA −0.003, IDSW không đổi (9.0).
- Dense: HOTA +0.003, IDSW 13.0 → 11.25, IDF1 +0.007.
- Cả hai mức chênh đều nhỏ hơn khoảng dao động giữa các ô gần nhau trong lưới A (khoảng 0.004).
- RMSE_vel giảm nhẹ ở cả hai mật độ: 1.192 → 1.183 (normal), 1.454 → 1.420 (dense). Như vậy ORU có sửa vận tốc đúng như thiết kế, nhưng phần sửa đó không đủ để đổi kết quả ghép cặp.

**Cơ chế, trả lời câu "quãng bị che thực tế là bao nhiêu bước":**
1. **ORU chỉ tác động lên track còn sống.** Với `max_age` = 10, track confirmed bị xoá khi `time_since_update > 10`, nên ORU chỉ chạy với gap từ 2 tới 11 bước, tức 0.2–1.1 s ở 10 Hz. Trong `diagnose_tuning_events.csv` (cấu hình D, tuning, normal), các lần đổi ID có gap rất phân tán: nhiều quãng 1–4 bước, và một nhóm dài **13–175 bước** (13, 14, 15, 17, 22, 60, 101, 128, 175). Xe buýt dừng 7 s, tương đương **70 bước**. Ở các quãng dài này, track đã bị xoá từ trước khi vật xuất hiện lại, nên ORU **không bao giờ được gọi**. Đúng những lỗi gap_11plus (10/27) mà ORU được thiết kế để sửa lại nằm ngoài tầm của nó.
2. **Với quãng ngắn 2–11 bước, mô hình vận tốc không đổi gần như không trôi.** Ô tô và xe buýt chạy đều 6.5–7.5 m/s, nên dự đoán sau 1 s vẫn sát vị trí thật, và ORU chỉ sửa một lượng nhỏ. R lại được nới ×3 nên mỗi phép đo ảo chỉ kéo trạng thái nhẹ.
3. **Dense được lợi nhiều hơn một chút** (IDSW −1.75) vì có nhiều xe máy lượn hơn. Xe máy đổi vận tốc ngang ngay trong quãng bị che ngắn, nên vận tốc học lại theo đoạn thẳng giúp lần ghép kế tiếp đúng hơn.

**Khi nào ORU sẽ đáng giá:** khi `max_age` đủ dài để track sống qua quãng che (ví dụ ≥ 70 bước cho xe buýt). Nhưng thí nghiệm C cho thấy chỉ kéo `max_age` lên 40 đã làm FP tăng lên 49.25 và IDSW lên 19.0 (tuning, n_init 1), vì gate phình to. Muốn khai thác ORU cần đi kèm một cơ chế giữ gate chặt, hoặc re-ID theo đặc trưng cho track đang bị che lâu.
