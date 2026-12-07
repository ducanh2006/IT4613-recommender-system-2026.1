# Báo cáo triển khai cải tiến CineVerse

## 1. Tóm tắt

Đợt triển khai này nhằm biến kiến trúc hybrid 4 module / 3 tầng từ **trộn điểm tuyến tính** (`β`) thành kiến trúc **hai giai đoạn có reranker học được** (retrieval → learning-to-rank), theo kế hoạch P0.

Kết quả: **hạ tầng reranker đã hoàn chỉnh và chạy được end-to-end, nhưng không đạt chỉ tiêu chất lượng**. Trên tập test, `hybrid_3tier_rerank` đạt nDCG@10 = **0.1091**, thấp hơn `hybrid_3tier` hiện có (**0.1163**) một cách có ý nghĩa thống kê (Δ = −0.0072, CI 95% [−0.0117, −0.0030], p Holm = 0.0329). Đây là một kết quả âm tính trung thực, không phải lỗi cài đặt: reranker cũng kém hơn blend ngay trên tập dev dùng để early-stop (0.1891 so với 0.2003), và mọi cấu hình thay thế đã thử đều không vượt được blend.

Ngoài ra, đánh giá theo segment (P1b) đã được triển khai và cho thấy reranker thoái hóa chủ yếu ở người dùng có lịch sử dài (21+ rating) và ở các nhóm thể loại Drama / Romance.

## 2. Môi trường và tái lập

| Hạng mục | Trạng thái |
| --- | --- |
| Python | 3.12.7 (Windows, không có `.venv` sẵn) |
| Môi trường | Tạo `.venv` với `--system-site-packages`, pin `starlette==0.36.3` để khớp `fastapi==0.109.2` |
| Nguyên nhân | Môi trường toàn cục có `starlette 1.10.0` (không tương thích FastAPI 0.109: `APIRouter(on_startup=...)` đã bị bỏ) |
| Dữ liệu | `data/processed/ml-1m` có sẵn; không cần raw ML-1M |
| Artifacts | `backend/artifacts/hybrid/` có `lightgcn.pt`, `sasrec.pt`, idmaps, `beta.json`, `config.json`, `content_features.npz` |
| LightGBM | 4.6.0 (đã có trong môi trường; thêm vào `backend/requirements.txt`) |

Một lỗi tương thích Windows có sẵn đã được sửa: `scripts/check_private_access.py` so khớp chuỗi POSIX `/recommender/models/` nên không bao giờ khớp đường dẫn Windows. Đổi sang `path.as_posix()`.

Bộ test: **173 passed** trước thay đổi, **182 passed** sau (thêm 9 test mới cho reranker feature).

## 3. Đã triển khai

### 3.1 P0 — Reranker học được

Thành phần mới:

| File | Vai trò |
| --- | --- |
| `backend/app/recommender/hybrid/rerank_features.py` | Trích đặc trưng dùng chung cho train và serving; khai báo `FEATURE_GROUPS` để ablation theo nhóm |
| `scripts/build_rerank_dataset.py` | Sinh dataset từ validation: stage-1 top-N, nhãn từ validation, gate candidate recall, chia val-train/val-dev 70/30 |
| `scripts/train_reranker.py` | Huấn luyện LightGBM `lambdarank`, early stopping trên val-dev |
| `backend/app/recommender/hybrid/three_tier.py` | Stage 2 tùy chọn: `reranker_path`, `rerank_top_n`, `rerank_drop_groups`; thiếu artifact thì fallback weighted như cũ |
| `scripts/run_hybrid_eval.py` | Thêm 6 dòng đánh giá reranker + ablation, lưu per-user metrics, CI cho rerank |
| `evaluation/hybrid_report.py` | Cập nhật `METRICS_ROWS`, hiển thị significance bổ sung |
| `tests/test_rerank_features.py` | 9 test cho feature builder, drop groups, genre profiles, fallback |

Đặc trưng (23 chiều): điểm 4 module (`cf`, `seq`, `cb`, `kb`) dạng raw/normalized/rank, `blend`, cờ `has_*`, metadata phim (genre match, năm, popularity, avg rating, vote count), và thông tin user (`n_train`, cold flag).

**Candidate recall gate:**

| Top-N | Recall ứng viên |
| --- | ---: |
| 200 | 0.7856 |
| 500 | 0.8970 |
| **600** | **0.9173** |

Chọn N = 600 để vượt ngưỡng 90%.

**Cấu hình huấn luyện:** 1.489.200 dòng train / 637.800 dòng dev, 2.482 user train / 1.063 user dev, tỷ lệ positive 0.15%. Kết quả: best iteration 49, dev NDCG@10 (theo LightGBM) 0.2616.

### 3.2 P1b — Báo cáo theo segment

`scripts/segment_report.py` đọc `results/hybrid/per_user_metrics.csv` và xuất `results/hybrid/segment_report.md`: nDCG/Recall theo bucket `n_train` (0, 1–4, 5–20, 21+) và thể loại chính của user, kèm Δ và CI so với `hybrid_3tier` và `sasrec`.

## 4. Kết quả

### 4.1 Bảng metrics trên test (k=10, leave-one-out, 3509 user)

| Model | nDCG@10 | Recall@10 |
| --- | ---: | ---: |
| popularity | 0.0092 | 0.0185 |
| item_knn | 0.0372 | 0.0784 |
| content_based | 0.0194 | 0.0393 |
| knowledge_based | 0.0238 | 0.0467 |
| lightgcn | 0.0244 | 0.0490 |
| sasrec | 0.1055 | 0.1995 |
| **hybrid_3tier** | **0.1163** | **0.2172** |
| hybrid_uniform | 0.0520 | 0.1026 |
| hybrid_capped_2000 | 0.1082 | 0.1983 |
| no_cf | 0.1098 | 0.2066 |
| no_seq | 0.0291 | 0.0584 |
| no_cb | 0.1124 | 0.2072 |
| hybrid_3tier_rerank | 0.1091 | 0.2001 |
| hybrid_3tier_rerank_capped | 0.0995 | 0.1818 |
| rerank_no_cf | 0.1044 | 0.1955 |
| rerank_no_cb | 0.1023 | 0.1892 |
| rerank_no_kb | 0.1082 | 0.2006 |
| rerank_no_metadata | 0.0988 | 0.1901 |

### 4.2 Ý nghĩa thống kê

| So sánh | Δ nDCG@10 | CI 95% | p Holm |
| --- | ---: | --- | ---: |
| hybrid_3tier vs sasrec | +0.0108 | [0.0071, 0.0149] | <0.0001 |
| hybrid_3tier_rerank vs sasrec | +0.0036 | [−0.0013, 0.0084] | 0.0544 |
| hybrid_3tier_rerank_capped vs sasrec | −0.0060 | [−0.0119, −0.0003] | 0.3270 |
| **hybrid_3tier_rerank vs hybrid_3tier** | **−0.0072** | **[−0.0117, −0.0030]** | **0.0329** |

Reranker không vượt được SASRec một cách có ý nghĩa, và **kém hơn rõ rệt** so với hybrid hiện tại.

### 4.3 Ablation theo nhóm đặc trưng

Trên cùng booster, đặt một nhóm đặc trưng về NaN:

| Nhóm bị bỏ | nDCG@10 |
| --- | ---: |
| (không bỏ) | 0.1091 |
| cf | 0.1044 |
| cb | 0.1023 |
| kb | 0.1082 |
| metadata | 0.0988 |

Mỗi nhóm đều đóng góp dương *bên trong reranker* (bỏ đi thì giảm), nhiều nhất là metadata. Tuy vậy, toàn bộ reranker vẫn thấp hơn blend 0.1163.

### 4.4 Phân tích trên tập dev

Đo NDCG@10 trên 968 dev user có positive, trong cùng top-600 ứng viên:

| Cách xếp hạng | NDCG@10 |
| --- | ---: |
| Stage-1 blend | 0.2003 |
| Reranker hiện tại | 0.1891 |
| Binary logistic, 50 rounds | 0.1920 |
| Binary logistic, 150 rounds | 0.1915 |
| LambdaRank nhỏ (leaves=7), 50 rounds | 0.1929 |
| LambdaRank nhỏ (leaves=7), 150 rounds | 0.1960 |

Không cấu hình nào vượt blend. Reranker kém ngay trên tập dùng để chọn mô hình, nên kết quả test là hệ quả của mô hình chứ không phải dao động ngẫu nhiên.

### 4.5 Đánh giá theo segment (P1b)

Với nhóm `n_train`:

| Model | 21+ | 5–20 |
| --- | ---: | ---: |
| hybrid_3tier | 0.1129 | 0.1865 |
| hybrid_3tier_rerank | 0.1062 | 0.1682 |
| rerank_no_metadata | 0.0971 | 0.1329 |

Δ của rerank so với hybrid ở nhóm 21+: −0.0067 [−0.0113, −0.0020]. Ở nhóm 5–20: −0.0183 [−0.0476, 0.0070] (chưa đủ ý nghĩa, n = 165).

Theo thể loại chính, rerank giảm có ý nghĩa ở Drama (−0.0098 [−0.0170, −0.0028], n = 1498) và Romance (−0.0187 [−0.0411, −0.0014], n = 71); Comedy giảm nhưng chưa đủ ý nghĩa (−0.0053).

## 5. Phân tích nguyên nhân

1. **Blend đã rất mạnh và đặc trưng `blend` chiếm phần lớn importance.** Reranker có ít dư địa để cải thiện, trong khi lambdarank với danh sách 600 ứng viên và ~1 positive/user dễ học nhiễu.
2. **Mất cân bằng cực đoan (0.15% positive)** cùng số user huấn luyện hữu hạn (2.482) làm mô hình khó tổng quát hóa sang item cuối cùng.
3. **Metadata kéo thứ hạng về phía phổ biến/cũ**, trong khi positive của ML-1M phụ thuộc mạnh vào chuỗi hành vi; ablation cho thấy bỏ metadata làm giảm mạnh hơn, nhưng chính metadata cũng có thể là nguồn overfit.
4. **Tín hiệu tuần tự đã bị blend khai thác gần hết** (`seq=0.8`); reranker chủ yếu sắp xếp lại phần đuôi, nơi nhãn gần như ngẫu nhiên.

## 6. Trạng thái so với kế hoạch

| Mục | Trạng thái |
| --- | --- |
| P0 reranker — hạ tầng | ✅ hoàn thành |
| P0 reranker — gate ứng viên | ✅ 91.7% |
| P0 reranker — chỉ tiêu ≥ 0.120 | ❌ không đạt (0.1091, kết quả âm tính) |
| P0 — ablation feature-group | ✅ có |
| P1b segment report | ✅ hoàn thành |
| P1a co-visitation | ⬜ chưa làm |
| P2a cải thiện SASRec | ⬜ chưa làm |
| P2b content cho phim mới | ⬜ chưa làm |
| P3a re-rank trong phiên | ⬜ chưa làm |
| P3b ML-32M | ⬜ chưa làm |

## 7. Đề xuất tiếp theo

1. **Reranker dạng residual:** dùng `init_score` = logit của blend (hoặc huấn luyện trên phần dư) để mô hình chỉ học phần hiệu chỉnh, thay vì học lại toàn bộ thứ hạng.
2. **Tăng số positive bằng prefix huấn luyện** (chấm SASRec trên đúng prefix qua `inference_context`) thay vì chỉ một positive/user từ validation.
3. **Hard-negative mining**: lấy negative trong top-50 của blend thay vì toàn bộ top-600.
4. **Giới hạn phạm vi rerank** (ví dụ top-25 hoặc top-50) và học shrinkage λ trên dev để không bao giờ tệ hơn blend.
5. **SASRec (P2a):** thêm embedding rating/hành vi, tune `maxlen/dropout`, và so sánh BERT4Rec trước khi đụng tới reranker.
6. **Dữ liệu mới hơn (ML-32M)** nếu cần giảm giới hạn "phim cũ".

## 8. File thay đổi

Mới:

- `backend/app/recommender/hybrid/rerank_features.py`
- `scripts/build_rerank_dataset.py`
- `scripts/train_reranker.py`
- `scripts/segment_report.py`
- `tests/test_rerank_features.py`
- `backend/artifacts/hybrid/reranker.txt`, `reranker.json`
- `results/hybrid/rerank_dataset.npz`, `rerank_dataset.json`
- `results/hybrid/per_user_metrics.csv`, `segment_report.md`

Sửa:

- `backend/app/recommender/hybrid/three_tier.py`
- `scripts/run_hybrid_eval.py`
- `evaluation/hybrid_report.py`
- `backend/requirements.txt`
- `scripts/check_private_access.py`
- `results/hybrid/metrics.csv`, `report.md`, `run_config.json`, `run_manifest.json`

Lưu ý: `.venv/` là môi trường cục bộ, không commit.

## 9. Lệnh tái lập

```powershell
# môi trường
python -m venv .venv --system-site-packages
.\.venv\Scripts\python.exe -m pip install "starlette==0.36.3"

# test
.\.venv\Scripts\python.exe -m pytest -q

# P0
.\.venv\Scripts\python.exe scripts\build_rerank_dataset.py --top-n 600
.\.venv\Scripts\python.exe scripts\train_reranker.py
.\.venv\Scripts\python.exe scripts\run_hybrid_eval.py --skip-coldstart

# P1b
.\.venv\Scripts\python.exe scripts\segment_report.py
```

Ghi chú về thời gian chạy: `run_hybrid_eval.py` đánh giá 21 biến thể trên 3509 user; nếu không có `--skip-coldstart` thì còn chạy mô phỏng cold-start (huấn luyện lại mô hình theo từng độ dài lịch sử), nên lần chạy đầu vượt 40 phút và bị chuyển sang background. Các cảnh báo `torch.nn.transformer ... norm_first` lặp lại chỉ là thông báo của `TransformerEncoder` trong SASRec, không phải lỗi.
