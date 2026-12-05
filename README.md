# Hệ Gợi Ý Phim (Movie Recommender System) — IT4613

## Kiến trúc gợi ý (tóm tắt)

Hệ thống có hai lớp:

- **UI demo:** 20 phim có poster/trailer, dùng engine cũ cho trending/similar.
- **Hybrid ML-1M:** 500 phim ML-1M + 10 user demo, dùng cho `/for-you` sau khi import.

| Endpoint | Nguồn khi đã import ML-1M |
| :--- | :--- |
| `/api/recommendations/for-you` | Hybrid 4 module/3 tầng (LightGCN + SASRec + Content-Based + Knowledge-Based) |
| `/api/recommendations/trending` | Engine cũ, chỉ trả 20 phim demo |
| `/api/recommendations/similar/{id}` | Engine cũ cho phim demo; phim ML-1M trả rỗng |

- 20 phim demo giữ nguyên poster/trailer; 500 phim ML-1M đã có poster TMDB, trailer/duration vẫn để trống.
- Import ML-1M là thao tác offline một lần; artifact hybrid nằm trong `backend/artifacts/hybrid`.
- **`/for-you` ưu tiên phim 2000+:** một nửa số slot đầu (mặc định 5/10) lấy
  phim 2000+ xếp theo thể loại của gợi ý hybrid (rồi năm/rating), nửa còn lại
  là gợi ý hybrid. Phim đã rating bị loại. ML-1M phần lớn trước 2000 nên phần hybrid vẫn thiên phim cũ;
  muốn cá nhân hoá phim mới cần import thêm catalog mới.
- Nếu chưa import, `/for-you` tự fallback engine cũ; app vẫn chạy.

---

### 1. Khởi tạo Cơ sở dữ liệu SQLite
Mở terminal tại thư mục gốc dự án:
```bash
python database/seed_data.py
```

Nếu DB đã import ML-1M (`import_state` có marker), `seed_data.py` tự bỏ qua,
không ghi đè dữ liệu/rating đã import.

---

### 2. Precompute artifact từ MovieLens-32m (chạy 1 lần)
Đảm bảo thư mục `ml-32m/` (chứa `ratings.csv`, `movies.csv`) nằm ở gốc dự án, sau đó:
```bash
python -m backend.etl.build_artifacts --backfill-db
```
- Đọc `ml-32m/ratings.csv` theo chunk (~1-2 phút), sinh `backend/artifacts/`.
- `--backfill-db` ghi `vote_count`/`rating_avg` **thật** từ ML-32m vào `database/app.db`
  để UI hiển thị số liệu thật.
- **Thứ tự bắt buộc:** chạy bước 1 trước, rồi bước 2 (vì `seed_data.py` reset bảng movies).

---

### 3. Khởi chạy Backend (FastAPI)
Cài đặt thư viện (nếu chưa cài):
```bash
git clone https://github.com/ducanh2006/IT4613-recommender-system-2026.1.git
cd IT4613-recommender-system-2026.1
```

Cài đặt thư viện Python cho toàn bộ dự án:
```bash
pip install -r requirements.txt
```
- **Backend API**: http://127.0.0.1:8000

---

### 4. Khởi chạy Frontend (ReactJS)
Mở một cửa sổ terminal mới:
```bash
cd frontend
npm install
npm run dev
```

### 3.2. Bốn Interface / Contract quan trọng

Hệ thống phân định ranh giới rõ ràng thông qua 4 Hợp đồng (Contracts) giúp việc mở rộng thuật toán độc lập hoàn toàn với cơ sở dữ liệu:

| STT | Tên Hợp Đồng | File nguồn & Lớp chính | Vai trò & Quy định bắt buộc |
| :---: | :--- | :--- | :--- |
| **1** | **Data Contract** | [data.py](backend/app/recommender/contracts/data.py#L132-L165)<br>`Dataset`, `IdMap` | **Chuẩn hóa dữ liệu đầu vào:** Mọi nguồn dữ liệu (CSV MovieLens hay SQLite) đều phải đóng gói thành `Dataset` (gồm 4 cột `[user_id, item_id, rating, timestamp]`, bộ ánh xạ ID 2 chiều `IdMap`). Thuật toán không được tự ý đọc file hay query DB. |
| **2** | **Behavior Contract** | [behavior.py](backend/app/recommender/contracts/behavior.py#L26-L53)<br>`Recommender`, `RecommenderCapabilities` | **Cam kết năng lực thuật toán:** Bắt buộc có đủ 3 hàm: `fit(data)`, `recommend(request)`, `predict(user, item)` và thuộc tính `capabilities` để runner tự động biết cách kiểm thử. |
| **3** | **Request & Result** | [recommendation.py](backend/app/recommender/contracts/recommendation.py#L15-L65)<br>`RecommendationRequest`, `RecommendationResult` | **Giao thức hỏi - đáp dự đoán:** Chuẩn hóa đầu vào (`mode`, `user_id`, `top_k`, `exclude_item_ids`) và đầu ra (`RecommendationResult`). Object tự động validate: điểm giảm dần, rank liên tục từ 1..K, không vượt quá `top_k`. |
| **4** | **Online Contract** | [base.py](backend/app/recommender/base.py#L5-L11)<br>`BaseRecommender` | **Giao tiếp phục vụ Web:** Nhận kết nối `sqlite3.Connection`, trả về `List[Dict]` gồm đầy đủ thông tin phim (`id`, `title`, `poster_url`, `genres`) để FastAPI trả JSON cho React. |

### 3.3. Hướng dẫn mở rộng & Thêm thuật toán mới (Hỗ trợ cả AI và Non-AI)

Cơ chế thẻ căn cước **`capabilities: RecommenderCapabilities`** cho phép hệ thống vận hành linh hoạt với mọi dạng thuật toán:

| Loại thuật toán | Ví dụ điển hình | Khai báo `capabilities` | Quy tắc cài đặt trong code |
| :--- | :--- | :--- | :--- |
| **Không cần Train (Non-AI)** | Random, Most Popular, Global Mean | `requires_training=False`<br>`supports_rating_prediction=False` | • `fit()`: Chỉ cần lưu lại danh sách ID phim hoặc đếm tần suất đơn giản, return `self`.<br>• `predict()`: Ném lỗi `UnsupportedOperation`. Runner sẽ tự động bỏ qua đo RMSE/MAE. |
| **Cần Train / Học máy (AI / ML)** | FunkSVD, NCF, Item-KNN, User-KNN | `requires_training=True`<br>`supports_rating_prediction=True` | • `fit()`: Tối ưu ma trận / gradient descent qua các epoch.<br>• `predict()`: Tính điểm rating dự đoán $\hat{r}_{u,i}$. Runner sẽ đo đầy đủ RMSE, MAE. |

**Quy trình 3 bước thêm thuật toán mới:**
1. Tạo file trong `backend/app/recommender/models/my_model.py` kế thừa [BaseRecommender](backend/app/recommender/models/_base.py#L180).
2. Đăng ký model trong `evaluation/runner.py` để tham gia Benchmark so sánh tự động.
3. (Nếu muốn đưa lên Web) Viết 1 class Adapter kế thừa [recommender/base.py](backend/app/recommender/base.py) để ánh xạ ID phim ra thông tin poster từ SQLite.

---

### 5. Kiểm chứng tầng gợi ý (tùy chọn)
```bash
python scripts/check_recommenders.py
```
Kiểm tra artifact, popularity, tính cá nhân hóa, cold-start, determinism và fallback.

---

### 6. Tài khoản Demo có sẵn

Sau khi import ML-1M, DB có 10 user demo (mật khẩu chung `123456`):

| Username | ML-1M user | Ghi chú |
| :--- | :--- | :--- |
| `alice` | 4085 | Hành động / viễn tưởng |
| `bob` | 1926 | Hoạt hình / gia đình |
| `dave` | 195 | Khoa học viễn tưởng |
| `charlie` | — | Cold-start |
| `ml1m_4` | 4277 | Hành động / giật gân |
| `ml1m_5` | 1120 | Gia đình / hài |
| `ml1m_6` | 2909 | Hành động |
| `ml1m_7` | 1680 | Viễn tưởng / hành động |
| `ml1m_8` | 549 | Giật gân / tâm lý |
| `ml1m_9` | 4213 | Hành động |

Lưu ý: `ml1m_4` là **username**, không phải `users.id=4` (id 4 là `charlie`).

### 4.2. Bảng thuật toán trong Khung đánh giá (Track Offline Benchmark)

| Thuật toán | Phân loại | Đặc điểm & Ưu thế kỹ thuật |
| :--- | :--- | :--- |
| **FunkSVD** | AI / Matrix Factorization | Phân rã ma trận thưa thành các nhân tử ẩn (latent factors) bằng SGD, tối ưu dự đoán điểm rating (RMSE/MAE thấp). |
| **Item-KNN** | Collaborative Filtering | Tính độ tương đồng giữa các cặp phim dựa trên hành vi chấm điểm của toàn bộ người dùng. |
| **User-KNN** | Collaborative Filtering | Tìm nhóm người dùng có sở thích tương đồng (k-láng giềng) để đề xuất phim chéo cho nhau. |
| **Hybrid** | Mô hình Lai | Kết hợp có trọng số điểm số từ Content-Based và Collaborative Filtering nhằm tận dụng ưu điểm của cả hai. |
| **Most Popular / Random** | Baseline Đối chứng | Làm mốc chuẩn tối thiểu để so sánh và chứng minh tính hiệu quả của các mô hình AI/ML. |

---

## 7. Hybrid 4 module / 3 tầng (ML-1M)

Sau khi import, stack hybrid phục vụ `/for-you` trên app. Engine cũ vẫn là fallback
và vẫn phục vụ trending/similar.

```bash
# 1. Import catalog + 10 user demo (tự backup database/app.db)
.venv/bin/python -m database.import_ml1m_catalog \
  --db database/app.db --data-dir data/ml-1m \
  --movie-count 500 --mapped-users 9 --backup

# 2. Lấy poster còn thiếu (nếu cần)
.venv/bin/python scripts/fetch_posters.py

# 3. Chạy app
.venv/bin/uvicorn backend.app.main:app --reload
cd frontend && npm run dev
```

Muốn tạo lại artifact hybrid (offline, không cần cho app đã có artifact):

```bash
bash scripts/run_all.sh --clean --force
# hoặc
.venv/bin/python scripts/prepare_ml1m.py
.venv/bin/python scripts/tune_beta.py --min-tuned-users 100
.venv/bin/python scripts/run_hybrid_eval.py
```

Tầng 1 (cascade) lọc cứng bằng Knowledge-Based; Tầng 2 (switching) định tuyến
`n_train=0` sang KB, `1..4` sang Content-Based, `>=5` sang Tầng 3; Tầng 3 trộn
LightGCN + SASRec + Content-Based theo β tune trên validation. Benchmark và tune
chạy pool đầy đủ; dòng `hybrid_capped_2000` chỉ để đo giá của cap serving.

Artifact nằm ở `backend/artifacts/hybrid`: `.pt` + idmap JSON, `beta.json`,
`val_scores.npz`, `content_features.npz`, `config.json`, `run_manifest.json`.
Kết quả ở `results/hybrid`; lưới β ở `results/tuning/beta_grid.csv`.

Giới hạn đã biết:

- **Genome:** cần `ml-25m.zip` (262 MB). Nếu tải lỗi, maturity = NaN và mọi
  request đặt `max_maturity` trả rỗng (fail-closed); Phase 7 không thể
  `done-data`, chỉ `done-code` với `known_gap=genome_coverage`.
- **Cold-start:** ML-1M không có user 0–4 tương tác nên cohort được mô phỏng.
  SASRec chỉ cắt input sequence, không retrain; LightGCN refit trên reduced
  train. Bảng cold-start là mô tả, không phải so sánh công bằng tuyệt đối.
- **Cap:** 2000 chỉ dùng serving; benchmark/tune không cap.
- **Import ML-1M:** importer chỉ **thêm** phim, không xoá phim cũ; chạy lại với
  `--movie-count` nhỏ hơn không làm mất phim đã import. Muốn reset phải tự xoá
  hoặc dùng DB mới.
- **Rating mới:** `/rate` chỉ cập nhật DB và loại phim khỏi gợi ý; không cập nhật
  điểm CF/SASRec cho tới khi refit/retrain. Rating UI (`source='ui'`) được giữ
  khi import lại; rating `seed_demo`/`ml1m_import` có thể bị thay.
- **Fallback cũ:** với user mapped, engine cũ chỉ còn popularity/content trên 20
  phim demo vì lịch sử của họ nằm ở catalog ML-1M; fallback không cá nhân hoá mạnh.
- **Poster/trailer:** poster ML-1M được lấy từ TMDB public page bằng
  `scripts/fetch_posters.py` (500/500 phim đã có URL); trailer/duration vẫn
  chưa có. UI có fallback/guard nếu một URL ảnh lỗi.
- **Engine:** `RECSYS_ENGINE=auto` (mặc định, fallback cũ), `legacy` (luôn cũ),
  `ml1m` (strict, lỗi trả 503). Guest luôn dùng engine cũ.
- **Warm-up:** server warm-up hybrid trong background khi DB đã import; request
  đầu tiên vẫn có thể chậm vài giây do load artifact.
- **Verification:** `checks_hash` chỉ ràng buộc nhất quán giữa JSON và changelog;
  kết quả thật nằm trong thư mục gitignore, muốn audit độc lập phải chạy lại
  `scripts/verify_data.py`.
