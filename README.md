# CineVerse — Hệ gợi ý phim IT4613

Ứng dụng gợi ý phim theo phong cách Netflix, gồm **React (Vite)** + **FastAPI** +
**SQLite**, kết hợp engine demo và mô hình hybrid 4 module/3 tầng trên MovieLens-1M.

## Trạng thái hiện tại

Repo đã bao gồm dữ liệu và weight để chạy app ngay sau khi clone:

| Thành phần | Trạng thái |
| :--- | :--- |
| 20 phim demo | Có poster/trailer, dùng cho trending/similar |
| 500 phim ML-1M | Đã import, có poster TMDB |
| 10 tài khoản demo | 9 user mapped ML-1M + `charlie` cold-start |
| `database/app.db` | Đã có catalog + rating + user + poster |
| `data/processed/ml-1m/` | Đã có ratings/movies/users/features |
| `backend/artifacts/hybrid/` | Có LightGCN, SASRec, idmap, β, config, content features |
| Tổng số phim | **520** (20 demo + 500 ML-1M) |
| Phim từ 2000 trở lại | **37** |
| Poster | **520/520** có URL ảnh |
| Test | **173 passed** |

Không cần chạy `seed_data.py` hoặc import lại ML-1M để dùng app. Hai bước đó chỉ
cần khi muốn tạo lại DB từ đầu.

---

## 1. Kiến trúc

```text
React CineVerse (frontend/)
        │
        ▼
FastAPI (backend/app/api/)
        │
        ├── SQLite database/app.db
        │
        └── Recommender
              ├── demo engines: popularity / content / collaborative
              └── ML-1M hybrid
                    ├── LightGCN       (CF)
                    ├── SASRec         (sequential)
                    ├── Content-Based  (genome/thể loại)
                    ├── Knowledge-Based (vote/year/genre/maturity)
                    └── 3 tầng: cascade → switching → weighted
```

### 3 tầng gợi ý

- **Tier 1 — Cascade:** lọc cứng theo `RecommendationConstraints`, loại phim đã xem,
  cap candidate nếu cấu hình `max_candidates`.
- **Tier 2 — Switching:** `n_train = 0` → KB/popularity (cold), `1..4` → Content-Based,
  `>=5` → Tier 3.
- **Tier 3 — Weighted:** trộn LightGCN + SASRec + Content-Based theo β đã tune.
  β hiện tại: `cf=0.1, seq=0.8, cb=0.1`; validation nDCG@10 = `0.1918`.

Các contract chính nằm trong `backend/app/recommender/contracts/`:
`Dataset`, `IdMap`, `ItemFeatures`, `RecommendationRequest`, `RecommendationResult`,
`RecommendationConstraints`, `Recommender`.

---

## 2. Chạy app

Yêu cầu: Python 3.12+, Node.js/npm.

```bash
git clone https://github.com/ducanh2006/IT4613-recommender-system-2026.1.git
cd IT4613-recommender-system-2026.1

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
pip install pytest
```

### Backend

```bash
.venv/bin/uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

- API: <http://127.0.0.1:8000>
- Swagger: <http://127.0.0.1:8000/docs>

### Frontend

```bash
cd frontend
npm install
npm run dev
```

- UI: <http://127.0.0.1:5173>
- Frontend gọi API tại `http://127.0.0.1:8000` (xem `frontend/src/services/api.js`).

### Tài khoản demo

Mật khẩu chung: `123456`.

| Username | ML-1M user | Gu chính |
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

`ml1m_4` là **username**, không phải `users.id = 4` (id 4 là `charlie`).

---

## 3. API

| Method + path | Chức năng |
| :--- | :--- |
| `GET /api/recommendations/for-you?user_id=&top_k=` | Gợi ý cá nhân hoá; hybrid ML-1M nếu có, fallback engine cũ |
| `GET /api/recommendations/trending?top_k=` | Phim thịnh hành, chỉ 20 phim demo |
| `GET /api/recommendations/similar/{movie_id}?top_k=` | Phim tương tự; phim ML-1M trả rỗng |
| `GET /api/movies/banner` | Phim banner |
| `GET /api/movies/genres` | Danh sách thể loại |
| `GET /api/movies/by-genre/{genre_id}` | Tối đa 30 phim, demo đứng trước |
| `GET /api/movies/search?q=` | Tìm kiếm |
| `GET /api/movies/{movie_id}` | Chi tiết phim |
| `POST /api/interactions/rate` | Lưu rating |
| `GET /api/interactions/ratings?user_id=` | Lịch sử rating |
| `POST /api/interactions/watchlist/toggle` | Bật/tắt watchlist |
| `POST /api/auth/login`, `/api/auth/register` | Đăng nhập/đăng ký |
| `GET /api/users` | Danh sách user |

### Hành vi của `/for-you`

- **User đã đăng nhập, có ML-1M mapping:** dùng `ML1MAppService` + hybrid.
- **Phim 2000+ được ưu tiên:** nửa đầu danh sách (`(top_k+1)//2` slot đầu) là phim
  `release_year >= 2000`, xếp theo thể loại của gợi ý hybrid rồi năm/rating;
  nửa sau là hybrid ML-1M. Phim đã rating bị loại.
- **Guest:** luôn dùng engine demo cũ (demo-only).
- **Cold user** (`charlie`): KB/popularity của hybrid.
- **ML-1M mới chủ yếu trước 2000**, nên phần hybrid vẫn thiên phim cũ; ưu tiên
  2000+ lấy từ 37 phim hiện có trong DB.

### Chọn engine

```bash
RECSYS_ENGINE=auto   # mặc định: thử ML-1M, lỗi thì fallback demo
RECSYS_ENGINE=ml1m   # strict: lỗi/không import trả 503
RECSYS_ENGINE=legacy # luôn dùng engine demo cũ
```

---

## 4. Dữ liệu và weight trong repo

Đã commit:

- `database/app.db` — DB demo hoàn chỉnh.
- `data/processed/ml-1m/` — ratings/movies/users/features + manifest.
- `backend/artifacts/hybrid/lightgcn.pt`, `sasrec.pt`
- `backend/artifacts/hybrid/*_idmap.json`, `beta.json`, `config.json`,
  `content_features.npz`
- `backend/artifacts/demo_popularity.json`, `demo_similarity.npz`,
  `ml_mapping.json`, `selected_movies.json`
- Poster URL nằm trong `database/app.db` (TMDB image URLs)

Không commit:

| File/thư mục | Lý do |
| :--- | :--- |
| `backend/artifacts/hybrid/val_scores.npz` (~196 MB) | Cache tune, không cần serving; vượt giới hạn file GitHub |
| `data/ml-25m/` (~1.1 GB) | Raw genome; processed features đã có |
| `data/ml-1m/` raw (~24 MB) | Chỉ cần khi import/prepare lại từ đầu |
| `frontend/node_modules/`, `frontend/dist/` | Sinh tự động |
| Các folder bắt đầu bằng `.` | Không push theo yêu cầu |

Nếu cần tạo lại `val_scores.npz`:

```bash
.venv/bin/python scripts/tune_beta.py --reuse-artifacts --min-tuned-users 100
```

Nếu cần import lại catalog từ raw ML-1M (raw **không có trong repo**):

```bash
# 1. Tải raw ML-1M + genome ML-25M (script tự tải)
.venv/bin/python scripts/prepare_ml1m.py

# 2. Import catalog/user/rating
.venv/bin/python -m database.import_ml1m_catalog \
  --db database/app.db \
  --data-dir data/ml-1m \
  --movie-count 500 \
  --mapped-users 9 \
  --backup
```

`data/ml-25m/` (~1.1 GB) và `data/ml-1m/` raw (~24 MB) không được commit.

Importer chỉ **thêm**, không xoá phim cũ. Rating UI (`source='ui'`) được giữ khi
import lại; rating `seed_demo`/`ml1m_import` có thể bị thay.

### Poster

```bash
.venv/bin/python scripts/fetch_posters.py
```

Script lấy poster TMDB public page (qua Jina Reader), không cần API key; hiện
500/500 phim ML-1M đã có URL. Ảnh là URL remote, cần internet khi xem UI.

---

## 5. Kết quả offline

Nguồn: `results/hybrid/metrics.csv`, `results/hybrid/report.md`.

| Model | nDCG@10 | Recall@10 |
| :--- | ---: | ---: |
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

- Hybrid hơn SASRec: **+0.0108 nDCG@10**, CI `[0.0071, 0.0149]`.
- β tune trên validation: `cf=0.1, seq=0.8, cb=0.1`, val nDCG@10 `0.1918`,
  3545 user.
- Cap serving 2000 làm giảm khoảng `0.0081` nDCG so với full pool.
- Cold-start cohort: xem `results/hybrid/coldstart_cohorts.csv` và
  `results/hybrid/report.md`.

---

## 6. Chạy lại pipeline offline

Các lệnh dưới đây cần raw `data/ml-1m/` và genome `data/ml-25m/` (không có sẵn
trong repo; `prepare_ml1m.py` có thể tải lại):

```bash
# toàn bộ prepare → tune → eval
bash scripts/run_all.sh --clean --force

# hoặc từng bước
.venv/bin/python scripts/prepare_ml1m.py
.venv/bin/python scripts/tune_beta.py --min-tuned-users 100
.venv/bin/python scripts/run_hybrid_eval.py
```

Scripts chính:

- `scripts/prepare_ml1m.py` — raw ML-1M + genome → processed.
- `scripts/tune_beta.py` — cache `val_scores`, lưới β, artifact cuối.
- `scripts/run_hybrid_eval.py` — benchmark, ablation, cold-start, report.
- `scripts/coldstart.py` — cohort cold-start độc lập.
- `scripts/fetch_posters.py` — điền poster TMDB.
- `scripts/verify_data.py` / `scripts/verify_phase.py` — verification.

Artifact serving nằm ở `backend/artifacts/hybrid`; report ở `results/hybrid`.
`val_scores.npz` không có trong repo nên `verify_data`/`check_data_phase3` đầy đủ
cần tạo lại cache bằng `tune_beta.py` trước.

---

## 7. Kiểm thử

```bash
.venv/bin/python -m pytest -q
# 173 passed

.venv/bin/python -m compileall -q backend database scripts tests
cd frontend && npm run build
```

Tài liệu:

- [Spec hybrid](docs/superpowers/specs/2026-11-27-hybrid-4module-3tier-design.md)
- [Kế hoạch triển khai](docs/superpowers/plans/2026-12-04-hybrid-fix-plan.md)
- [Verification](docs/superpowers/verification/README.md)
- [Changelog](CHANGELOG.md)

---

## 8. Cấu trúc repo

```text
backend/
  app/
    api/                 FastAPI routers
    recommender/
      contracts/         Dataset, IdMap, request/result
      hybrid/            cascade, switching, weighted, three_tier
      models/            LightGCN, SASRec, content, knowledge
      ml1m_app_service.py
      hybrid_service.py
  artifacts/             demo + hybrid artifact
database/
  app.db                 DB demo đã import
  database.sql
  import_ml1m_catalog.py
data/processed/ml-1m/    processed data đã commit
frontend/                React CineVerse
results/hybrid/          metrics/report/coldstart
scripts/                 prepare, tune, eval, poster, verify
tests/                   173 tests
docs/superpowers/        spec, plan, verification
```

---

## 9. Giới hạn đã biết

- **ML-1M kết thúc khoảng năm 2000**; hybrid chủ yếu gợi ý phim cũ. Ưu tiên 2000+
  chỉ lấy từ catalog hiện có (37 phim), chưa có embedding cho phim mới.
- **Rating mới** chỉ cập nhật DB và loại phim khỏi danh sách gợi ý; không cập nhật
  điểm CF/SASRec cho tới khi refit/retrain.
- **Poster** là URL TMDB remote; không có trailer/duration cho phim ML-1M.
- **Cold-start** `charlie` dùng KB/popularity, không có lịch sử cá nhân.
- **`val_scores.npz` không được push**; app serving không cần, nhưng verification
  đầy đủ cần tạo lại.
- **Frontend gọi API cố định** `http://127.0.0.1:8000`; đổi host phải sửa
  `frontend/src/services/api.js` hoặc dùng proxy.
