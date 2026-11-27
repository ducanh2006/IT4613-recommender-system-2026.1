# Hệ gợi ý lai 4 module / 3 tầng trên MovieLens-1M — Thiết kế

> Trạng thái: chờ duyệt. Ngày: 2026-11-27. Người viết: lead (agent), đối chiếu với repo
> `IT4613-recommender-system-2026.1` @ `5688e68`.
> Đây là spec/design; kế hoạch thi công nằm ở `docs/superpowers/plans/`.

## 1. Ý định và lý do

Đồ án IT4613 hiện là một demo gợi ý phim (FastAPI + React, dữ liệu MovieLens-32m) với
ba endpoint: thịnh hành, cá nhân hoá, phim tương tự. Phần "thuật toán" trong demo
là item-based CF + popularity, chưa có mô hình học sâu và chưa có đánh giá offline
định lượng đủ chặt.

Mục tiêu lần này: xây một **hệ gợi ý lai 4 module trên MovieLens-1M**, trong đó bốn
module độc lập (LightGCN, SASRec, Content-Based, Knowledge-Based) được lai thành
**3 tầng** (Cascade → Switching → Weighted), có **đánh giá offline** trên split
chuẩn và **tinh chỉnh trọng số β bằng grid search trên validation theo nDCG@10**.
Sản phẩm bàn giao: code chạy được + báo cáo số liệu (nDCG@10/Recall@10 trên test,
ablation từng module, bảng lưới β, phân tích cold-start).

Vì sao bốn module này: hai module học hành vi (CF và sequential) bắt được tín hiệu
tương tác; hai module dựa nội dung (content, knowledge) bù chỗ tín hiệu tương tác
thiếu, và là thứ duy nhất trả lời được user mới hoặc ràng buộc cứng (năm, thể loại,
độ "người lớn").

## 2. Hiện trạng repo (đã đọc, tái dùng, không viết lại)

| Có sẵn | Nội dung | Dùng thế nào |
|---|---|---|
| `backend/app/recommender/contracts/` | `Recommender` protocol, `RecommendationRequest` (có `top_k`, `exclude_item_ids`, `candidate_item_ids`), `RecommendationResult` (rank liên tục, sort giảm dần), `Dataset`, `IdMap`, `ItemFeatures`, `DatasetSplit` | Mọi module mới implement cùng protocol, nhờ đó benchmark/API dùng chung |
| `backend/app/recommender/models/_base.py` | `BaseRecommender.fit`, `resolve_candidate_items` (tôn trọng `candidate_item_ids` + `exclude_item_ids`), `min_max_normalize`, `rank_scores`, `build_result`, `item_popularity_scores` (IMDB WR) | Tầng 1 chỉ cần truyền `candidate_item_ids`; Tầng 3 dùng `min_max_normalize` + `rank_scores` |
| `evaluation/splits.py` | `build_split(dataset, protocol, min_user_ratings, ...)`, `temporal_split`, `leave_one_out_split` | LOO là split chính, temporal là kiểm tra robustness |
| `evaluation/metrics.py` | `evaluate_ranking(model, test, train, k, relevance_threshold=4.0, candidate_item_ids=None, negative_samples=None)`; `ndcg_at_k`, `recall_at_k`, `mrr_at_k` | Chấm test; `evaluate_ranking` đo cả latency từng user |
| `evaluation/stats.py` | `bootstrap_ci`, `paired_bootstrap_delta`, `wilcoxon_p`, `holm_bonferroni` | So sánh hybrid vs từng module, hiệu chỉnh đa so sánh |
| `backend/app/recommender/models/` | `content_based` (profile genre + cosine), `item_knn`, `user_knn`, `funk_svd`, `popularity`, `hybrid` (3 module tuyến tính, trọng số cứng) | `content_based` là baseline để so; `hybrid` cũ **không** thay cho hybrid 3 tầng |
| `evaluation/runner.py` | `build_model(name, seed)`, `run_benchmark(...)`, `build_report(...)` | Đăng ký tên model mới vào `model_factories` |
| `.venv` | có `torch 2.6.0`, pandas, numpy, sklearn | Train LightGCN/SASRec bằng torch, không thêm framework |

Phát hiện quan trọng (ảnh hưởng thiết kế):

1. **Repo đang có hai stack song song.** `backend/app/recommender/{popularity,content_based,collaborative}.py`
   là engine demo cho API (nhận `sqlite3.Connection`, trả JSON cho 20 phim có poster);
   còn `backend/app/recommender/{contracts,models,loaders}` + `evaluation/` là stack
   benchmark offline. Hệ mới thuộc stack benchmark; phần nối vào API là seam mỏng
   (mục 14), không viết lại engine demo.
2. **Không có ML-1M trong máy.** Chỉ có `data/ml-32m` (927 MB) và `data/ml-100k`.
   ML-1M là `ratings.dat / movies.dat / users.dat`, separator `::`, encoding latin-1.
3. **ML-1M không có genome-tags.** Genome chỉ có ở ml-20m / ml-25m / ml-latest.
4. **ML-1M không có cold user thật.** Mỗi user có ≥ 20 rating; `min_user_ratings`
   của split là 5. Nên Tầng 2 **không thể** đo bằng dữ liệu gốc — phải mô phỏng
   (mục 9.2).
5. `.gitignore` đang bỏ qua `docs/`; spec này cần được commit nên ngoại lệ
   `docs/superpowers/` được thêm vào `.gitignore` (thay đổi 3 dòng, không ảnh hưởng gì khác).

## 3. Mục tiêu / Ngoài phạm vi / Phản mục tiêu

**Mục tiêu**
- Bốn module độc lập, mỗi module có `fit`/`recommend` theo contract, chấm được riêng lẻ.
- Ba tầng lai chạy được end-to-end trên ML-1M, mỗi tầng có test riêng và test tích hợp.
- β tối ưu theo nDCG@10 trên validation, lưu artifact, test chấm đúng một lần.
- Báo cáo: bảng so sánh 4 module + hybrid + baseline, ablation bỏ từng module,
  lưới β, hành vi theo cohort cold-start, CI bootstrap và paired test.

**Ngoài phạm vi (v1)**
- Không đổi UI React, không đổi 20 phim demo, không đổi database SQLite.
- Không gọi TMDB API; không dùng certification tuổi thật (xem 8.4 — dùng proxy từ genome).
- Không huấn luyện trên ML-32m; ML-32m chỉ còn cho demo cũ.
- Không phục vụ realtime/online learning; không có feature store.

**Phản mục tiêu (kể cả chạy được vẫn tính là thất bại)**
- Hybrid thua module tốt nhất một cách có ý nghĩa thống kê trên test.
- Test bị dùng để chọn β hoặc chọn siêu tham số (rò rỉ).
- β được chọn trên tập con thuận lợi (chỉ user "ấm") rồi báo cáo như toàn cục.
- KB lọc mất item mà không nói rõ item nào bị loại vì ràng buộc nào.

## 4. Ràng buộc kỹ thuật

- Python 3.12 trong `.venv`; thêm torch vào `backend/requirements.txt`
  (`torch>=2.2`) nhưng **không import torch ở đường load API** — chỉ trainer và
  module model dùng; `backend/app/main.py` không được chậm đi.
- ML-1M + 2 file genome của ml-25m tải về `data/` (đã gitignore). Không commit dữ liệu.
- Mọi bước ngẫu nhiên có `seed=42`; kết quả phải tái lập trong sai số ±0.002 nDCG.
- Thời gian: toàn bộ train + tune + eval trên CPU ≤ 60 phút cho một lần chạy đầy đủ.
- Số liệu trong báo cáo chỉ được sinh từ script, không copy tay.

## 5. Các phương án đã cân nhắc

| | Phương án | Được | Mất | Kết luận |
|---|---|---|---|---|
| **A** | Thêm vào `backend/app/recommender/` (models mới + package `hybrid/`), train nặng ở `scripts/`, API chỉ load artifact | Dùng lại contract/split/metrics/runner; nối API sau này; không lặp interface | Phải giữ torch ngoài đường load API | **Chọn** |
| B | Package riêng `recsys/` + adapter về `Recommender` | Tách nghiên cứu/serving, dễ train GPU | Hai nơi định nghĩa pipeline, phải test đồng bộ, trùng lặp eval | Loại: repo nhỏ, chi phí đồng bộ > lợi ích |
| C | Script + notebook độc lập, bỏ contract | Nhanh nhất để có báo cáo | Mất toàn bộ harness sẵn có, không demo end-to-end được | Loại |

Người dùng đã chọn **A**. Metadata: phương án **(ii)** — mượn `tag-genome` của
ml-25m, map theo `movieId`; không gọi TMDB.

## 6. Kiến trúc tổng thể

```
                    data/ml-1m (ratings.dat, movies.dat, users.dat)
                    data/ml-25m/genome-tags.csv + genome-scores.csv
                                   │
                    scripts/prepare_ml1m.py  (parse ::, chuẩn hoá, join genome)
                                   │
              data/processed/ml-1m/{ratings.csv, movies.csv, users.csv,
                                    item_features.npz, feature_names.json}
                                   │
        ┌──────────────────────────┴───────────────────────────┐
        │              MovieLens1MLoader.load() → Dataset       │
        │   ratings · id_map · ItemFeatures · metadata (year,    │
        │   genres, maturity, WR, user demographics)             │
        └──────────────────────────┬───────────────────────────┘
                                   │  build_split(protocol="leave_one_out")
                    ┌──────────────┼──────────────┐
                 train          validation        test
                    │              │               │
   ┌────────────────┴───┐  ┌───────┴────────┐      │
   │ L3 LightGCN (CF)   │  │ tune_beta.py   │      │
   │ L6 SASRec (Seq)    │  │ grid 66 bộ β   │      │
   │ L4 Content-Based   │  │ theo nDCG@10   │      │
   │ L  Knowledge-Based │──┘                │      │
   └────────┬───────────┘                   │      │
            │  artifacts (embedding, β.json)      │
            ▼                                    ▼
   ┌────────────────────────────────────────────────────────┐
   │ HybridRecommender "hybrid_3tier"  (recommend đúng contract)│
   │  Tầng 1 CASCADE : KB lọc cứng (đã xem, năm, thể loại,     │
   │                   maturity, min vote) → candidate_item_ids │
   │  Tầng 2 SWITCHING: n_train(u) = 0 → KB+popularity          │
   │                    1..4 → Content-Based                    │
   │                    ≥5  → Tầng 3                            │
   │  Tầng 3 WEIGHTED : β1·ŝ_cf + β2·ŝ_seq + β3·ŝ_cb           │
   │                   (Min-Max theo user trên tập ứng viên)     │
   └────────────────────────────┬───────────────────────────┘
                                ▼
             evaluate_ranking(...) trên test + report markdown
```

## 7. Tầng dữ liệu

### 7.1 Tải và chuẩn hoá ML-1M

- Tải `ml-1m.zip` từ `https://files.grouplens.org/datasets/movielens/ml-1m.zip`,
  giải nén vào `data/ml-1m/`, kiểm tra MD5 nếu có (ghi MD5 vào
  `data/processed/ml-1m/manifest.json`).
- `ratings.dat` → `ratings.csv` cột `user_id,item_id,rating,timestamp`
  (đúng `RATING_COLUMNS`), sort theo `(timestamp, user_id, item_id)`.
- `movies.dat` → `movies.csv`: `item_id,title,year,genres` với `genres` là chuỗi
  `|`-separated. Năm parse từ `title` bằng regex `\((\d{4})\)\s*$`; nếu không có
  thì `year = NaN` và item đó chỉ bị loại khi user đặt ràng buộc năm.
- `users.dat` → `users.csv`: `user_id,gender,age,occupation,zip`. Đây là metadata
  người dùng (dùng cho phân tích cohort và cho gợi ý nhóm tuổi ở KB), **không**
  phải nhãn độ tuổi của phim.
- Giữ nguyên `item_id` gốc của ML-1M (1..3952) làm khoá ngoài; map nội bộ qua `IdMap`.

### 7.2 Genome từ ml-25m và độ phủ

- Chỉ tải 2 file `genome-tags.csv` (1.128 dòng: `tagId,tag`) và
  `genome-scores.csv` (`movieId,tagId,relevance` ∈ [0,1]) vào `data/ml-25m/`.
- Lọc `genome-scores` theo `movieId ∈ ML-1M.item_id`; **đo độ phủ** và ghi
  `data/processed/ml-1m/genome_coverage.json` gồm: số item ML-1M, số item có genome,
  tỉ lệ phủ, số rating bị ảnh hưởng, 20 item thiếu genome phổ biến nhất.
- Nếu độ phủ < 60%: vẫn chạy, nhưng CB/KB chỉ dùng genome cho item phủ được
  (hàng vector genome = 0 với item thiếu) và báo cáo phải nêu rõ tỉ lệ. Không
  bịa genome, không fallback sang TMDB.
- Pivot bảng relevance thành ma trận `n_items × 1128` float32 thưa → lưu dense
  trong `item_features.npz` (3706×1128×4B ≈ 16.7 MB, chấp nhận được).

### 7.3 Đặc trưng nội dung cho Content-Based (TF-IDF)

Yêu cầu của người dùng: "TF-IDF / Embedding + Cosine". Cài đặt:

- "Văn bản" của một phim = 18 nhãn thể loại (one-hot) **cộng** 1.128 tag genome
  như các "term" có trọng số `relevance`. Đây là TF-IDF trên tag: TF = relevance
  của genome (hoặc 1 với thể loại), IDF = `log((1+N)/(1+df)) + 1` với
  `df` = số phim có term đó (thể loại: đếm theo one-hot; tag: relevance > 0.1).
- Ma trận `X` (n_items × 1146), mỗi cột nhân IDF, mỗi hàng L2-normalize.
  Cosine similarity = tích vô hướng. Không cần sklearn `TfidfVectorizer` vì đầu
  vào đã là số; công thức viết tay 15 dòng, kiểm được bằng test.
- Ablation "embedding": `sklearn.decomposition.TruncatedSVD(n_components=128,
  random_state=42)` trên `X`, rồi L2-normalize; bật bằng `--content-features lsa`.
  Mặc định là `tfidf`.
- Lưu `item_features.npz` (`matrix`, `feature_names`) + `feature_names.json`;
  loader đọc thẳng vào `ItemFeatures`.

### 7.4 Metadata phụ cho Knowledge-Based

Lưu trong `movies.csv`: `item_id,title,year,genres,maturity,avg_rating,vote_count`.
- `avg_rating`, `vote_count`: tính **chỉ trên train** của split, không dùng toàn bộ
  ratings (tránh rò rỉ test vào KB utility).
- `maturity ∈ [0,1]`: proxy "độ người lớn" từ genome, vì ML-1M không có
  certification. Định nghĩa: trung bình relevance của các tag thuộc nhóm
  `MATURE_TAGS = {violence, sex, nudity, drugs, gore, murder, rape, alcohol,
  profanity, blood}` (so khớp không phân biệt hoa thường, đã thấy trong 1.128 tag;
  nếu tag vắng mặt thì bỏ khỏi trung bình), sau đó Min-Max toàn catalog.
  Item không có genome → `maturity = NaN` và bị loại **chỉ khi** user đặt
  `max_maturity`. Đây là proxy, phải ghi rõ trong báo cáo; TMDB certification là
  việc của phiên bản sau.

## 8. Bốn module

Chung: tất cả là `BaseRecommender`, `fit(data, validation=None) -> self`,
`capabilities = make_capabilities(...)`, artifact lưu dưới
`backend/artifacts/hybrid/<tên>/` (gitignore).

### 8.1 LightGCN (CF)

- Đầu vào: tương tác train với `rating >= 4.0` coi là cạnh (implicit).
- Đồ thị lưỡng phân user–item, chuẩn hoá `D^-1/2 A D^-1/2` (scipy sparse → torch sparse).
- Siêu tham số mặc định: `dim=64`, `n_layers=3`, `lr=1e-3`, `reg=1e-4`,
  `batch=4096`, `epochs=30`, BPR loss lấy mẫu âm 1:1.
- Điểm: `e_u = mean(e_u^(0..L))`, `e_i` tương tự, `s_cf = e_u · e_i`.
- User không có cạnh trong train (0 interaction) ⇒ không có embedding học được;
  module vẫn `recommend` được nhưng trả điểm 0 và `fallback_used=True` (Tầng 2 sẽ
  chặn trước, đây chỉ là lưới an toàn).
- `fit` nạp artifact nếu có (`artifact_path`), nếu không thì train (test dùng
  `epochs=1`, dữ liệu tổng hợp nhỏ).

### 8.2 SASRec (Sequential)

- Chuỗi theo `timestamp` trong train; `maxlen=50`; item padding = 0; item index
  1..N (N = số item train).
- Kiến trúc: embedding 64 + positional 64, 2 khối transformer (2 head, FFN 128,
  dropout 0.2, layer norm trước), dự đoán vị trí kế tiếp bằng cross-entropy trên
  toàn bộ N item (N ≈ 3.7k, đủ nhỏ, không cần sampled softmax).
- Train: Adam 1e-3, batch 256, 30 epoch, early-stop theo validation nDCG@10 (patience 5).
- Điểm cho user = logit của vị trí cuối cùng, chỉ lấy trên tập ứng viên.
- User có 0 item trong train ⇒ không có chuỗi ⇒ module trả điểm 0 (Tầng 2 chặn).
- Artifact: `sasrec.pt` + `id_map.json` (user/item → index) + `config.json`.

### 8.3 Content-Based

Tái dùng `models/content_based.py` (profile = tổng vector item đã rate, trọng số
`max(rating-3, 0.1)`, chuẩn hoá L2, cosine với item) nhưng **đổi nguồn đặc trưng**:
`Dataset.item_features` do loader dựng từ TF-IDF ở 7.3. Không sửa thuật toán, chỉ
đảm bảo loader cấp đúng `ItemFeatures`. Thêm biến thể `lsa` như ablation (cấu
hình, không phải class mới).

### 8.4 Knowledge-Based

Hai phần tách bạch:

**(a) Bộ lọc ràng buộc cứng** — hàm thuần:

```python
def apply_constraints(
    candidate_ids: Iterable[Hashable],
    *,
    constraints: RecommendationConstraints | None,
    item_meta: ItemMetadataTable,
    seen_items: frozenset[Hashable] = frozenset(),
) -> tuple[tuple[Hashable, ...], dict[str, int]]
```

`RecommendationConstraints` (mới, `contracts/constraints.py`):

```python
@dataclass(frozen=True)
class RecommendationConstraints:
    year_min: int | None = None
    year_max: int | None = None
    genres_include: frozenset[str] = frozenset()   # AND
    genres_exclude: frozenset[str] = frozenset()
    max_maturity: float | None = None              # 0..1
    min_vote_count: int = 0
    exclude_seen: bool = True
```

`apply_constraints` trả `(ids_còn_lại, rejection_counts)` với
`rejection_counts` liệt kê số item bị loại theo từng lý do
(`seen`, `year`, `genre_include`, `genre_exclude`, `maturity`, `vote_count`,
`unknown_item`). Thứ tự áp dụng: `seen` → `year` → `genre_include` →
`genre_exclude` → `maturity` → `vote_count`. Deterministic: giữ nguyên thứ tự
đầu vào.

**(b) Utility ranking** — `KnowledgeBasedRecommender`:

```
s_kb(u,i) = w_wr·WR̂(i) + w_genre·aff(u,i) + w_rec·recency(i)
```

- `WR̂`: IMDB weighted rating trên **train** (`item_popularity_scores` có sẵn), Min-Max.
- `aff`: cosine giữa profile thể loại của user (từ train, rating ≥ 4) và one-hot
  thể loại của item; 0 nếu user cold.
- `recency = 1 - (year_ref - year(i)) / (year_ref - year_min)`, `year_ref = 2000`
  (năm cuối ML-1M) — cao với phim mới hơn trong catalog.
- Trọng số mặc định `0.5 / 0.3 / 0.2`; nếu `aff` không xác định (cold) thì
  chuẩn hoá lại trên hai thành phần còn lại để điểm vẫn nằm trong [0,1].

## 9. Ba tầng lai

Tất cả nằm trong `backend/app/recommender/hybrid/`, lớp ngoài cùng
`HybridRecommender` (name `"hybrid_3tier"`, version `"1.0.0"`), implement đúng
`Recommender`.

### 9.1 Tầng 1 — Cascade với Knowledge-Based

Với mỗi `request`:

1. Tập cơ sở = `request.candidate_item_ids` nếu có, ngược lại toàn catalog đã biết.
2. `apply_constraints(...)` → ứng viên hợp lệ + `rejection_counts`.
3. Nếu số ứng viên > `max_candidates = 2000`: pre-rank bằng utility KB (rẻ) và giữ
   2000 item đầu. Lý do: chặn chi phí tầng 3, và 2000 phủ > 99% item mà một user
   thực tế có thể được gợi ý. Cấu hình được, ghi vào artifact config.
4. Nếu ứng viên rỗng sau lọc: trả rỗng, `reason="cascade:empty_after_constraints"`,
   **không** tự nới ràng buộc của user.

Tầng 1 không tự trả kết quả; nó chỉ chuyển danh sách đã lọc xuống. Nhờ
`candidate_item_ids` mà cả bốn module sau đều chấm đúng tập này mà không phải sửa.

### 9.2 Tầng 2 — Switching cho cold-start

`n_train(u)` = số item của u trong **train** của split (không đếm validation/test).

| `n_train(u)` | Đường đi | Điểm |
|---|---|---|
| 0 | `cold_kb` | KB utility + popularity trong tập đã lọc (0.6·WR̂ + 0.4·popularity), không có phần cá nhân hoá |
| 1–4 | `sparse_cb` | Content-Based thuần trên tập đã lọc |
| ≥ 5 | `full` | Tầng 3 |

Ngưỡng τ = 5 cố định trong v1 (cấu hình `cold_start_threshold`), có test biên
tại 4/5. Lý do 1–4 dùng CB chứ không dùng KB: user đã có ≥1 tín hiệu sở thích, CB
tận dụng được nó; KB không có phần cá nhân hoá nào. Lý do user 0 tương tác
không dùng CB: profile rỗng ⇒ cosine vô nghĩa.

**Phát hiện đã nêu ở mục 2.4:** ML-1M không có user 0–4 tương tác. Vì vậy đánh giá
Tầng 2 phải **mô phỏng**: chọn ngẫu nhiên 3 cohort độc lập (seed 42), mỗi cohort
gồm 300 user; với mỗi user, cắt lịch sử train còn đúng `k ∈ {0,1,3,4}` tương tác
gần nhất; giữ nguyên item test; đo nDCG@10/Hit@10 của từng root (KB, CB,
popularity, và cả LightGCN/SASRec để chứng minh chúng hỏng khi cold). Kết quả
báo cáo theo cohort và theo k. Router accuracy = tỉ lệ user được xếp đúng nhánh
nếu suy ra nhánh từ dữ liệu mô phỏng.

### 9.3 Tầng 3 — Weighted (L3 + L6 + L4)

Trên cùng tập ứng viên đã lọc ở Tầng 1:

```
s(u,i) = β1·ŝ_cf(u,i) + β2·ŝ_seq(u,i) + β3·ŝ_cb(u,i)
```

- Chuẩn hoá **theo từng user trên toàn bộ tập ứng viên** (`min_max_normalize`).
  Nếu user có mọi điểm bằng nhau (phương sai 0) → Min-Max trả 1.0 cho mọi item;
  hành vi này giữ nguyên (không đổi sang Z-score) vì đã có test của repo, và
  trọng số β không bị ảnh hưởng bởi hằng số cộng.
- Module không khả dụng (ví dụ SASRec với user không có chuỗi) → bỏ khỏi tổ hợp và
  **chuẩn hoá lại β trên các module còn lại**; ghi vào `reason`.
- Điểm cuối làm tròn 6 chữ số để sort ổn định; `reason` = `"tier3:beta=0.5/0.3/0.2"`,
  hoặc `"tier2:sparse_cb"`, `"tier2:cold_kb"` cho hai nhánh kia.

## 10. Tinh chỉnh β bằng grid search

- Lưới: β1, β2, β3 ∈ {0, 0.1, …, 1}, β1+β2+β3 = 1 → 66 bộ (kể cả các bộ suy biến
  một module, dùng làm ablation).
- Dữ liệu: **validation** của split LOO (`t[-2]`), relevance ≥ 4, top-10.
- Cách chạy cho nhanh: `scripts/tune_beta.py` fit 3 module trên train, rồi tính
  một lần ba ma trận điểm cho mọi user validation × toàn catalog ứng viên
  (6040×3706 float32 ≈ 90 MB), chuẩn hoá per-user, lưu cache
  `backend/artifacts/hybrid/val_scores.npz`. Grid search sau đó chỉ là cộng vector
  + `argpartition` trong numpy, không gọi lại model 66 lần.
- Tie-break: nDCG@10 giảm dần → β1 lớn hơn → β2 lớn hơn → β3 lớn hơn
  (ưu tiên tín hiệu học được, ổn định giữa các lần chạy).
- Lưu `backend/artifacts/hybrid/beta.json`:
  `{"beta_cf":…, "beta_seq":…, "beta_cb":…, "val_ndcg@10":…, "split":"leave_one_out",
    "k":10, "relevance_threshold":4.0, "seed":42, "created":"<ISO>"}`.
- `results/tuning/beta_grid.csv`: đủ 66 dòng (β1,β2,β3,val_ndcg@10,val_recall@10,
  val_hit@10) để vẽ heatmap trong báo cáo.
- Test **chỉ** chấm bộ β đã chọn, một lần, bởi `scripts/run_hybrid_eval.py`.
  Không có vòng lặp nào chạm test.

## 11. Giao diện code (chốt để plan bám theo)

```
backend/app/recommender/contracts/constraints.py
    RecommendationConstraints (dataclass, như 8.4)

backend/app/recommender/loaders/ml1m.py
    class MovieLens1MLoader:
        name = "ml-1m"
        def __init__(self, path: Path, processed_dir: Path) -> None
        def load(self) -> Dataset      # ratings + IdMap + ItemFeatures + metadata

backend/app/recommender/features/tag_genome.py
    MATURE_TAGS: frozenset[str]
    def load_genome(scores_path: Path, tags_path: Path) -> GenomeTable
    def maturity_scores(genome: GenomeTable, item_ids: Sequence[int]) -> dict[int, float]
    def tfidf_features(movies: pd.DataFrame, genome: GenomeTable) -> ItemFeatures

backend/app/recommender/models/lightgcn.py
    class LightGCNRecommender(BaseRecommender):
        name = "lightgcn"; version = "1.0.0"
        def __init__(self, dim: int = 64, layers: int = 3, epochs: int = 30,
                     seed: int = 42, artifact_path: Path | None = None) -> None

backend/app/recommender/models/sasrec.py
    class SASRecRecommender(BaseRecommender):
        name = "sasrec"; version = "1.0.0"
        def __init__(self, maxlen: int = 50, hidden: int = 64, heads: int = 2,
                     blocks: int = 2, epochs: int = 30, seed: int = 42,
                     artifact_path: Path | None = None) -> None

backend/app/recommender/models/knowledge_based.py
    class KnowledgeBasedRecommender(BaseRecommender):
        name = "knowledge_based"; version = "1.0.0"
        def __init__(self, weights: tuple[float, float, float] = (0.5, 0.3, 0.2)) -> None
        def recommend_with_constraints(self, request) -> RecommendationResult

backend/app/recommender/hybrid/cascade.py
    def cascade_candidates(request, *, constraints, item_meta, seen_items,
                           max_candidates=2000) -> tuple[tuple[Hashable,...], dict[str,int]]
backend/app/recommender/hybrid/switching.py
    COLD_THRESHOLD = 5
    def select_path(n_train: int, threshold: int = COLD_THRESHOLD) -> str  # "cold_kb"|"sparse_cb"|"full"
backend/app/recommender/hybrid/weighted.py
    def combine(scores: Mapping[str, np.ndarray], beta: Mapping[str, float]) -> np.ndarray
backend/app/recommender/hybrid/three_tier.py
    class HybridRecommender(BaseRecommender):
        name = "hybrid_3tier"; version = "1.0.0"
        def __init__(self, beta: tuple[float,float,float] | None = None,
                     threshold: int = 5, max_candidates: int = 2000,
                     seed: int = 42, artifacts_dir: Path | None = None) -> None
```

`RecommendationRequest` **không bị sửa**. Ràng buộc truyền qua kênh riêng của
`HybridRecommender` (constructor/`set_constraints`), để contract cũ và 8 model cũ
không bị ảnh hưởng. Hệ quả: `evaluate_ranking` (vốn dựng `RecommendationRequest`
thuần) chấm hybrid với ràng buộc rỗng — đúng ý đồ, vì benchmark chấm chất lượng
gợi ý chứ không chấm bộ lọc; bộ lọc được test riêng và đo riêng ở 12.4.

Đăng ký benchmark (`evaluation/runner.py::model_factories`): thêm
`"lightgcn"`, `"sasrec"`, `"knowledge_based"`, `"hybrid_3tier"` (factory đọc
artifact, không train lại).

## 12. Đánh giá và thực nghiệm

### 12.1 Split và thước đo
- Chính: `build_split(dataset, protocol="leave_one_out", min_user_ratings=5,
  min_item_ratings=5, seed=42)`. Validation = `t[-2]`, test = `t[-1]`.
- Phụ (robustness): `protocol="temporal"` mặc định 80/10/10.
- `evaluate_ranking(model, test=split.test, train=split.train, k=10,
  relevance_threshold=4.0, negative_samples=None)` → full ranking trên toàn catalog.
- Thước đo chính: `ndcg_at_k`; phụ: `recall_at_k`, `hit_rate_at_k`, `mrr_at_k`,
  coverage, novelty, latency (đã có trong `EvaluationResult`).

### 12.2 Bảng bắt buộc trong báo cáo
1. Từng module riêng: `popularity`, `item_knn` (baseline cũ), `content_based`,
   `knowledge_based`, `lightgcn`, `sasrec`.
2. Hybrid 3 tầng với β tối ưu; hybrid với β đều (1/3,1/3,1/3) để thấy lợi ích của tune.
3. Ablation: β bỏ từng module (β1=0 / β2=0 / β3=0) trên **test** — chỉ đọc, không chọn.
4. `paired_bootstrap_delta` (1000 mẫu) hybrid vs module mạnh nhất, kèm
   `holm_bonferroni` cho nhóm so sánh.
5. Heatmap/số liệu lưới β trên validation.

### 12.3 Chia cohort
- Toàn bộ user test.
- Cohort "ít lịch sử": user có `n_train < 20` (nhóm đuôi của ML-1M, vẫn ≥5 nên đi Tầng 3).
- Cohort cold mô phỏng 9.2 (0/1/3/4 tương tác).

### 12.4 Kiểm thử bộ lọc và tầng
- Test đơn vị cho `apply_constraints`: từng ràng buộc, tổ hợp, ngưỡng biên
  (`year_min == year_max`), rỗng sau lọc, `rejection_counts` khớp, thứ tự giữ nguyên.
- Test `select_path` tại 0/4/5/6.
- Test Tầng 1→3 truyền đúng `candidate_item_ids` (dùng module giả ghi lại request).
- Test chuẩn hoá: user phương sai 0, module vắng mặt → β renormalize, tổng β = 1.
- Test bất biến: không item nào đã xem lọt ra; không quá `top_k`; rank liên tục
  (contract đã tự kiểm, nhưng phải có test riêng cho hybrid).

## 13. Artifact và tái lập

```
backend/artifacts/hybrid/
  lightgcn.pt  lightgcn_idmap.json
  sasrec.pt    sasrec_idmap.json
  content_features.npz
  beta.json
  val_scores.npz
  config.json        # toàn bộ siêu tham số + hash dữ liệu + git commit
results/hybrid/
  metrics.csv  report.md  beta_grid.csv  coldstart_cohorts.csv
```

- `config.json` ghi `dataset_hash`, `git_commit`, `package_versions` (hàm có sẵn
  trong `runner.py`), seed.
- Một lệnh duy nhất `make hybrid` (hoặc `scripts/run_all.sh`) chạy: prepare →
  features → train ×2 → tune → eval → report, idempotent theo hash dữ liệu.

## 14. Seam nối vào API (v1: chỉ định nghĩa, không bật mặc định)

Engine demo hiện tại nhận `sqlite3.Connection` và trả JSON 20 phim. Hệ mới không
thay engine đó. Seam:

- `backend/app/recommender/hybrid_service.py`: `class HybridService` nạp
  `Dataset` ML-1M + artifact một lần (lazy singleton), expose
  `recommend(user_id: int, top_k: int, constraints: RecommendationConstraints) -> list[dict]`
  đúng shape JSON của `/for-you`.
- Bật bằng biến môi trường `RECSYS_ENGINE=hybrid_3tier`; mặc định vẫn là engine cũ.
  Không bật trong v1, không đụng frontend.
- Điều kiện bật (khi làm sau): p95 latency đo được < 200 ms/request trên máy dev,
  và test `tests/test_hybrid_service.py` đảm bảo shape JSON không đổi.

## 15. Rủi ro

| Rủi ro | Ảnh hưởng | Giảm thiểu |
|---|---|---|
| Độ phủ genome của ML-1M thấp (có thể ~60–80%) | CB/KB yếu hơn kỳ vọng | Đo trước, báo cáo tỉ lệ; item thiếu genome vẫn có genre; so sánh `tfidf` vs `lsa` |
| `maturity` là proxy từ tag, không phải certification | Ràng buộc tuổi chỉ minh hoạ | Ghi rõ trong báo cáo; test khẳng định item không có genome bị loại khi đặt `max_maturity` |
| Cold-start phải mô phỏng | Số liệu Tầng 2 không phải cold thật | Nêu giới hạn; 3 cohort × 300 user; báo cáo CI |
| Train LightGCN/SASRec trên CPU | Chậm | dim 64, ≤30 epoch, early-stop; đo một lần, cache artifact |
| β tối ưu trên validation có thể không suy rộng | Test thấp hơn kỳ vọng | Báo cáo cả β đều và phân bố nDCG quanh β*; không tune lại trên test |
| Hai stack recommender dễ lẫn | Sửa nhầm engine demo | Mục 6 + 14 chốt ranh giới; test import không kéo torch vào `main.py` |

## 16. Những gì để builder tự quyết

- Cấu trúc hàm nội bộ của module (chỉ cố định interface ở 11).
- Cách lưu tensor (state_dict thuần, không cần checkpoint optimizer).
- Chọn giữa hai cách dựng ma trận kề (scipy vs torch) miễn cùng test.
- Định dạng báo cáo markdown chi tiết (đã có `build_report` mẫu).
- Tên cột phụ trong `results/hybrid/*.csv`.

## 17. Quyết định mình đã chốt (để bạn soi)

1. Split chính LOO, temporal là phụ — vì LOO là chuẩn so sánh với LightGCN/SASRec/NCF.
2. Đường đi Tầng 2: 0 → KB, 1–4 → CB, ≥5 → Tầng 3 (mục 9.2 có lý do).
3. Ràng buộc đi qua kênh riêng của hybrid, không sửa `RecommendationRequest`.
4. `maturity` proxy từ genome thay cho certification TMDB.
5. Grid search 66 bộ, dùng ma trận điểm cache; tie-break ưu tiên β1.
6. Giới hạn 2000 ứng viên sau cascade.
7. Không bật engine mới trong API ở v1.
8. Ngoại lệ `.gitignore` cho `docs/superpowers/` để spec/plan được commit.
