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
| `evaluation/metrics.py` | `evaluate_ranking(model, test, train, k, relevance_threshold=4.0, catalog_item_ids=None, negative_samples=None)`; `ndcg_at_k`, `recall_at_k`, `mrr_at_k` | Chấm test; `evaluate_ranking` đo cả latency từng user |
| `evaluation/stats.py` | `bootstrap_ci`, `paired_bootstrap_delta`, `wilcoxon_p`, `holm_bonferroni` | So sánh hybrid vs từng module, hiệu chỉnh đa so sánh |
| `backend/app/recommender/models/` | `content_based` (profile genre + cosine), `item_knn`, `user_knn`, `funk_svd`, `popularity`, `hybrid` (3 module tuyến tính, trọng số cứng) | `content_based` là baseline để so; `hybrid` cũ **không** thay cho hybrid 3 tầng |
| `evaluation/runner.py` | `build_model(name, seed)`, `run_benchmark(...)`, `build_report(...)`, `compute_diversity_novelty` | Chỉ tái dùng `compute_diversity_novelty`; không sửa file này (xem 11) |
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
   `docs/superpowers/` đã được thêm vào `.gitignore` (đã kiểm bằng `git check-ignore`).

Đã kiểm chứng thêm bằng ML-1M tải thật + chạy test suite (ghi lại vì các con số dưới
đây thay cho ước lượng ban đầu):

6. Test suite hiện có **46 passed**; `.venv` = Python 3.12, torch 2.6.0, scipy 1.13.1.
7. Catalog của split LOO chỉ có **3413 item** (item có ≥ 5 rating trong train), không
   phải 3706 (3706 = item được rate ít nhất một lần). Chỉ **3513/6040 user** có item
   validation/test với rating ≥ 4; các user còn lại không đóng góp vào nDCG.
8. Vì vậy, sau cascade trừ "đã xem", trung vị còn **3319** ứng viên/user và
   **6034/6040 user vượt 2000** — con số này quyết định mục 9.1.
9. `ml-1m.zip` = 5.6 MB. Genome **không tải lẻ từng file được** (URL từng file trả
   404); chỉ có `ml-25m.zip` = 261.9 MB, bên trong `genome-scores.csv` = 435 MB.
10. `profanity` **không** có trong 1.128 tag genome; `violence`/`sex`/`nudity`/
    `drugs`/`gore`/`murder` có mặt (quy tắc "tag vắng mặt thì bỏ" ở 7.4 đã xử lý).
11. `evaluate_ranking` trả precision/recall/ndcg/map/hit/mrr + latency; novelty và
    diversity **không** nằm trong `EvaluationResult`, phải gọi
    `runner.compute_diversity_novelty`.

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
- Thời gian: toàn bộ train + tune + eval trên CPU ≤ 120 phút cho một lần chạy đầy đủ
  (nâng từ 60 phút vì cold-start cần refit LightGCN — xem 9.2).
- `evaluation/runner.py` **không bị sửa** (đường ml-100k và 46 test đang xanh); code
  báo cáo cho ML-1M nằm ở `evaluation/hybrid_report.py` + `scripts/run_hybrid_eval.py`.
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

- Chỉ tải `ml-25m.zip` (261.9 MB) rồi **giải nén đúng 2 file** vào `data/ml-25m/`:
  `genome-tags.csv` (1.128 dòng: `tagId,tag`) và `genome-scores.csv`
  (`movieId,tagId,relevance` ∈ [0,1]). Không có URL tải lẻ từng file (404).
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

Lưu trong `movies.csv`: `item_id,title,year,genres,maturity`. Đây là metadata **tĩnh**
của phim: không phụ thuộc split, `prepare_ml1m.py` sinh ra một lần.

- `avg_rating`, `vote_count`: **không** nằm trong `movies.csv` và **không** tính lúc
  prepare. Chúng được tính trong `fit()` từ đúng `Dataset` train bằng
  `item_popularity_scores` (đã có sẵn), rồi dùng cho `min_vote_count` và WR̂ của KB.
  Lý do: prepare chạy trước khi có split; tính từ toàn bộ 1M rating sẽ để rating test
  rò rỉ vào bộ lọc/utility chấm trên test (phạm phản mục tiêu ở mục 3).
- `maturity ∈ [0,1]`: proxy "độ người lớn" từ genome, vì ML-1M không có
  certification. Định nghĩa: trung bình relevance của các tag thuộc nhóm
  `MATURE_TAGS = {violence, sex, nudity, drugs, gore, murder, rape, alcohol,
  blood}` (so khớp không phân biệt hoa thường, đã thấy trong 1.128 tag;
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
3. Giới hạn ứng viên: `max_candidates: int | None` mặc định **`None` (tắt) cho benchmark**, và
   `2000` cho serving. Lý do: trên split LOO thật, sau khi trừ đã xem còn trung vị
   3319 ứng viên và 6034/6040 user vượt 2000; nếu bật cap với pre-rank utility KB
   thì chỉ **89.8%** item test relevant còn sống sót trong top-2000, tức trần
   Hit@10 bị hạ ~10 điểm **trước khi** model nào chạy, và β=(1,0,0) sẽ không tái lập
   được baseline LightGCN. Vì vậy: benchmark và tune chạy trên pool đầy đủ
   (`catalog_train − seen`), mọi module so sánh trên **cùng một pool**; cap 2000 chỉ
   là tính năng latency của serving, và báo cáo có thêm **một dòng "capped 2000"**
   để định lượng cái giá của cap. Cấu hình ghi vào artifact config.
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
Tầng 2 phải **mô phỏng**. Giao thức (đã sửa sau review, vì "cắt lịch sử" không
làm LightGCN/SASRec mất trí nhớ — chúng đã học embedding từ train):

- 1 cohort, 300 user lấy ngẫu nhiên có seed 42 từ user có `n_train ≥ 5`; mỗi user
  giữ item test gốc.
- Với mỗi `k ∈ {0, 1, 3, 4}`, mỗi module được đưa về trạng thái "chỉ biết k tương tác"
  theo đúng bản chất của nó:
  - **SASRec**: cắt chuỗi đầu vào còn k item cuối rồi forward lại (đúng, không rò rỉ,
    không cần train lại).
  - **Content-Based / Knowledge-Based / popularity**: dựng lại profile/thống kê từ
    đúng k item đó (đều là thống kê suy ra từ lịch sử, không có tham số học).
  - **LightGCN**: phải **refit** cho từng k (k=0: loại 300 user khỏi đồ thị; k=1/3/4:
    đồ thị chỉ có k cạnh cho các user đó), `epochs_cold = 15`. Đây là 4 lần train
    thêm ≈ 20 phút, lý do ngân sách ở mục 4 nâng lên 120 phút. Không dùng masking
    (masking đo "user chưa từng thấy", không đo "user có 3 tương tác").
- `train` truyền vào `evaluate_ranking` là **Dataset train đã cắt** (không phải train
  gốc), để `exclude_item_ids` và catalog cùng khớp; nếu truyền train gốc thì các item
  bị cắt vẫn bị loại khỏi ứng viên và không gian chấm bị sai.
- Đo nDCG@10/Hit@10 theo từng k cho cả 5 nhánh (KB, CB, popularity, LightGCN, SASRec)
  + hybrid 3 tầng; kỳ vọng: với k ≤ 4, nhánh `cold_kb`/`sparse_cb` ≥ nhánh `full`
  của chính hybrid.
- Router accuracy = tỉ lệ user được `select_path` xếp đúng nhánh khi `n_train` được
  đếm lại trên train đã cắt. Không có nhãn "đúng" tuyệt đối, nên báo cáo kèm
  "nhánh nào cho nDCG@10 cao nhất cho user này" để so.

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
  một lần ba ma trận điểm cho các user validation × catalog ứng viên của **đúng
  pipeline eval** (không cap): 3513 user × 3413 item × float32 ≈ 48 MB mỗi module,
  ~144 MB cả ba; chuẩn hoá per-user, lưu cache `backend/artifacts/hybrid/val_scores.npz`.
  Grid search sau đó chỉ là cộng vector + `argpartition` trong numpy, không gọi lại
  model 66 lần. Dòng "capped 2000" ở 12.2 được tính riêng từ cùng cache bằng cách
  cắt top-2000 theo pre-rank KB, không tune lại β.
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
        def recommend_with_constraints(self, request, constraints=None) -> RecommendationResult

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
                     threshold: int = 5, max_candidates: int | None = 2000,
                     seed: int = 42, artifacts_dir: Path | None = None) -> None
```

`RecommendationRequest` **không bị sửa**. Ràng buộc truyền qua kênh riêng của
`HybridRecommender` (constructor/`set_constraints`), để contract cũ và 8 model cũ
không bị ảnh hưởng. Hệ quả: `evaluate_ranking` (vốn dựng `RecommendationRequest`
thuần) chấm hybrid với ràng buộc rỗng — đúng ý đồ, vì benchmark chấm chất lượng
gợi ý chứ không chấm bộ lọc; bộ lọc được test riêng và đo riêng ở 12.4.

Registry benchmark: **không sửa** `evaluation/runner.py`. `scripts/run_hybrid_eval.py`
giữ registry riêng (`{"lightgcn": …, "sasrec": …, "knowledge_based": …, "hybrid_3tier": …,
"popularity": …, "item_knn": …, "content_based": …}`) với factory đọc artifact,
không train lại, và tái dùng `evaluation.splits`, `evaluation.metrics`,
`evaluation.stats`, `runner.compute_diversity_novelty`. Phần dựng báo cáo nằm ở
`evaluation/hybrid_report.py`. Lý do: `run_benchmark` hard-code `MovieLensLoader`
(u.data/u.item), `main()` từ chối mọi thứ ngoài ml-100k, `dataset_hash` trả rỗng
với thư mục ML-1M, `make_comparisons` chỉ so với `popularity`, `build_report`
không có mục β-grid/ablation/cohort — sửa hết những thứ đó sẽ đụng 46 test đang xanh
và đường demo ml-100k.

## 12. Đánh giá và thực nghiệm

### 12.1 Split và thước đo
- Chính: `build_split(dataset, protocol="leave_one_out", min_user_ratings=5,
  min_item_ratings=5, seed=42, cold_user_ratio=0.0)`. Validation = `t[-2]`,
  test = `t[-1]`. `cold_user_ratio=0.0` phải ghi tường minh: mặc định của
  `run_benchmark` là 0.1, và vì `_filter_splits` chỉ giữ test cho user có ≥ 5
  train rating, 0.1 sẽ lặng lẽ bỏ ~604 user khỏi tập test headline và tạo ra một
  bảng "cold_start" bằng user thật — trái với thiết kế mô phỏng ở 9.2.
- Phụ (robustness): `protocol="temporal"` mặc định 80/10/10.
- `evaluate_ranking(model, test=split.test, train=split.train, k=10,
  relevance_threshold=4.0, negative_samples=None)` → full ranking trên toàn catalog.
- Thước đo chính: `ndcg_at_k`; phụ: `recall_at_k`, `hit_rate_at_k`, `mrr_at_k`,
  coverage, novelty, latency (đã có trong `EvaluationResult`).

### 12.2 Bảng bắt buộc trong báo cáo
1. Từng module riêng: `popularity`, `item_knn` (baseline cũ), `content_based`,
   `knowledge_based`, `lightgcn`, `sasrec`.
2. Hybrid 3 tầng với β tối ưu; hybrid với β đều (1/3,1/3,1/3) để thấy lợi ích của tune;
   và **một dòng "capped 2000"** dùng đúng β tối ưu, để định lượng cái giá của cap
   (không tune lại, không dùng làm kết quả chính).
3. Ablation: β bỏ từng module (β1=0 / β2=0 / β3=0) trên **test** — chỉ đọc, không chọn.
4. `paired_bootstrap_delta` (1000 mẫu) hybrid vs module mạnh nhất, kèm
   `holm_bonferroni` cho nhóm so sánh.
5. Heatmap/số liệu lưới β trên validation.
6. Novelty/diversity: gọi `runner.compute_diversity_novelty(samples, train)` trên
   `EvaluationResult.samples` của từng model — không có sẵn trong `EvaluationResult`.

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
| Cold-start phải mô phỏng | Số liệu Tầng 2 không phải cold thật | Nêu giới hạn; 1 cohort × 300 user; báo cáo CI |
| Cap 2000 ứng viên làm trần Hit@10 hạ ~10 pp | β=(1,0,0) không tái lập được LightGCN, so sánh lệch | Benchmark/tune không cap; cap chỉ ở serving; báo cáo thêm dòng "capped 2000" |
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
6. Cap 2000 ứng viên: chỉ bật ở serving, tắt ở benchmark/tune (mục 9.1, 17.9).
7. Không bật engine mới trong API ở v1.
8. Ngoại lệ `.gitignore` cho `docs/superpowers/` để spec/plan được commit.

Bổ sung sau review kỹ thuật (các câu hỏi reviewer nêu, mình tự quyết):

9. Cap 2000 **chỉ** dùng cho serving; benchmark và tune chạy pool đầy đủ, có thêm
   một dòng "capped 2000" để định lượng (lý do + số đo ở 9.1).
10. Cold-start: SASRec cắt chuỗi tại inference, CB/KB/popularity dựng lại thống kê,
    LightGCN refit 4 lần với `epochs_cold=15`; ngân sách nâng lên 120 phút; `train`
    truyền vào `evaluate_ranking` là train đã cắt.
11. `avg_rating`/`vote_count` tính lúc `fit` từ train; `movies.csv` chỉ giữ metadata
    tĩnh (year, genres, maturity).
12. Không sửa `evaluation/runner.py`; báo cáo ML-1M sống ở
    `evaluation/hybrid_report.py` + `scripts/run_hybrid_eval.py`.
13. `cold_user_ratio=0.0` ghi tường minh khi build split (mặc định 0.1 của
    `run_benchmark` sẽ âm thầm bỏ 604 user).
