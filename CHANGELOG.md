# Changelog

Định dạng tham khảo Keep a Changelog. Dự án dùng trạng thái phase thay cho
versioning cứng; mỗi phase có code commit và docs commit riêng.

## [Unreleased] — ML-1M app integration (2026-12-05)

- Import **500 phim ML-1M** + **10 user demo** (9 mapped theo gu: Alice 4085,
  Bob 1926, Dave 195, `charlie` cold)
  vào `database/app.db`; giữ 20 phim demo cũ.
- `/api/recommendations/for-you` dùng pretrained hybrid qua `ML1MAppService`;
  `RECSYS_ENGINE=auto` fallback engine cũ, `ml1m` strict 503, `legacy` luôn cũ.
- `trending`/`similar` chỉ trả phim demo; `/similar` của phim ML-1M trả rỗng;
  `/by-genre` ưu tiên demo, giới hạn 30.
- Importer idempotent: `ratings.source`, `import_state`, `--dry-run`, backup
  bằng `sqlite3.Connection.backup`, timestamp ML-1M chuyển UTC text.
- Thêm `database/passwords.py`, public `read_ratings/read_movies`, title
  normalization, genre 20 (Film-Noir), poster placeholder và guard trailer.
- `/for-you` ưu tiên nửa đầu slot cho phim 2000+, xếp theo thể loại của gợi ý hybrid rồi năm/rating; phần còn lại là hybrid; bỏ row riêng “Phim từ 2000 – nay”.
- Test: 173 passed; frontend build pass; HTTP smoke `/trending`, `/for-you`,
  `/similar`, `/recent` pass.

## [Unreleased] — Hybrid 4-module/3-tier remediation (2026-12-04)

### Bảng trạng thái

| Phase | Nội dung | Status | Base | Code commit / Verified at | Data smoke | Cập nhật |
|---|---|---|---|---|---|---|
| 0 | Baseline & guardrails | done-code (local) | 4cade08 | chưa commit | N/A | 2026-12-04T16:30+07:00 |
| 1 | Data layer | done-code (local) | — | chưa commit | SKIP (không có ML-1M) | 2026-12-04T16:30+07:00 |
| 2 | Scoring/cascade/artifacts | done-code (local) | — | chưa commit | SKIP | 2026-12-04T16:30+07:00 |
| 3 | Tune β | done-code (local) | — | chưa commit | SKIP | 2026-12-04T16:30+07:00 |
| 4 | Cold-start | done-code (local) | — | chưa commit | SKIP | 2026-12-04T16:30+07:00 |
| 5 | Evaluation/report | done-code (local) | — | chưa commit | SKIP | 2026-12-04T16:30+07:00 |
| 6 | Service/verifier/docs | done-code (local) | — | chưa commit | SKIP | 2026-12-04T16:30+07:00 |
| 7 | Verification-only | pending | — | — | — | — |

### Phase 0 — Baseline & guardrails

**Status:** done-code (local, chưa commit)
**Thay đổi:** `evaluation/runner.py` trở về `d609203`; thêm
`backend/app/recommender/experiment.py`, `scripts/verify_phase.py`,
`scripts/check_private_access.py`, scopes/verification docs, test split golden.
**Gate:** `pytest -q` 87 → 144 passed; `git diff --exit-code d609203 -- evaluation/runner.py` PASS;
`check_private_access` PASS.
**Behavioral evidence:** `tests/test_experiment.py`, `tests/test_private_access.py`,
`tests/test_verify_phase.py`, `tests/test_import_isolation.py`.
**Known gaps:** post/final gate cần commit thật; hiện chưa commit.

### Phase 1 — Data layer

**Status:** done-code (local)
**Thay đổi:** `hashing.py`, genome zip/filter, `movies.csv` 5 cột, `users.csv`,
`item_features.npz` có feature_names/item_ids, loader maturity/users/hash,
`subset_preserve_catalog`, `check_data_phase1.py`.
**Gate:** test data/hashing/prepare PASS; data check SKIP vì không có ML-1M.
**Known gaps:** genome coverage thực tế chưa đo.

### Phase 2 — Scoring/cascade/artifacts

**Status:** done-code (local)
**Thay đổi:** `score_candidates` pure (mặc định raise), LightGCN/SASRec artifact
sidecar + hash + `load_only`, KB `weighted_ratings`/item_meta full, cascade
seen/NaN/cap, hybrid `module_scores`/`recommend_with_constraints`, `combine`
dùng chung, `models/artifacts.py`.
**Gate:** 144 tests; AST private access 0; runner diff rỗng.
**Known gaps:** chưa validate sidecar trên artifact ML-1M thật.

### Phase 3 — Tune β

**Status:** done-code (local)
**Thay đổi:** cache `val_scores.npz` thật (mask/has_*), full pool, fixed user
set 3 module, `--min-tuned-users`, `run_id`, ghi artifact + config, grid 66.
**Gate:** test tune PASS; synthetic smoke tune chạy 66 dòng.
**Known gaps:** chưa chạy ML-1M thật.

### Phase 4 — Cold-start

**Status:** done-code (local)
**Thay đổi:** `scripts/coldstart.py` (cohort, history cut qua
`subset_preserve_catalog`, catalog cố định, SASRec inference context,
LightGCN refit), router metrics all/informative, data check.
**Gate:** test coldstart PASS; synthetic cold smoke 12 rows.
**Known gaps:** chưa chạy cohort ML-1M thật.

### Phase 5 — Evaluation/report

**Status:** done-code (local)
**Thay đổi:** `evaluation/hybrid_report.py`, eval integration (item_knn,
uniform, capped 2000, ablation, diversity/novelty, run_manifest), report 6
section, beta_grid copy.
**Gate:** report tests PASS; synthetic eval 12 rows metrics PASS.
**Known gaps:** chưa có metrics ML-1M.

### Phase 6 — Service/verifier/docs

**Status:** done-code (local)
**Thay đổi:** artifact-only `HybridService` (locks, config/beta hash), verifier
JSON/checks_hash, `run_all.sh` safe clean, README.
**Gate:** service tests PASS; synthetic service smoke PASS; `verify_data` no-data
SKIP.
**Known gaps:** `verify_data` ML-1M chưa chạy; `checks_hash` chưa điền changelog.

### Phase 7 — Verification-only

**Status:** pending (data gate PASS, chưa commit/gate post-final)
**Data evidence:** `sha256:3bb4410999a20db3021c4fa4f7795491098df2776cec087aeffde9d75a3066d3`
**Gate data:** `processed_schema`, `artifacts`, `beta_grid`, `coldstart`,
`metrics_report`, `service_smoke`, `commit_binding`, `run_manifest`,
`scope_binding` đều PASS; genome coverage 94.8%.
**Gate còn thiếu:** commit phase 0–6 và chạy `post`/`final` để điền code SHA
và `Verified at`.
