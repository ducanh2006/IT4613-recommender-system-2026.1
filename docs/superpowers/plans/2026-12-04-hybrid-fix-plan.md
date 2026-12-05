# Hybrid remediation plan (2026-12-04)

Bản kế hoạch đầy đủ đã được duyệt trong phiên làm việc. Tài liệu này ghi lại
các quyết định chốt và thứ tự phase để implementer bám theo.

## Phạm vi

Sửa stack hybrid 4 module / 3 tầng trên ML-1M: dữ liệu, contract/scoring,
cascade/switching/weighted, tune β, cold-start, evaluation/report, artifact và
seam API. Không đổi frontend, DB demo, `RecommendationRequest`, hay engine demo
cũ trong `backend/app/recommender/{popularity,content_based,collaborative}.py`.

## Quyết định chốt

- Benchmark/tune chạy pool đầy đủ (`max_candidates=None`); serving cap 2000;
  dòng `capped 2000` chỉ ở Phase 5.
- Item đã xem luôn bị loại, kể cả `constraints=None`.
- `score_candidates` là pure scoring: `{}` nếu module không chấm được user;
  không lọc seen, không cắt top_k; item lạ bị bỏ khỏi dict, hybrid dùng NaN
  rồi min-max finite, item lạ về 0.0.
- Cold-start: 1 cohort 300 user, `k ∈ {0,1,3,4}`, catalog cố định theo
  `split.train.items`, SASRec chỉ cắt input sequence, LightGCN refit reduced.
- Tune β chỉ trên user đủ 3 module, full pool; serving renormalize khi thiếu
  module; có `--min-tuned-users`.
- Hash: `processed_data_hash` (nội dung logic), `train_split_hash`,
  `idmap_hashes` per model; `run_id` cho mọi output.
- Artifact: `.pt` + idmap JSON, `content_features.npz`, `beta.json`,
  `val_scores.npz`, `config.json`, `run_manifest.json`.
- Phase 0–6 chỉ `done-code`; `done-data` thuộc Phase 7 sau full verify.
- Genome coverage dưới ngưỡng (mặc định 0.60, spec §7.2) → Phase 7 `done-code`
  + `known_gap`, không `done-data`.
- API seam v1 vẫn tắt; service artifact-only, thread-safe, không leak seen.

## Thứ tự phase

| Phase | Nội dung | Code scope chính |
|---|---|---|
| 0 | baseline, runner revert, experiment/scopes, gate tooling | `evaluation/runner.py`, `backend/app/recommender/experiment.py`, `scripts/verify_phase.py`, `scripts/check_private_access.py` |
| 1 | data layer, hashing, maturity/users/genome, subset_preserve | `scripts/prepare_ml1m.py`, loaders, features, `contracts/data.py`, `hashing.py` |
| 2 | scoring, cascade, IDs, KB metadata, artifacts | models, hybrid, `models/artifacts.py` |
| 3 | tune β, real cache/artifacts, run_id | `scripts/tune_beta.py` |
| 4 | cold-start protocol + metrics | `scripts/coldstart.py` |
| 5 | eval integration, capped row, report, diversity | `evaluation/hybrid_report.py`, `scripts/run_hybrid_eval.py` |
| 6 | service seam, verifier, run_all, README | `hybrid_service.py`, `scripts/verify_data.py`, `scripts/run_all.sh` |
| 7 | full verification, changelog final | docs only |

## Gate

Xem `docs/superpowers/verification/README.md` và `scopes.json`. Mỗi phase:
`pre` → code commit → `post` → docs commit → `final`. Evidence nằm trong
`docs/superpowers/verification/<date>/`. `verify_data.py` ghi `checks_hash`;
người chạy dán hash vào changelog, final đối chiếu.

## Ghi chú

- `checks_hash` chỉ là ràng buộc nhất quán, không chống sửa cả JSON + changelog.
- Kết quả thật nằm trong `results/` và `backend/artifacts/` (gitignore); muốn
  audit độc lập phải chạy lại `verify_data.py`.
- Phase 7 dùng thư mục tạm, không ghi đè artifact serving.
