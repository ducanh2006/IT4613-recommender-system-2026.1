# Verification guide

Mỗi phase dùng ba bước:

1. `python scripts/verify_phase.py --phase N --stage pre --base <BASE>`
   chạy scope, full test, static check, data smoke.
2. Commit code; chạy
   `python scripts/verify_phase.py --phase N --stage post --code-sha <SHA>`
   để kiểm changelog, code-scope hash và dirty tree.
3. Commit docs; chạy
   `python scripts/verify_phase.py --phase N --stage final --docs-sha <SHA>`
   (Phase 7 thêm `--strict-data` khi có dữ liệu).

Phase 7 dùng `--stage pre --with-data`, sau đó post/final. Không có dữ liệu thì
data gate là `SKIP` và Phase 7 chỉ có thể `done-code`.

## Scope

`docs/superpowers/verification/scopes.json` là nguồn duy nhất cho scope từng
phase và lệnh `data_run`/`data_check`. File được đọc từ `BASE` commit (Phase 0
đọc working tree). Đổi scope giữa phase phải abort/reopen với BASE mới.

## Evidence

- `docs/superpowers/verification/<date>/phase-N-pre.md`
- `docs/superpowers/verification/<date>/phase-N-post.md`
- `docs/superpowers/verification/phase-7-pre.json` (chỉ Phase 7)

`verify_data.py` ghi `checks_hash`; người chạy dán hash này vào
`CHANGELOG.md` mục `Data evidence`. Đây là ràng buộc nhất quán, không phải bằng
chứng chống sửa: JSON và changelog cùng nằm trong docs commit, còn kết quả thật
nằm trong thư mục bị gitignore. Nếu cần audit độc lập, chạy lại `verify_data.py`
và so hash.

## Data smoke

Data smoke dùng thư mục tạm (`results/phase7-<run_id>`,
`backend/artifacts/hybrid-phase7-<run_id>`). Không dùng mặc định để tránh ghi đè
artifact serving. `run_all.sh --clean` chỉ chấp nhận đường dẫn nằm trong repo và
không trùng thư mục serving; cần `--force` hoặc `RECSYS_CONFIRM_CLEAN=1` khi
không phải TTY.
