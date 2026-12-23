# Tái lập năm skill thiết kế

Web chạy độc lập với các skill. Chỉ người tiếp tục thiết kế bằng agent mới cần chuẩn bị chúng. Không chép các skill vào Git của BTL_ML. Riêng Taste có 3.531 tệp, khoảng 118 MB, gồm tài sản và phông chữ có thông báo riêng. Giữ nguyên cây nguồn bên ngoài dự án cũng tránh kích hoạt các hướng dẫn hoặc hook ngoài ý muốn.

[skills.lock.json](skills.lock.json) lưu URL, mã commit đầy đủ, thư mục gốc và SHA-256 cho từng bản đã chuyển đổi. Thông tin xuất phát từ hồ sơ cài cục bộ `~/.codex/skill-install-records/ui-ux-2026-12-22` và các bản Git lưu sẵn. Không cần hồ sơ này ở máy nhận. Đã đối chiếu HEAD, số tệp, nội dung sau chuẩn hóa và tên trong frontmatter. Cả năm tên có mặt trong danh mục skill của phiên Codex bàn giao.

## Nguồn và thông báo giấy phép tại bản đã dùng

| Tên gọi | Kho và bản | Thư mục lấy nguyên cây | Giấy phép ghi trong nguồn |
|---|---|---|---|
| `ui-ux-pro-max` | [Next Level Builder](https://github.com/nextlevelbuilder/ui-ux-pro-max-skill/tree/1752d28c14474ef8e2240e8732898e0fe8de7c71), 92 tệp | `.claude/skills/ui-ux-pro-max` | MIT, LICENSE gốc, © 2024 Next Level Builder |
| `frontend-design` | [Anthropic](https://github.com/anthropics/skills/tree/c82f95bc9d46711013adb11f692bcd915f559ce0/skills/frontend-design), 2 tệp | `skills/frontend-design` | Apache 2.0 theo LICENSE.txt của skill |
| `web-design-guidelines` | [Vercel Labs](https://github.com/vercel-labs/agent-skills/tree/18e8440f8e9eebe072fe1617bf19af957e942a97), 1.1.0, 2 tệp | `skills/web-design-guidelines` | README gốc ghi MIT, không thấy tệp LICENSE riêng trong checkout. Giữ nguồn và ghi nhận bản quy tắc đi kèm |
| `design-taste-frontend` | [Leonxlnx](https://github.com/Leonxlnx/taste-skill/tree/bada7b70eb0c0f0d59ebfeac5c3022d54646b0eb), 2.6, 3.531 tệp | `skills/taste-skill` | MIT, LICENSE gốc, © 2026 Leonxlnx. Xem thêm giấy phép từng tài sản, gồm OFL |
| `hallmark` | [Nutlope / Hallmark contributors](https://github.com/Nutlope/hallmark/tree/04977e15f3dfd6ee4b74c887dac3eb52665d6c92), 2.0.0, 187 tệp | `skills/hallmark` | MIT, LICENSE trong skill, © 2026 Hallmark contributors |

Giữ các checkout gốc cùng bản quyền, NOTICE, giấy phép và thông báo tài sản. Kiểm tra các điều khoản riêng trước khi phân phối lại. Không có font, thư viện JS hay ảnh của năm kho được nhúng vào giao diện.

## Quy trình ngoại tuyến trên máy nhận

1. Dùng Python 3.13, Git và các bản nguồn được cấp sẵn ở đúng commit trong lock. Không dùng HEAD mới nhất để thay thế. Không cần chạy trình cài hoặc script của bên thứ ba để kiểm tra. Nếu có sẵn bản cài đã chuyển đổi, chuyển thẳng tới bước 4.
2. Đặt năm checkout cạnh nhau dưới một thư mục, ví dụ `D:\UI-sources`. Giữ đúng tên `ui-ux-pro-max-skill`, `skills`, `agent-skills`, `taste-skill` và `hallmark`. Từ gốc BTL_ML kiểm tra trước khi dùng.

```powershell
$src = 'D:\UI-sources'
python -B web/check_skills.py --sources $src
```

3. Khi được phép thiết lập trên máy đó, tạo một thư mục mới cho mỗi tên ở cột đầu dưới `~/.agents/skills`. Không chồng lên bản đang dùng. Sao chép toàn bộ nội dung thư mục ở cột thứ ba, cả tệp ẩn, scripts, references, data, assets và subskills. Giữ `SKILL.md` ngay dưới thư mục tên skill. Dùng nguyên ba bản đầu. Với hai bản cuối, lấy nội dung `SKILL.md` đã chuyển đổi bằng hai lệnh sau. Chúng chỉ in ra stdout. Lưu nguyên nội dung UTF-8 không BOM, LF hoặc CRLF ở đích mới, giữ nguyên nguồn.

```powershell
python -B web/check_skills.py --sources $src --entry design-taste-frontend
python -B web/check_skills.py --sources $src --entry hallmark
```

Có thể dùng Python để ghi thẳng vào thư mục đích mới **chưa có SKILL.md** thay cho sao chép bằng tay. Thao tác này dành cho người tiếp nhận khi đã được phép, không cần làm trên máy hiện tại.

```python
from pathlib import Path
import subprocess, sys
for name in ("design-taste-frontend", "hallmark"):
    result = subprocess.check_output([sys.executable, "-B", "web/check_skills.py",
                                      "--sources", r"D:\UI-sources", "--entry", name])
    path = Path.home() / ".agents" / "skills" / name / "SKILL.md"
    with path.open("xb") as target:
        target.write(result)
```

Taste đổi tên thư mục theo `name` và bỏ hooks dành cho Claude. Hallmark chuyển `version` và `argument-hint` xuống metadata dưới hai khóa `upstream-version` và `upstream-argument-hint`, thay `<path>` trong description thành `PATH`. Cả hai định dạng lại phần đầu YAML, giữ thân hướng dẫn. Không đăng ký hook. UI UX Pro Max dùng cây tự chứa của .claude, không cần CLI. Vercel đọc `references/command.md` đóng gói, bản ghim `434b7f91364665f2f733b310ec54809bf8f37937`.

4. Kiểm tra bản cài bằng `python -B web/check_skills.py`. Với thư mục khác, dùng `--skills <thư-mục-cha>`. Đợi đủ năm dòng OK và mã thoát 0. Công cụ chỉ đọc, loại `__pycache__` và .DS_Store, đổi CRLF thành LF trên tệp không chứa byte NUL, so SHA-256 của entrypoint và danh sách đường dẫn cùng hash từng tệp đã sắp xếp. Báo lỗi khi thừa/thiếu/khác nội dung. Chạy trên 3.814 tệp có thể mất vài phút. Không sửa lock để bỏ qua lỗi.
5. Mở phiên Codex mới trong dự án, kiểm tra gợi ý `$` nhận đủ năm tên. Nếu thiếu, kiểm tra thư mục bị lồng, tên trong YAML, quyền đọc, phiên đã tải lại và đường dẫn skill mà agent đó hỗ trợ. Kiểm tra hash không thay thế bước xác nhận nhận diện trong giao diện máy mới.

## Dùng để tiếp tục

Ví dụ yêu cầu tiếp theo

> Đọc web/README.md. Dùng $ui-ux-pro-max, $frontend-design, $design-taste-frontend, $hallmark và $web-design-guidelines để rà soát giao diện desktop TaxiScope theo luồng lọc, so sánh và xuất CSV. Giữ nguyên dữ liệu, code ML và thay đổi Git có sẵn. Không tải, cài, stage hoặc commit.

Dùng Python cho tìm kiếm UI UX, Node 22+ cho Taste và Hallmark. Chạy lệnh sinh ảnh chụp hoặc bản nháp trong thư mục tạm. Trên máy bàn giao, Taste kiểm tra bằng Edge. Hallmark chạy `sloplint.mjs` với `--scope app --genre modern-minimal --render`, phần tĩnh sạch. Phần render của Hallmark thiếu puppeteer-core, đã kiểm tra trình duyệt độc lập bằng Playwright. Frontend Design dùng cho phân cấp thị giác và nội dung. Web Design Guidelines dùng bản quy tắc đóng gói để kiểm tra bàn phím, nhãn, focus, trạng thái lỗi và URL. Xem [kiểm thử web](README.md#kiểm-thử) để chạy lại các luồng thực tế.
