"use strict";
// All planning assumptions are independent of prediction. No fit or model adjustment.
const STORAGE_KEY = "taxiscope_fleet_v1";

function distribute(demand, available, capacity, share, buffer=0) {
  const factor = (share / 100) * (1 + buffer / 100);
  const zones = demand.map(r => {
    const target = r.p * factor;
    return {...r, target, need: Math.ceil(target / capacity)};
  });
  const sum = key => zones.reduce((acc, r) => acc + r[key], 0);
  const need = sum("need"), target = sum("target");
  const used = Math.min(available, need);
  // Allocate full car equivalents first. When scarce, prorate before rounding.
  const weight = Math.min(1, used * capacity / (target || 1));
  for (const z of zones) {
    const quota = z.target / capacity * weight;
    z.cars = Math.min(z.need, Math.floor(quota));
    z.fraction = quota - z.cars;
  }
  const priority = [...zones].sort((a, b) => b.fraction - a.fraction || b.p - a.p || a.z - b.z);
  let left = used - sum("cars");
  for (const z of priority) {
    if (left > 0 && z.cars < z.need) { z.cars++; left--; }
  }
  if (left !== 0) throw new Error("Phân bổ không khớp số xe.");
  for (const z of zones) {
    z.delta = z.cars - z.current;
    z.unmet = Math.max(0, z.target - z.cars * capacity);
    z.coverage = z.target > 0 ? Math.min(100, 100 * (z.cars * capacity) / z.target) : 100;
  }
  return {
    zones, target, need, used, available, capacity, share, buffer,
    reserve: available - used, short: need - used, unmet: sum("unmet"), current: sum("current")
  };
}

function buildTransfers(plan) {
  const sources = plan.zones.filter(z => z.delta < 0)
    .map(z => ({label: zoneName(z.z), z: z.z, cars: -z.delta}))
    .sort((a, b) => b.cars - a.cars || a.z - b.z);
  const unassigned = plan.available - plan.current;
  if (unassigned > 0) sources.push({label: "Xe chưa phân công", z: 0, cars: unassigned});
  const sinks = plan.zones.filter(z => z.delta > 0)
    .map(z => ({label: zoneName(z.z), z: z.z, cars: z.delta}))
    .sort((a, b) => b.cars - a.cars || a.z - b.z);
  const moves = [];
  for (const sink of sinks) {
    let want = sink.cars;
    for (const src of sources) {
      if (!want) break;
      if (!src.cars) continue;
      const qty = Math.min(want, src.cars);
      moves.push({from: src.label, to: sink.label, cars: qty});
      src.cars -= qty;
      want -= qty;
    }
  }
  for (const src of sources) {
    if (src.z && src.cars > 0) moves.push({from: src.label, to: "Dự phòng", cars: src.cars});
  }
  return moves;
}

function loadSavedFleet() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch { return {}; }
}
function persistFleet() {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(fleet)); } catch {}
}

let fleet = loadSavedFleet(), dispatchRows = [], planResult = null, csvResult = null;
let lastCsvText = "", lastCsvBaseTotal = null, csvIsWhatIf = false;

function resetFleet() {
  fleet = {};
  try { localStorage.removeItem(STORAGE_KEY); } catch {}
}
function fleetInputs() {
  const def = {available: s.service === "yellow" ? 120 : 12, capacity: 2, share: 10, buffer: 0, current: {}};
  const cur = fleet[s.service];
  if (!cur || typeof cur !== "object") { fleet[s.service] = def; return def; }
  if (typeof cur.buffer !== "number" || !Number.isFinite(cur.buffer)) cur.buffer = 0;
  if (!cur.current || typeof cur.current !== "object") cur.current = {};
  return cur;
}
function dispatchMode() {
  return `<div class="switch mode" role="group" aria-label="Nguồn dự báo">
    ${button("archive", "Lịch sử", "", `aria-pressed="${s.mode === "archive"}"`)}
    ${button("upload", "Từ CSV", "", `aria-pressed="${s.mode === "upload"}"`)}
  </div>`;
}
document.addEventListener("click", e => {
  const modeBtn = e.target.closest(".mode button");
  if (modeBtn && s.mode !== modeBtn.id) { change({mode: modeBtn.id}); return; }
  const hourBtn = e.target.closest("[data-plan-hour]");
  if (hourBtn) { change({hour: Number(hourBtn.dataset.planHour)}); return; }
});

function uploadSources() {
  modal("Dự báo từ lịch sử của bạn", `<p>Dùng CSV chứa số lượt đón tổng hợp theo vùng và giờ của ${services[s.service]}. Chỉ nhập số liệu đã quan sát, gồm cả giờ thực sự bằng 0. Không nhập thông tin hành khách.</p>
  <p>Dữ liệu đi đến máy chủ Python trên máy này và được xử lý trong bộ nhớ. Đổi chế độ, dịch vụ hoặc tải lại trang sẽ xóa kết quả nhập trên màn hình.</p>
  <p>Random Forest V2 – F1 học từ tháng 1–4/2023, đánh giá tháng 5 và kiểm thử tháng 6. Độ chính xác ngoài phạm vi này chưa được xác minh.</p>
  <code>Mo_hinh/04_Random_Forest/rf_v2/Ket_qua/${s.service === "yellow" ? "Yellow" : "Green"}/20261214T104804Z_3d7f77ea/pipeline.joblib</code>
  <p>Giờ dự báo ngay sau giờ cuối CSV. Web ghép lịch sử bước 5 đến trước giờ đầu CSV và chạy liên tục từ 01/05/2023. Dùng vùng, giờ, thứ, cuối tuần, độ trễ 1, 2, 24 và 168 giờ cùng trung bình 24 giờ trước.</p>
  ${csvResult ? `<p>Giờ đầu trong CSV <code>${safe(csvResult.csv_start)}</code></p><h3>SHA-256 của CSV</h3><code>${csvResult.sha256}</code>` : ""}`);
}

function replaceLastHourCounts(csvText, updatedMap) {
  const eol = csvText.includes("\r\n") ? "\r\n" : "\n";
  const lines = csvText.replace(/\r?\n$/, "").split(/\r?\n/);
  if (lines.length < 11) return csvText;
  const lastStamp = lines[lines.length - 1].split(",")[1];
  for (let i = lines.length - 1; i >= 1; i--) {
    const parts = lines[i].split(",");
    if (parts[1] !== lastStamp) break;
    const z = Number(parts[2]);
    if (Object.hasOwn(updatedMap, z)) {
      parts[3] = String(updatedMap[z]);
      lines[i] = parts.join(",");
    }
  }
  return lines.join(eol) + eol;
}

function renderUpload() {
  const token = serial;
  csvResult = null;
  planResult = null;
  lastCsvText = "";
  lastCsvBaseTotal = null;
  csvIsWhatIf = false;
  $("live").textContent = "Chọn lịch sử liên tục để dự báo.";
  $("content").innerHTML = `<section class="panel uploadPanel">
    <div class="row"><h2>Dự báo giờ kế tiếp</h2>${button("sample", icon("download") + "CSV mẫu " + services[s.service])}</div>
    <p>Chọn hoặc kéo thả CSV UTF-8 gồm 10 vùng cho mỗi giờ liên tục. Tối đa 2 MiB. Dữ liệu chỉ xử lý trên máy này.</p>
    <div id="dropZone" class="dropZone">
      <div class="uploader"><label for="historyFile">${icon("upload")}<span>Lịch sử lượt đón</span></label>
        <input id="historyFile" type="file" name="historyFile" accept=".csv,text/csv" aria-describedby="format">
        ${button("useSample", "Chạy thử với mẫu")}
        ${button("predict", "Dự báo và lập kế hoạch", "", "disabled")}</div>
      <div id="filePreview" class="filePreview" aria-live="polite"></div>
    </div>
    <p>Giờ đầu CSV từ 00h ngày 01/05 đến 00h ngày 01/07/2023. Web dùng dữ liệu dự án cho các giờ trước đó.</p>
    <p id="format">Tệp mẫu dùng số liệu thật từ 18h ngày 22/06 đến 17h ngày 29/06/2023, có cả các số 0 gán theo quy ước dự án.</p>
    <details><summary>Định dạng và giới hạn</summary>
      <code>service_type,target_hour,zone_id,pickup_count</code>
      <p>Dịch vụ ${s.service}. Mỗi dòng là một giờ tròn tại New York, ví dụ 2023-06-22T18:00:00-04:00, một ID vùng của dịch vụ và số lượt nguyên không âm. Giữ đủ 10 vùng như tệp mẫu, không điền giờ chưa biết bằng 0.</p>
      <p>Các giờ trong CSV thay cho số liệu dự án khi dự báo, không ghi đè tệp gốc. RF V2 chưa hỗ trợ giờ lặp khi đổi giờ ngày 05/11/2023. Chưa kiểm chứng độ chính xác ngoài kỳ đánh giá.</p></details>
    <div id="importStatus" role="status"></div></section><div id="work"></div>`;
  const status = $("importStatus"), fileInput = $("historyFile"), submit = $("predict"), dropZone = $("dropZone"), preview = $("filePreview");
  function clear() {
    $("work").replaceChildren();
    $("export").disabled = true;
    planResult = csvResult = null;
    csvIsWhatIf = false;
    status.className = "";
    status.textContent = "";
  }
  function fail(error) {
    status.className = "warning";
    status.textContent = error.message;
  }
  async function sampleCSV() {
    const response = await fetch(`/sample/${s.service}.csv`);
    if (!response.ok) throw new Error("Không tạo được mẫu. Kiểm tra tệp test tháng 6 của bước 5.");
    return response.blob();
  }
  $("sample").onclick = async () => {
    try {
      const blob = await sampleCSV();
      if (token === serial) saveBlob(blob, `${s.service}_168h_20230629.csv`);
    } catch { fail(new Error("Không đọc được mẫu. Kiểm tra máy chủ và dữ liệu bước 5 tháng 6.")); }
  };
  function inspectFile(file) {
    clear();
    preview.textContent = "";
    submit.disabled = !file || !file.size || file.size > 2097152;
    if (file && submit.disabled) {
      fail(new Error("Chọn tệp CSV không rỗng và không quá 2 MiB."));
      return;
    }
    if (file) {
      preview.textContent = `${file.name} (${fixed.format(file.size / 1024)} KiB)`;
    }
  }
  fileInput.onchange = () => inspectFile(fileInput.files[0]);
  dropZone.addEventListener("dragover", e => { e.preventDefault(); dropZone.classList.add("dragging"); });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragging"));
  dropZone.addEventListener("drop", e => {
    e.preventDefault();
    dropZone.classList.remove("dragging");
    const file = e.dataTransfer?.files?.[0];
    if (!file) return;
    const dt = new DataTransfer();
    dt.items.add(file);
    fileInput.files = dt.files;
    inspectFile(file);
  });
  $("useSample").onclick = () => run("sample");
  submit.onclick = () => run("file");

  async function run(kind, customText=null) {
    if (kind === "sample") { fileInput.value = ""; preview.textContent = ""; }
    if (kind === "file" && !fileInput.files.length) return;
    clear();
    $("useSample").disabled = $("sample").disabled = fileInput.disabled = submit.disabled = true;
    status.textContent = "Đang ghép lịch sử và chạy Random Forest V2 – F1…";
    try {
      const payload = (kind === "whatif" || kind === "reset") ? new Blob([customText], {type: "text/csv"}) :
        kind === "sample" ? await sampleCSV() : fileInput.files[0];
      const textBody = (kind === "whatif" || kind === "reset") ? customText : await payload.text();
      if (token !== serial) return;
      const response = await fetch(`/forecast/${s.service}`, {
        method: "POST", headers: {"Content-Type": "text/csv"}, body: payload
      });
      const result = await response.json();
      if (token !== serial) return;
      if (!response.ok) throw new Error(result.error);
      if (result.service !== s.service || result.zones.length !== 10 || result.predictions.length !== 10)
        throw new Error("Không đủ kết quả cho 10 vùng.");
      csvResult = result;
      if (kind === "whatif") {
        csvIsWhatIf = true;
      } else {
        if (kind !== "reset") {
          lastCsvText = textBody;
          lastCsvBaseTotal = sumRows(result.predictions, v => v);
        }
        csvIsWhatIf = false;
      }
      const totalPred = sumRows(result.predictions, v => v);
      status.textContent = kind === "whatif"
        ? `Đã chạy lại RF V2 với kịch bản giờ gần nhất (${signed(totalPred - lastCsvBaseTotal, fmt)} lượt so với tệp gốc).`
        : kind === "reset"
          ? "Đã khôi phục kết quả RF V2 từ tệp CSV gốc."
          : kind === "sample"
            ? "Đã chạy Random Forest V2 – F1 với CSV mẫu tháng 6/2023."
            : "Đã tính từ CSV. Độ chính xác trên tệp này chưa được kiểm chứng.";
      $("work").innerHTML = dispatchPanel();
      startPlan(run);
      $("planTitle").focus();
    } catch (e) {
      if (token === serial) fail(e instanceof TypeError || e instanceof SyntaxError
        ? new Error("Không nhận được dự báo. Kiểm tra máy chủ và thử lại.") : e);
    } finally {
      if (token === serial) {
        $("useSample").disabled = $("sample").disabled = fileInput.disabled = false;
        submit.disabled = !fileInput.files.length;
      }
    }
  }
}

function planTime() {
  return csvResult ? csvResult.target : `2023-${pad(s.month)}-${pad(s.day)}T${pad(s.hour)}:00:00-04:00`;
}
function numeric(id, label, value, min, max, step=1) {
  return `<label>${label}<input id="${id}" name="${id}" type="number" min="${min}" max="${max}" step="${step}" required value="${value}" autocomplete="off"></label>`;
}

function shiftStripHtml() {
  if (csvResult || !rows.length) return "";
  const presets = [[8, "08:00 Sáng"], [12, "12:00 Trưa"], [18, "18:00 Cao điểm"], [22, "22:00 Tối"]];
  return `<section class="panel shiftStrip" aria-label="Nhu cầu xe 24 giờ trong ngày">
    <div class="row">
      <div><h2>Nhu cầu xe theo 24 giờ ngày ${date(s.day)}</h2>
      <p id="shiftSummary">Chọn một cột giờ để mở nhanh phương án phân bổ.</p></div>
      <div class="presets" role="group" aria-label="Khung giờ tiêu biểu">
        ${presets.map(([h, label]) => button("preset-" + h, label, "", `data-plan-hour="${h}" class="presetBtn" aria-pressed="${s.hour === h}"`)).join("")}
      </div>
    </div>
    <div id="shiftBars" class="shiftBars"></div>
  </section>`;
}

function renderShiftBars(f) {
  const host = $("shiftBars");
  if (!host || csvResult || !rows.length) return;
  const factor = (f.share / 100) * (1 + f.buffer / 100);
  const hourly = range(24).map(h => {
    const slice = rows.filter(r => r.hour === h);
    const need = slice.reduce((acc, r) => acc + Math.ceil(r.p * factor / f.capacity), 0);
    return {h, need, short: Math.max(0, need - f.available)};
  });
  const peak = hourly.reduce((a, b) => b.need > a.need ? b : a, hourly[0]);
  const shortHours = hourly.filter(x => x.short > 0).length;
  const maxVal = Math.max(peak.need, f.available, 1);
  const capPct = Math.min(100, 100 * f.available / maxVal);
  $("shiftSummary").textContent = shortHours
    ? `${shortHours}/24 giờ vượt tổng ${fmt(f.available)} xe (đỉnh lúc ${pad(peak.h)}:00 cần ${fmt(peak.need)} xe). Chọn cột giờ để lập kế hoạch.`
    : `Đủ ${fmt(f.available)} xe cho cả 24 giờ (đỉnh lúc ${pad(peak.h)}:00 cần ${fmt(peak.need)} xe).`;
  host.innerHTML = `<div class="capLine" style="bottom:${capPct}%"><span>${fmt(f.available)} xe</span></div>` +
    hourly.map(x => `<button type="button" class="hourBar ${x.short ? "isShort" : ""}" data-plan-hour="${x.h}"
      aria-pressed="${x.h === s.hour}" aria-label="${pad(x.h)}:00 cần ${x.need} xe${x.short ? `, thiếu ${x.short} xe` : ""}"
      title="${pad(x.h)}:00: cần ${x.need} xe${x.short ? ` (thiếu ${x.short})` : " (đủ)"}">
      <span class="barTrack"><i style="height:${Math.max(4, 100 * x.need / maxVal)}%"></i></span>
      <span class="barLabel">${pad(x.h)}</span></button>`).join("");
}

function whatIfHtml() {
  if (!csvResult || !lastCsvText) return "";
  return `<details class="whatIf"${csvIsWhatIf ? " open" : ""}>
    <summary>Thử kịch bản giờ gần nhất (What-If trực tiếp với RF V2)</summary>
    <p>Chỉnh số lượt vừa quan sát ở giờ cuối tệp CSV để mô phỏng biến động đột biến (ví dụ mưa hoặc sân bay đông) rồi chạy lại mô hình RF V2.</p>
    <div class="whatIfGrid">${csvResult.zones.map((z, i) => `
      <label for="wi-${z}"><span>${zoneName(z)} (${z})</span>
        <input id="wi-${z}" name="wi-${z}" type="number" min="0" max="1000000" step="1" value="${csvResult.last[i]}" autocomplete="off">
      </label>`).join("")}</div>
    <div class="whatIfActions">
      ${button("rerunWhatIf", "Chạy lại RF V2", "", "class=\"primary\"")}
      ${csvIsWhatIf ? button("resetWhatIf", "Khôi phục tệp gốc") : ""}
    </div>
  </details>`;
}

function dispatchPanel() {
  if (s.mode !== "upload") csvResult = null;
  const f = fleetInputs();
  const stamp = planTime(), time = stamp.slice(11, 16), day = stamp.slice(0, 10).split("-").reverse().join("/");
  dispatchRows = csvResult ? csvResult.zones.map((z, i) => ({z, p: csvResult.predictions[i], last: csvResult.last[i]})) :
    rows.filter(r => r.hour === s.hour).map(r => ({z: r.zone, p: r.p, a: r.a}));
  dispatchRows.sort((a, b) => b.p - a.p || a.z - b.z);
  return `${shiftStripHtml()}<div class="planner">
    <section class="panel settings"><h2>Thông số đội xe</h2>
      <p>Cấu hình tự lưu trên trình duyệt cho từng dịch vụ. Sửa số liệu đội xe để tính lại ngay.</p>
      ${numeric("available", "Tổng xe sẵn sàng", f.available, 0, 1000000)}
      ${numeric("capacity", "Lượt đón mỗi xe trong 1 giờ", f.capacity, 0.1, 100, 0.1)}
      ${numeric("share", "Tỷ lệ nhu cầu muốn phục vụ (%)", f.share, 0.1, 100, 0.1)}
      ${numeric("buffer", "Biên dự phòng cao điểm (%)", f.buffer, 0, 30, 1)}
      <p class="hint">Tăng biên dự phòng (5–15%) giúp giảm rủi ro thiếu xe khi RF V2 dự báo thấp hơn đỉnh thực tế.</p>
      <div id="planError" role="alert"></div>
      <div id="summaryPlan" aria-live="polite" aria-atomic="true"></div>
      ${button("clearCars", "Xóa số xe tại vùng")}
    </section>
    <section class="panel assignment">
      <div class="row"><h2 id="planTitle" tabindex="-1">Phân bổ lúc ${time} ngày ${day}</h2>
        <div class="planActions">
          ${button("copyPlan", icon("copy") + "Sao chép ca", "Sao chép tóm tắt ca điều phối")}
          ${button("printPlan", icon("print") + "In phiếu", "In hoặc lưu PDF phiếu điều phối")}
          ${csvResult ? "" : button("reveal", "Xem thực tế", "", 'aria-pressed="false"')}
        </div></div>
      <p>${services[s.service]}, 10 vùng, ${modelName + (csvResult ? " từ CSV" : "")}. Dự báo ${fmt(sumRows(dispatchRows, r => r.p))} lượt đón. Nhập số xe đang có ở từng vùng.</p>
      <div id="planFeedback" class="feedback" role="status" aria-live="polite"></div>
      <div class="scroll" tabindex="0" role="region" aria-label="Phương án từng vùng">
        <table class="allocation"><thead><tr><th>Vùng đón</th><th>Dự báo</th><th>Xe cần</th><th>Đang có</th><th>Đề xuất</th><th>Đáp ứng</th><th>Điều chuyển</th>
          ${csvResult ? "<th>Giờ trước</th>" : '<th class="observed" hidden>Thực tế</th>'}</tr></thead>
        <tbody>${dispatchRows.map(r => `<tr class="${highlightZone === r.z ? "focusedRow" : ""}"><th scope="row">${zoneName(r.z)}</th><td>${fixed.format(r.p)}</td><td id="need-${r.z}"></td>
          <td><input type="number" name="cars-${r.z}" min="0" max="1000000" step="1" required id="cars-${r.z}" autocomplete="off"
          aria-label="Xe đang có tại ${zoneName(r.z)}" value="${f.current[r.z] ?? 0}"></td>
          <td id="carsPlan-${r.z}"></td><td id="cov-${r.z}" class="covCell"></td><td id="move-${r.z}"></td>${csvResult ? `<td>${fmt(r.last)}</td>` : `<td class="observed" hidden>${fmt(r.a)}${r.a === 0 ? " (gán)" : ""}</td>`}</tr>`).join("")}
        </tbody></table></div>
      <div id="transferBox" class="transferBox"></div>
      <p id="checkPlan" role="status"></p>
      ${whatIfHtml()}
      <p>Xe cần được làm tròn lên theo từng vùng. Khi thiếu xe, chia theo tỷ trọng lượt dự báo và ưu tiên phần dư lớn. Xe dư giữ lại dự phòng.</p>
      <p>Phương án giả định xe có thể đến kịp. Chưa tính quãng đường, xe bận hoặc chi phí di chuyển. Không gửi lệnh cho tài xế.</p>
      ${csvResult ? "<p>Mô hình học tháng 1–4/2023. Chưa xác minh độ chính xác cho kỳ mới.</p>" : ""}
    </section></div>`;
}

function startPlan(rerunCallback=null) {
  const container = document.querySelector(".planner");
  container.addEventListener("input", e => {
    if (e.target.id.startsWith("wi-")) return;
    updatePlan();
  });
  $("clearCars").onclick = () => {
    for (const r of dispatchRows) $("cars-" + r.z).value = 0;
    updatePlan();
  };
  $("copyPlan").onclick = copyPlanSummary;
  $("printPlan").onclick = () => window.print();
  if (!csvResult) {
    $("reveal").onclick = () => {
      const show = $("reveal").getAttribute("aria-pressed") !== "true";
      $("reveal").setAttribute("aria-pressed", show);
      $("reveal").textContent = show ? "Ẩn thực tế" : "Xem thực tế";
      container.querySelectorAll(".observed").forEach(el => el.hidden = !show);
      updatePlan();
    };
  }
  if (csvResult && rerunCallback) {
    const btn = $("rerunWhatIf");
    if (btn) btn.onclick = () => {
      const map = {};
      for (const z of csvResult.zones) {
        const el = $("wi-" + z);
        if (!el.validity.valid || el.value === "") {
          el.setAttribute("aria-invalid", "true");
          el.focus();
          return;
        }
        el.setAttribute("aria-invalid", "false");
        map[z] = Number(el.value);
      }
      const nextCsv = replaceLastHourCounts(lastCsvText, map);
      rerunCallback("whatif", nextCsv);
    };
    const resetBtn = $("resetWhatIf");
    if (resetBtn) resetBtn.onclick = () => rerunCallback("reset", lastCsvText);
  }
  updatePlan();
}

const sumRows = (list, fn) => list.reduce((a, r) => a + fn(r), 0);

function renderTransfers(plan) {
  const box = $("transferBox");
  if (!box) return;
  const moves = buildTransfers(plan);
  if (!moves.length) { box.replaceChildren(); return; }
  box.innerHTML = `<div class="row"><h3>${icon("swap")}Gợi ý luồng điều chuyển (${moves.length} lệnh)</h3></div>
    <ul class="transferList">${moves.map(m => `<li><span>${safe(m.from)}</span><span class="arrow" aria-hidden="true">→</span><span>${safe(m.to)}</span><strong>${fmt(m.cars)} xe</strong></li>`).join("")}</ul>`;
}

async function copyPlanSummary() {
  if (!planResult) return;
  const p = planResult;
  const stamp = planTime();
  const time = stamp.slice(11, 16), day = stamp.slice(0, 10).split("-").reverse().join("/");
  const moves = buildTransfers(p);
  const lines = [
    `PHIẾU ĐIỀU PHỐI ${services[s.service].toUpperCase()} — ${time} ngày ${day} (${modelName})`,
    `Đội xe: ${p.used}/${p.available} xe (dự phòng ${p.reserve}, thiếu ${p.short}) | Năng suất: ${p.capacity} lượt/xe/h | Thị phần: ${p.share}%${p.buffer ? ` | Biên dự phòng: +${p.buffer}%` : ""}`,
    "--- Phân bổ từng vùng ---",
    ...p.zones.map(z => `- ${zoneName(z.z)} (${z.z}): dự báo ${fixed.format(z.p)} | cần ${z.need} | đề xuất ${z.cars} (${z.delta > 0 ? "+" + z.delta : z.delta}) | đáp ứng ${Math.round(z.coverage)}%`),
  ];
  if (moves.length) {
    lines.push("--- Gợi ý điều chuyển ---");
    lines.push(...moves.map(m => `- ${m.from} -> ${m.to}: ${m.cars} xe`));
  }
  const feedback = $("planFeedback");
  try {
    await navigator.clipboard.writeText(lines.join("\n"));
    feedback.textContent = "Đã sao chép tóm tắt ca điều phối vào bộ nhớ tạm.";
  } catch {
    feedback.textContent = "Trình duyệt chặn sao chép tự động. Dùng nút Xuất CSV hoặc In phiếu.";
  }
}

function updatePlan() {
  const f = fleetInputs();
  const inputs = [...document.querySelectorAll(".planner input")].filter(el => !el.id.startsWith("wi-"));
  const invalid = inputs.filter(el => !el.validity.valid);
  for (const el of inputs) el.setAttribute("aria-invalid", String(!el.validity.valid));
  const list = dispatchRows.map(r => ({...r, current: Number($("cars-" + r.z).value)}));
  const stationed = sumRows(list, r => r.current);
  const available = Number($("available").value);
  const error = invalid.length ? "Xe là số nguyên 0–1.000.000; lượt/tỷ lệ từ 0,1–100 (tối đa 1 số lẻ); biên dự phòng 0–30%." :
    stationed > available ? `Đã nhập ${fmt(stationed)} xe tại vùng, vượt tổng ${fmt(available)} xe. Sửa số xe trước khi xuất.` : "";
  $("planError").textContent = error;
  $("export").disabled = Boolean(error);
  $("copyPlan").disabled = Boolean(error);
  $("checkPlan").textContent = "";
  if (error) {
    planResult = null;
    $("summaryPlan").replaceChildren();
    $("transferBox")?.replaceChildren();
    for (const r of list) for (const id of ["need-", "carsPlan-", "cov-", "move-"]) $(id + r.z).textContent = "—";
    return;
  }
  f.available = available;
  f.share = Number($("share").value);
  f.capacity = Number($("capacity").value);
  f.buffer = Number($("buffer").value);
  f.current = Object.fromEntries(list.map(r => [r.z, r.current]));
  persistFleet();
  renderShiftBars(f);
  const plan = distribute(list, available, f.capacity, f.share, f.buffer);
  planResult = plan;
  for (const r of plan.zones) {
    $("need-" + r.z).textContent = fmt(r.need);
    $("carsPlan-" + r.z).textContent = fmt(r.cars);
    const covEl = $("cov-" + r.z);
    const covRound = Math.round(r.coverage);
    covEl.innerHTML = `<span class="covWrap ${covRound < 80 ? "lowCov" : ""}"><span>${covRound}%</span><i><b style="width:${covRound}%"></b></i></span>`;
    const el = $("move-" + r.z);
    el.className = r.delta > 0 ? "bring" : r.delta < 0 ? "release" : "";
    el.textContent = r.delta > 0 ? "Thêm " + fmt(r.delta) : r.delta < 0 ? "Rút " + fmt(-r.delta) : "Giữ nguyên";
  }
  renderTransfers(plan);
  const pct = plan.target ? 100 * (1 - plan.unmet / plan.target) : 100;
  $("summaryPlan").innerHTML = `<div class="row"><strong>${fmt(plan.used)} / ${fmt(plan.available)} xe</strong> đã phân bổ</div>
    <div class="usage"><b style="width:${plan.used / (plan.available || 1) * 100}%"></b></div>
    <div class="row"><span>Mục tiêu lượt đón${plan.buffer ? ` (+${plan.buffer}%)` : ""}</span><strong>${fmt(plan.target)}</strong></div>
    <div class="row"><span>Xe cần theo vùng</span><strong>${fmt(plan.need)}</strong></div>
    <div class="row"><span>Chưa phân công ban đầu</span><strong>${fmt(available - stationed)}</strong></div>
    <p class="${plan.short ? "warning" : "enough"}">${plan.short ? `Thiếu ${fmt(plan.short)} xe. Năng lực ước tính đáp ứng ${fmt(pct)}% mục tiêu.` : `Đủ xe theo giả định. Còn ${fmt(plan.reserve)} xe dự phòng.`}</p>`;
  if ($("reveal")?.getAttribute("aria-pressed") === "true") {
    const gap = sumRows(plan.zones, r => Math.max(0, r.a * plan.share / 100 - r.cars * plan.capacity));
    $("checkPlan").textContent = `Thực tế ghi nhận ${fmt(sumRows(list, r => r.a))} lượt. Với cùng giả định thị phần, phương án còn thiếu năng lực cho khoảng ${fmt(gap)} lượt. Thực tế chỉ dùng để đối chiếu.`;
  }
}

function exportPlan() {
  if (!planResult) return;
  const p = planResult;
  const table = [["source", "target_hour", "service", "model", "zone_id", "zone", "forecast", "share_pct", "pickups_per_car", "available_total", "reserve_total", "target", "needed", "current", "assigned", "change", "unmet", "csv_sha256", "buffer_pct", "coverage_pct"],
    ...p.zones.map(r => [s.mode, planTime(), s.service, modelName, r.z, zoneName(r.z), r.p, p.share, p.capacity, p.available, p.reserve, r.target, r.need, r.current, r.cars, r.delta, r.unmet, csvResult?.sha256 || "", p.buffer, Number(r.coverage.toFixed(2))])];
  saveBlob(new Blob(["\uFEFF", table.map(r => r.join(",")).join("\r\n")], {type: "text/csv;charset=utf-8"}),
    `dieuphoi_${s.service}_${planTime().slice(0, 13)}_${s.mode}.csv`);
}
