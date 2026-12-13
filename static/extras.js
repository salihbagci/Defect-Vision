const en = localStorage.getItem("dvLang") === "en";
const tr = (a, b) => (en ? b : a);
let stream,
  timer,
  refs = null,
  current = null;
const now = () => {
  const d = new Date();
  return new Date(+d - d.getTimezoneOffset() * 60000)
    .toISOString()
    .slice(0, 10);
};
function statsFor(day) {
  return (
    JSON.parse(localStorage.getItem("dv2:" + day) || "null") || {
      counts: Array(6).fill(0),
      agree: 0,
      boxes: 0,
    }
  );
}
function dailyStats() {
  const d = statsFor($("date").value),
    n = d.counts.reduce((a, b) => a + b, 0);
  $("totals").replaceChildren();
  $("distribution").replaceChildren();
  for (const [k, v] of [
    [tr("İnceleme", "Inspections"), n],
    [tr("Model uyumu", "Agreement"), n ? pct(d.agree / n) : "—"],
    [tr("Kutu", "Boxes"), d.boxes],
  ]) {
    const e = el($("totals"), "div", k);
    el(e, "strong", String(v));
  }
  d.counts.forEach((v, i) => {
    const row = el($("distribution"), "div", "", "score");
    el(row, "span", data.labels[i]);
    el(row, "b", String(v));
    const bar = el(el($("distribution"), "div", "", "track"), "div");
    bar.style.width = pct(v / (n || 1));
    bar.style.background = "#00816f";
  });
}
function showPrediction(o) {
  current = o;
  const d = statsFor(now());
  d.counts[o.top]++;
  d.agree += Number(o.top === o.svm);
  d.boxes += o.boxes.length;
  localStorage.setItem("dv2:" + now(), JSON.stringify(d));
  $("against").textContent =
    "HOG-SVM · " +
    data.labels[o.svm] +
    "　" +
    (o.svm === o.top
      ? tr("✓ Uyumlu", "✓ Match")
      : tr("△ Farklı tahmin", "△ Disagreement"));
  $("marks").replaceChildren();
  const labels = [];
  for (const [i, [s, c, x, y, r, b]] of o.boxes.entries()) {
    const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
    const left = Math.min(x * 448, 420),
      top = Math.min(y * 448, 422);
    g.innerHTML =
      '<rect fill="none" stroke="#00ffcc" stroke-width="3" x="' +
      x * 448 +
      '" y="' +
      y * 448 +
      '" width="' +
      (r - x) * 448 +
      '" height="' +
      (b - y) * 448 +
      '"/><rect x="' +
      left +
      '" y="' +
      top +
      '" fill="#00ffcc" width="27" height="23"/><text x="' +
      (left + 4) +
      '" y="' +
      (top + 17) +
      '" font-weight="bold">' +
      (i + 1) +
      "</text>";
    $("marks").append(g);
    labels.push(i + 1 + " · " + data.labels[c] + " " + pct(s));
  }
  $("boxList").textContent =
    tr("Deneysel tespit · ", "Experimental detection · ") +
    (labels.join("   /   ") ||
      tr(
        "Eşiği geçen kutu yok. Bu, yüzeyin sağlam olduğunu göstermez.",
        "No box above threshold. This does not imply a clean surface.",
      ));
  return deviation();
}
const distance = (a, b) =>
  Math.max(0, 1 - a.reduce((sum, v, i) => sum + v * b[i], 0));
function deviation() {
  $("deviation").textContent = "";
  if (!refs || !current) return "";
  const v = Math.min(...refs.bank.map((b) => distance(b, current.embedding)));
  $("deviation").textContent =
    (v > refs.limit
      ? tr("Referans dışı", "Outlier")
      : tr("Referansa yakın", "Near reference")) +
    " · " +
    v.toFixed(4) +
    " / " +
    refs.limit.toFixed(4) +
    tr(" eşik · Deneysel", " threshold · Experimental");
  return v;
}
async function fitReferences(files) {
  if (files.length < 5 || files.length > 30)
    return alert(
      tr(
        "Aynı koşullarda çekilmiş 5–30 sağlam yüzey seçin.",
        "Choose 5–30 clean surfaces under matching conditions.",
      ),
    );
  const bank = [];
  $("ref").disabled = true;
  try {
    for (const file of files) {
      const body = new FormData();
      body.append("file", file);
      const r = await fetch("/api/analyze", { method: "POST", body }),
        o = await r.json();
      if (!r.ok || o.flat || bank.some((x) => distance(x, o.embedding) < 1e-6))
        throw Error(
          tr(
            "Düşük kontrastlı, tekrarlı veya geçersiz referans",
            "Flat, duplicate or invalid reference",
          ),
        );
      bank.push(o.embedding);
    }
    const scores = bank
      .map((a, i) =>
        Math.min(...bank.map((b, j) => (i === j ? Infinity : distance(a, b)))),
      )
      .sort((a, b) => a - b);
    refs = { bank, limit: scores[Math.ceil(0.95 * bank.length) - 1] };
    $("refInfo").hidden = $("forget").hidden = false;
    $("refInfo").textContent =
      bank.length +
      tr(
        " referans · En yakın komşu için kosinüs uzaklığı, %95 eşiği. Yalnızca bu sekmede geçerli. Kabul kararı vermez.",
        " references · Nearest-neighbor cosine distance, 95th percentile. Tab only. No acceptance decision.",
      );
    deviation();
  } catch (e) {
    alert(e.message);
  } finally {
    $("ref").disabled = false;
  }
}
function stopCamera() {
  clearInterval(timer);
  timer = null;
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  $("video").srcObject = null;
  $("live").hidden = true;
  $("auto").textContent = tr("3 sn aralıkla", "Every 3 s");
}
function snapshot() {
  const v = $("video");
  if (!v.videoWidth || running || !stream) return;
  const c = document.createElement("canvas");
  c.width = c.height = Math.min(v.videoWidth, v.videoHeight, 1024);
  const side = Math.min(v.videoWidth, v.videoHeight);
  c.getContext("2d").drawImage(
    v,
    (v.videoWidth - side) / 2,
    (v.videoHeight - side) / 2,
    side,
    side,
    0,
    0,
    c.width,
    c.height,
  );
  c.toBlob((blob) => {
    if (blob && stream)
      analyze([
        new File([blob, "cam-" + Date.now() + ".jpg"], { type: "image/jpeg" }),
      ]);
  }, "image/jpeg");
}
function initExtras() {
  $("date").value = now();
  $("date").onchange = dailyStats;
  $("eraseDay").onclick = () => {
    if (confirm(tr("Günün sayıları silinsin mi?", "Clear daily counters?"))) {
      localStorage.removeItem("dv2:" + $("date").value);
      dailyStats();
    }
  };
  $("daily").onclick = () => {
    stopCamera();
    $("inspect").classList.remove("active");
    $("bench").classList.remove("active");
    $("daily").classList.add("active");
    $("studio").hidden = $("metrics").hidden = true;
    $("archive").hidden = false;
    $("title").textContent = tr("Günlük incelemeler", "Daily inspections");
    dailyStats();
  };
  $("camera").onclick = async () => {
    stopCamera();
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: true,
        audio: false,
      });
      $("video").srcObject = stream;
      $("live").hidden = false;
    } catch {
      $("status").textContent = tr(
        "Kamera açılamadı. Tarayıcı izinlerini kontrol edin.",
        "Camera unavailable. Check browser permissions.",
      );
    }
  };
  $("stop").onclick = stopCamera;
  addEventListener("pagehide", stopCamera);
  $("snap").onclick = snapshot;
  $("auto").onclick = () => {
    if (timer) {
      clearInterval(timer);
      timer = null;
      $("auto").textContent = tr("3 sn aralıkla", "Every 3 s");
    } else {
      snapshot();
      timer = setInterval(snapshot, 3000);
      $("auto").textContent = tr("Duraklat", "Pause");
    }
  };
  $("ref").onclick = () => $("refFiles").click();
  $("refFiles").onchange = (e) => {
    fitReferences([...e.target.files]);
    e.target.value = "";
  };
  $("forget").onclick = () => {
    refs = null;
    $("forget").hidden = $("refInfo").hidden = true;
    deviation();
  };
  const m = data.detection;
  $("detMetrics").textContent =
    tr("Deneysel kutu tespiti", "Experimental box detection") +
    " · IoU ≥ 0.50　 Precision " +
    pct(m.precision) +
    "　 Recall " +
    pct(m.recall) +
    "　 F1 " +
    pct(m.f1);
  $("language").onclick = () => {
    localStorage.setItem("dvLang", en ? "tr" : "en");
    location.reload();
  };
}
if (en) {
  document.documentElement.lang = "en";
  const translations = {
    "Yüzey laboratuvarı": "Surface lab",
    İnceleme: "Inspect",
    "Model karşılaştırması": "Benchmark",
    Günlük: "Daily",
    "SICAK HADDELENMİŞ ÇELİK": "HOT-ROLLED STEEL",
    "Yüzey incelemesi": "Surface inspection",
    Yazdır: "Print",
    "Görüntü seç": "Choose images",
    "Test örneklerini indir": "Download samples",
    Kamera: "Camera",
    "Sağlam referanslar": "Clean references",
    "CSV indir": "Export CSV",
    "Referansları sil": "Clear references",
    "Kareyi analiz et": "Capture",
    "3 sn aralıkla": "Every 3 s",
    Kapat: "Close",
    "Bir yüzey görüntüsü seçin veya NEU-DET örneklerini kaynağından indirin.":
      "Choose a surface image or download NEU-DET examples.",
    "Görüntü analizi": "Image analysis",
    "KUSUR KUTULARI": "DEFECT BOXES",
    "Görseli buraya sürükleyin": "Drop image here",
    "Aktivasyon haritası": "Activation map",
    "Sıcak renkler, seçilen sınıfın skoruna pozitif katkı veren bölgeleri gösterir. Harita kusurun kesin sınırlarını vermez.":
      "Warm colors show positive contributions to the predicted class score. The map does not outline defects.",
    "6 SINIF": "6 CLASSES",
    "Analiz bekleniyor": "Ready to inspect",
    "Skorlar kalibre edilmemiş softmax değerleridir.":
      "Uncalibrated softmax scores.",
    "Oturum kayıtları": "Session log",
    Temizle: "Clear",
    "Test performansı": "Test performance",
    "Bir satır seçerek ilgili hata matrisini inceleyin.":
      "Choose a row to inspect its confusion matrix.",
    "Hata matrisi": "Confusion matrix",
    "Satır gerçek sınıfı, sütun tahmini gösterir.":
      "Rows show actual classes. Columns show predictions.",
    "doğrulama doğruluğu": "validation accuracy",
    "Günü sil": "Delete day",
    "Bu tarayıcıda yalnızca sayılar saklanır. Her analiz bir kayıt oluşturur.":
      "Only counters persist in this browser. Each analysis adds one record.",
    "Sınıf dağılımı": "Class breakdown",
    YEREL: "LOCAL",
  };
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const t = walker.currentNode;
    if (t.parentElement.tagName === "SCRIPT") continue;
    for (const [a, b] of Object.entries(translations))
      t.nodeValue = t.nodeValue.replace(a, b);
  }
  document.title = "DefectVision • Surface lab";
  document.querySelector("footer").textContent =
    "Research demo · No clean class. All inputs receive a defect label. Do not use for acceptance decisions.";
  document.getElementById("language").textContent = "TR";
  document.getElementById("base").alt = "Input";
  document.getElementById("cam").alt = "Activation map";
}
function offerTruth(name, output) {
  const button = $("truth"),
    label = $("truthLabel");
  button.hidden = !name;
  label.hidden = true;
  button.disabled = false;
  const title = tr("Etiket kutularını göster", "Show annotated boxes");
  button.textContent = title;
  button.onclick = async () => {
    if (!label.hidden) {
      $("marks")
        .querySelectorAll(".truth")
        .forEach((node) => node.remove());
      label.hidden = true;
      button.textContent = title;
      return;
    }
    button.disabled = true;
    try {
      const response = await fetch(
        "/api/reference/" + encodeURIComponent(name),
      );
      if (!response.ok) throw Error();
      const rows = await response.json();
      if (output !== current) return;
      for (const [k, x, y, r, b] of rows) {
        const rect = document.createElementNS(
          "http://www.w3.org/2000/svg",
          "rect",
        );
        for (const [key, value] of Object.entries({
          class: "truth",
          x: x * 448,
          y: y * 448,
          width: (r - x) * 448,
          height: (b - y) * 448,
          fill: "none",
          stroke: "#ffbd32",
          "stroke-width": 4,
          "stroke-dasharray": "9 5",
        }))
          rect.setAttribute(key, value);
        $("marks").append(rect);
      }
      label.hidden = false;
      label.textContent =
        tr(
          "Yeşil tahmin · Sarı veri seti etiketi — ",
          "Green prediction · Yellow dataset annotation — ",
        ) + rows.map((row) => data.labels[row[0]]).join(", ");
      button.textContent = tr("Etiketleri gizle", "Hide annotations");
    } catch {
      if (current === output)
        button.textContent = tr("Etiket bulunamadı", "Annotation unavailable");
    } finally {
      button.disabled = false;
    }
  };
}
