const $ = (id) => document.getElementById(id);
const el = (parent, tag, text, cls) => {
  const e = document.createElement(tag);
  e.textContent = text || "";
  e.className = cls || "";
  parent.append(e);
  return e;
};
let data,
  records = [],
  running = false;
const pct = (v) => (v * 100).toFixed(1) + "%";
function plot(values) {
  $("scores").replaceChildren();
  data.labels
    .map((s, i) => [s, values[i]])
    .sort((a, b) => b[1] - a[1])
    .forEach(([label, v], i) => {
      const row = el($("scores"), "div", "", "score");
      el(row, "span", label);
      el(row, "b", v == null ? "—" : pct(v));
      const bar = el(el($("scores"), "div", "", "track"), "div");
      bar.style.width = (v || 0) * 100 + "%";
      if (!i) bar.style.background = "#048371";
    });
}
function matrix(name) {
  $("matrix").replaceChildren();
  const table = el($("matrix"), "table"),
    head = el(table, "tr");
  el(head, "td", "");
  data.labels.forEach((s, i) => (el(head, "td", String(i + 1)).title = s));
  data.models[name].matrix.forEach((line, i) => {
    const row = el(table, "tr");
    el(row, "td", i + 1 + " " + data.labels[i]);
    line.forEach((v, j) => {
      const cell = el(row, "td", String(v));
      cell.style.background =
        (i === j ? "rgba(20,170,136," : "rgba(247,127,66,") +
        (v ? Math.min(0.8, 0.16 + v / 70) : 0.04) +
        ")";
      cell.title = data.labels[i] + " → " + data.labels[j];
    });
  });
}
function metrics() {
  const models = Object.entries(data.models).sort(
    (a, b) => b[1].macro_f1 - a[1].macro_f1,
  );
  for (const [key, value] of [
    [tr("Eğitim", "Training"), tr("1.223", "1,223")],
    [tr("Doğrulama", "Validation"), "216"],
    ["Test", "360"],
    [tr("En yüksek makro F1", "Best macro F1"), pct(models[0][1].macro_f1)],
  ]) {
    const box = el($("stats"), "div", key);
    el(box, "strong", value);
  }
  const head = el($("models"), "div", "", "method");
  ["Model", tr("Doğruluk", "Accuracy"), tr("Makro F1", "Macro F1")].forEach(
    (v) => el(head, "b", v),
  );
  for (const [name, m] of models) {
    const row = el($("models"), "button", "", "method");
    [name, pct(m.accuracy), pct(m.macro_f1)].forEach((v) => el(row, "span", v));
    row.onclick = () => {
      document
        .querySelectorAll(".method")
        .forEach((e) => e.classList.remove("picked"));
      row.classList.add("picked");
      matrix(name);
    };
    if (name === "TextureNet") row.click();
  }
  data.history.forEach((h) => {
    const bar = el($("curve"), "div", h.epoch);
    bar.style.height = pct(h.accuracy);
    bar.title = pct(h.accuracy);
  });
  const best = data.history.reduce((a, b) =>
    a.accuracy >= b.accuracy ? a : b,
  );
  $("epoch").textContent =
    tr("En iyi tur ", "Best epoch ") +
    best.epoch +
    " · " +
    pct(best.accuracy) +
    tr(
      " doğrulama doğruluğu. İnceleme ekranı bu ağırlıkları kullanır.",
      " validation accuracy. Inspection uses these weights.",
    );
}
async function analyze(files, sampleName = null) {
  if (!files.length || running || !data) return;
  running = true;
  let fails = [];
  for (const f of files.slice(0, 20)) {
    $("status").textContent = tr("Analiz ediliyor · ", "Analyzing · ") + f.name;
    try {
      const form = new FormData();
      form.append("file", f);
      const res = await fetch("/api/analyze", { method: "POST", body: form }),
        o = await res.json();
      if (!res.ok) throw Error(o.detail);
      for (const k of ["base", "cam"]) {
        $(k).src = k === "base" ? o.original : o.cam;
        $(k).hidden = false;
      }
      $("empty").hidden = $("empty2").hidden = true;
      $("resolution").textContent = o.shape.join(" × ") + " → 96 × 96";
      $("result").textContent = data.labels[o.top];
      plot(o.scores);
      $("warning").textContent =
        (o.flat
          ? tr(
              "Çok düşük kontrast. Tahmini kullanmayın. ",
              "Low contrast. Disregard prediction. ",
            )
          : "") +
        tr(
          "Skorlar kalibre edilmemiş softmax değerleridir.",
          "Uncalibrated softmax scores.",
        );
      const row = document.createElement("div");
      row.className = "entry";
      $("log").prepend(row);
      [f.name, data.labels[o.top], pct(o.scores[o.top])].forEach((s) =>
        el(row, "span", s),
      );
      const delta = showPrediction(o);
      offerTruth(sampleName, o);
      records.push([
        f.name,
        data.classes[o.top],
        ...o.scores,
        data.classes[o.svm],
        JSON.stringify(o.boxes),
        delta,
        refs?.limit ?? "",
        new Date().toISOString(),
      ]);
      $("csv").disabled = false;
      $("status").textContent =
        f.name +
        " · " +
        records.length +
        tr(" görüntü işlendi", " images processed");
    } catch (e) {
      fails.push(f.name + " · " + e.message);
    }
  }
  if (fails.length) $("status").textContent = fails.join(" / ");
  running = false;
}
function populate(names) {
  if (!names.length) return;
  $("download").hidden = true;
  $("sample").hidden = false;
  el(
    $("sample"),
    "option",
    tr("Test görüntüsü seç", "Select test image"),
  ).value = "";
  names.forEach((n) => el($("sample"), "option", n));
}
$("load").onclick = () => $("file").click();
$("file").onchange = (e) => {
  analyze([...e.target.files]);
  e.target.value = "";
};
document.ondragover = (e) => e.preventDefault();
document.ondrop = (e) => {
  e.preventDefault();
  analyze([...e.dataTransfer.files]);
};
$("download").onclick = async () => {
  $("download").disabled = true;
  $("status").textContent = tr(
    "Kaggle · NEU-DET indiriliyor (26,4 MB)…",
    "Downloading NEU-DET (26.4 MB)…",
  );
  try {
    let r = await fetch("/api/download", { method: "POST" }),
      o = await r.json();
    if (!r.ok) throw Error(o.detail);
    populate(o);
    $("status").textContent = tr(
      "360 test görüntüsünden birini seçin.",
      "Choose one of 360 test images.",
    );
  } catch (e) {
    $("status").textContent = e.message;
  } finally {
    $("download").disabled = false;
  }
};
$("sample").onchange = async (e) => {
  const n = e.target.value;
  if (n) {
    const res = await fetch("/api/sample/" + encodeURIComponent(n));
    await analyze([new File([await res.blob()], n)], n);
  }
};
$("csv").onclick = () => {
  const a = document.createElement("a");
  a.download = "defectvision.csv";
  a.href = URL.createObjectURL(
    new Blob(
      [
        [
          "file",
          "class",
          ...data.classes,
          "svm",
          "boxes",
          "distance",
          "threshold",
          "timestamp",
        ].join(",") +
          "\n" +
          records
            .map((row) =>
              row
                .map(
                  (v) =>
                    '"' +
                    String(v)
                      .replace(/^[\s]*[=+@-]/, (m) => "'" + m)
                      .replaceAll('"', '""') +
                    '"',
                )
                .join(","),
            )
            .join("\n"),
      ],
      { type: "text/csv" },
    ),
  );
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1500);
};
$("print").onclick = () => window.print();
$("clear").onclick = () => {
  records = [];
  $("log").replaceChildren();
  $("csv").disabled = true;
  $("status").textContent = tr(
    "Kayıt listesi temizlendi.",
    "Session log cleared.",
  );
};
for (const id of ["bench", "inspect"])
  $(id).onclick = () => {
    stopCamera();
    $("archive").hidden = true;
    $("daily").classList.remove("active");
    const b = id === "bench";
    $("studio").hidden = b;
    $("metrics").hidden = !b;
    $("title").textContent = b
      ? tr("Model karşılaştırması", "Benchmark")
      : tr("Yüzey incelemesi", "Surface inspection");
    $("bench").classList.toggle("active", b);
    $("inspect").classList.toggle("active", !b);
  };
fetch("/api/results")
  .then((r) => r.json())
  .then((d) => {
    data = d;
    if (en)
      data.labels = [
        "Crazing",
        "Inclusion",
        "Patches",
        "Pitted surface",
        "Rolled-in scale",
        "Scratches",
      ];
    initExtras();
    metrics();
    plot([]);
    return fetch("/api/samples");
  })
  .then((r) => r.json())
  .then(populate)
  .catch(
    () =>
      ($("status").textContent = tr(
        "Sunucu bağlantısını kontrol edin.",
        "Check the server connection.",
      )),
  );
