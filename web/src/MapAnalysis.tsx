import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import "./map.css";

type Bounds = [number, number, number, number];
type Mode = "pixel" | "tile";
type Layer = "first-rgb" | "first-mask" | "second-rgb" | "second-mask" | "change";
type AreaClass = { id: string; label: string; color: string; hectares: number };
type Scene = {
  scene: string; acquired: string; clear_fraction: number; mapped_fraction: number;
  rgb: string; mask: string; classes: AreaClass[];
};
type Transition = { before: string; after: string; before_label: string; after_label: string; hectares: number };
type Comparison = {
  common_fraction: number; changed_fraction: number; changed_hectares: number; mask: string;
  transitions: Transition[]; csv: string; geojson: { type: "FeatureCollection"; features: unknown[] };
};
type Analysis = { bbox: Bounds; mode: Mode; width: number; height: number; scenes: Scene[]; comparison?: Comparison };
type ModelReport = {
  test: { macro_iou: number; pixel_accuracy: number; class_iou: Record<string, number | null> };
  areas: { train: unknown[]; validation: unknown[]; test: { region: string }[] };
};
type Overlay = { bbox: Bounds; url: string; label: string };

const backend = (import.meta.env.VITE_ANALYSIS_API_URL ?? "").replace(/\/$/, "");
const tileUrl = import.meta.env.VITE_BASEMAP_TILES || "https://tile.openstreetmap.org/{z}/{x}/{y}.png";
const tileAttribution = import.meta.env.VITE_BASEMAP_ATTRIBUTION ||
  '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors';
const initial: Bounds = [27.134, 38.427, 27.166, 38.452];
const presets: { name: string; bounds: Bounds }[] = [
  { name: "İzmir Körfezi", bounds: initial },
  { name: "Mogan Gölü", bounds: [32.782, 39.731, 32.815, 39.752] },
  { name: "Manavgat", bounds: [31.402, 36.849, 31.437, 36.874] },
];
const names = ["Batı", "Güney", "Doğu", "Kuzey"];
const coverLabels: Record<string, string> = {
  tree: "Ağaç örtüsü", low_veg: "Çalı ve ot", crop: "Tarım alanı",
  built: "Yapılaşmış alan", bare: "Çıplak zemin", water: "Su",
};
const percent = new Intl.NumberFormat("tr-TR", { style: "percent", maximumFractionDigits: 1 });
const number = new Intl.NumberFormat("tr-TR", { maximumFractionDigits: 2 });
const dates = new Intl.DateTimeFormat("tr-TR", { dateStyle: "medium", timeZone: "UTC" });
const today = new Date().toISOString().slice(0, 10);

function leafletBounds([west, south, east, north]: Bounds): L.LatLngBoundsExpression {
  return [[south, west], [north, east]];
}

function validBounds([west, south, east, north]: Bounds) {
  return west > -180 && west < east && east < 180 && south >= -56 && south < north && north <= 75;
}

function MapCanvas({ bounds, centerOn, drawing, drawCorner, onPoint, overlay }: {
  bounds: Bounds; centerOn: Bounds; drawing: boolean; drawCorner: L.LatLng | null;
  onPoint: (point: L.LatLng) => void; overlay?: Overlay;
}) {
  const surface = useRef<HTMLDivElement>(null);
  const map = useRef<L.Map>(null);

  useEffect(() => {
    if (!surface.current) return;
    const current = L.map(surface.current, { scrollWheelZoom: false, zoomSnap: 0.5, maxBoundsViscosity: 1 });
    map.current = current;
    L.tileLayer(tileUrl, {
      attribution: tileAttribution,
      maxZoom: 19, noWrap: true,
    }).addTo(current);
    L.control.scale({ imperial: false }).addTo(current);
    current.fitBounds(leafletBounds(initial), { padding: [45, 45], maxZoom: 15 });
    const observer = new ResizeObserver(() => current.invalidateSize());
    observer.observe(surface.current);
    return () => {
      observer.disconnect();
      current.remove();
      map.current = null;
    };
  }, []);

  const fitBounds = overlay?.bbox ?? centerOn;
  useEffect(() => {
    if (!validBounds(fitBounds) || !map.current) return;
    map.current.invalidateSize();
    map.current.fitBounds(leafletBounds(fitBounds), { padding: [34, 34], maxZoom: 16 });
  }, [fitBounds]);

  useEffect(() => {
    if (!map.current || !validBounds(bounds)) return;
    const outline = L.rectangle(leafletBounds(bounds), {
      color: "#196452", weight: 2, fillOpacity: overlay ? 0 : 0.14, interactive: false,
    }).addTo(map.current);
    return () => { outline.remove(); };
  }, [bounds, overlay]);

  useEffect(() => {
    if (!map.current || !overlay) return;
    const image = L.imageOverlay(overlay.url, leafletBounds(overlay.bbox), { alt: overlay.label, className: "analysis-raster" });
    image.addTo(map.current);
    return () => { image.remove(); };
  }, [overlay]);

  useEffect(() => {
    if (!map.current || !drawCorner) return;
    const corner = L.circleMarker(drawCorner, { radius: 5, color: "#176952", fillOpacity: 1, interactive: false }).addTo(map.current);
    return () => { corner.remove(); };
  }, [drawCorner]);

  useEffect(() => {
    const current = map.current;
    if (!current || !drawing) return;
    function click(event: L.LeafletMouseEvent) { onPoint(event.latlng); }
    current.on("click", click);
    return () => { current.off("click", click); };
  }, [drawing, onPoint]);

  return <div className={drawing ? "map-surface drawing" : "map-surface"} ref={surface} role="region" aria-label="Alan seçim haritası" />;
}

function save(contents: string, name: string, type: string) {
  const file = URL.createObjectURL(new Blob([contents], { type }));
  const link = document.createElement("a");
  link.href = file;
  link.download = name;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(file), 1000);
}

function LayerResults({ result, layer }: { result: Analysis; layer: Layer }) {
  const first = result.scenes[0];
  const focus = layer.startsWith("second") ? result.scenes[1] : first;
  const comparison = result.comparison;
  const tag = result.scenes.map((scene) => scene.acquired.slice(0, 10)).join("_");

  return (
    <div className="map-results">
      <div className="scene-summary">
        {result.scenes.map((scene, i) => (
          <article className="panel scene-card" key={scene.scene}>
            <h2>{result.scenes.length > 1 ? (i === 0 ? "İlk görüntü" : "Son görüntü") : "Uydu görüntüsü"}</h2>
            <time dateTime={scene.acquired}>{dates.format(new Date(scene.acquired))}</time>
            <p>{percent.format(scene.clear_fraction)} açık piksel · {percent.format(scene.mapped_fraction)} sınıflandırılmış</p>
            <code>{scene.scene}</code>
          </article>
        ))}
      </div>
      {comparison && layer === "change" ? (
        <section className="panel change-panel" aria-labelledby="change-title">
          <h2 id="change-title">Tahmini değişim</h2>
          <div className="change-stats">
            <div><strong>{percent.format(comparison.common_fraction)}</strong><span>Ortak açık alan</span></div>
            <div><strong>{percent.format(comparison.changed_fraction)}</strong><span>Ortak alanda sınıf farkı</span></div>
            <div><strong>{number.format(comparison.changed_hectares)} ha</strong><span>Tahmini fark alanı</span></div>
          </div>
          <p className="geo-note">Turuncu piksellerde sınıf tahmini değişti. Gri piksellerde aynı kaldı. Bulut, gölge ve veri boşlukları sayılmadı. Mevsim ve model hataları da sınıf farkı yaratabilir.</p>
          <div className="actions">
            <button type="button" className="button secondary" onClick={() => save(JSON.stringify(comparison.geojson), `degisim_${tag}.geojson`, "application/geo+json")}>GeoJSON indir</button>
            <button type="button" className="button secondary" onClick={() => save("\uFEFF" + comparison.csv, `degisim_${tag}.csv`, "text/csv;charset=utf-8")}>CSV indir</button>
          </div>
          {comparison.transitions.length ? (
            <table className="stats-table">
              <thead><tr><th scope="col">Önce</th><th scope="col">Sonra</th><th scope="col">Alan (ha)</th></tr></thead>
              <tbody>{comparison.transitions.map((row) => (
                <tr key={`${row.before}-${row.after}`}><td>{row.before_label}</td><td>{row.after_label}</td><td>{number.format(row.hectares)}</td></tr>
              ))}</tbody>
            </table>
          ) : <p className="geo-note">Ortak alanda sınıf farkı bulunmadı.</p>}
        </section>
      ) : (
        <section className="panel change-panel" aria-labelledby="classes-title">
          <h2 id="classes-title">Arazi sınıfları</h2>
          {focus.classes.length ? <ul className="class-list">{focus.classes.map((row) => (
            <li key={row.id}><span className="geo-swatch" style={{ background: row.color }} /><span>{row.label}</span><strong>{number.format(row.hectares)} ha</strong></li>
          ))}</ul> : <p className="geo-note">Bu görüntüde sınıflandırılabilecek karo bulunamadı.</p>}
        </section>
      )}
    </div>
  );
}

export default function MapAnalysis() {
  const [boundsInputs, setBoundsInputs] = useState(initial.map(String));
  const [centerOn, setCenterOn] = useState(initial);
  const [drawing, setDrawing] = useState(false);
  const [corner, setCorner] = useState<L.LatLng | null>(null);
  const [mode, setMode] = useState<Mode>("pixel");
  const [first, setFirst] = useState("2021-07-16");
  const [second, setSecond] = useState("2024-07-16");
  const [pair, setPair] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<Analysis>();
  const [layer, setLayer] = useState<Layer>("first-rgb");
  const [report, setReport] = useState<ModelReport>();
  const pending = useRef<AbortController>(null);
  const bounds = boundsInputs.map((value) => value.trim() ? Number(value.replace(",", ".")) : NaN) as Bounds;

  useEffect(() => {
    const controller = new AbortController();
    fetch(`${backend}/api/model`, { signal: controller.signal })
      .then(async (response) => { if (response.ok) setReport(await response.json()); })
      .catch(() => {});
    return () => { controller.abort(); pending.current?.abort(); };
  }, []);

  function editBounds(next: Bounds) {
    setBoundsInputs(next.map(String));
    setCenterOn(next);
    setResult(undefined);
    setError("");
  }

  function onPoint(point: L.LatLng) {
    if (!corner) { setCorner(point); return; }
    editBounds([
      Math.min(corner.lng, point.lng), Math.min(corner.lat, point.lat),
      Math.max(corner.lng, point.lng), Math.max(corner.lat, point.lat),
    ].map((value) => Number(value.toFixed(6))) as Bounds);
    setCorner(null);
    setDrawing(false);
  }

  async function analyze(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (pending.current) return;
    if (!validBounds(bounds)) { setError("Dört geçerli koordinat seç."); return; }
    if (pair && second <= first) { setError("İkinci tarih ilk tarihten sonra olmalı."); return; }
    const controller = new AbortController();
    pending.current = controller;
    setError("");
    setResult(undefined);
    setDrawing(false);
    setCorner(null);
    setCenterOn(bounds);
    setBusy(true);
    try {
      const response = await fetch(`${backend}/api/analyze`, {
        method: "POST", headers: { "Content-Type": "application/json" }, signal: controller.signal,
        body: JSON.stringify({ bbox: bounds, first, second: pair ? second : null, mode }),
      });
      const payload = await response.json();
      if (!response.ok) {
        const detail = typeof payload.detail === "string" ? payload.detail : payload.detail?.[0]?.msg;
        throw new Error(detail?.replace(/^Value error, /, "") ?? "Analiz tamamlanamadı.");
      }
      setResult(payload);
      setLayer(payload.comparison ? "change" : "first-mask");
    } catch (issue) {
      if (!controller.signal.aborted) {
        setError(issue instanceof Error && !(issue instanceof TypeError || issue instanceof SyntaxError)
          ? issue.message : "Analiz sunucusuna bağlanılamadı. Sunucunun çalıştığını kontrol et.");
      }
    } finally {
      pending.current = null;
      if (!controller.signal.aborted) setBusy(false);
    }
  }

  const layers: [Layer, string, string][] = result ? [
    ["first-rgb", result.comparison ? "İlk uydu görüntüsü" : "Uydu görüntüsü", result.scenes[0].rgb],
    ["first-mask", result.comparison ? "İlk arazi haritası" : "Arazi haritası", result.scenes[0].mask],
  ] : [];
  if (result?.comparison) {
    layers.push(["second-rgb", "Son uydu görüntüsü", result.scenes[1].rgb],
      ["second-mask", "Son arazi haritası", result.scenes[1].mask], ["change", "Değişim", result.comparison.mask]);
  }
  const activeLayer = layers.find(([id]) => id === layer);
  const overlay = result && activeLayer ? { bbox: result.bbox, url: activeLayer[2], label: activeLayer[1] } : undefined;

  return (
    <main id="harita" className="shell geo-shell">
      <section className="geo-intro" aria-labelledby="map-title">
        <h1 id="map-title">Araziyi haritada incele</h1>
        <p>Sentinel‑2 görüntüsünden arazi örtüsünü tahmin et veya aynı alanı iki farklı tarihte karşılaştır.</p>
      </section>
      <div className="geo-workspace">
        <form className="panel geo-controls" onSubmit={analyze} aria-busy={busy}>
          <h2>Analiz ayarları</h2>
          <fieldset disabled={busy}>
            <label className="geo-field">Örnek alan
              <select value={presets.findIndex(({ bounds: preset }) => preset.every((value, i) => value === bounds[i]))}
                onChange={(event) => { const preset = presets[Number(event.target.value)]; if (preset) editBounds(preset.bounds); }}>
                <option value={-1}>Özel alan</option>
                {presets.map(({ name }, i) => <option value={i} key={name}>{name}</option>)}
              </select>
            </label>
            <button className="button secondary draw-button" type="button" aria-pressed={drawing}
              onClick={() => { setDrawing(!drawing); setCorner(null); }}>{drawing ? "Çizimi iptal et" : "Haritadan alan seç"}</button>
            <p className="geo-note draw-status" role="status">
              {drawing ? (corner ? "Karşı köşeye tıkla." : "İlk köşeye tıkla.") : "Her kenar 150 m ile 3,8 km arasında olmalı."}
            </p>
            <details className="coordinates">
              <summary>Koordinat gir</summary>
              <div className="coordinate-grid">
                {names.map((name, i) => <label className="geo-field" key={name}>{name}
                  <input inputMode="decimal" value={boundsInputs[i]} onChange={(event) => {
                    const value = event.target.value;
                    setBoundsInputs((previous) => previous.map((input, j) => i === j ? value : input));
                    setResult(undefined);
                  }} />
                </label>)}
              </div>
            </details>
            <label className="geo-field">Model
              <select value={mode} onChange={(event) => {
                const next = event.target.value as Mode;
                setMode(next);
                if (next === "tile") setPair(false);
              }}>
                <option value="pixel">Arazi örtüsü · piksel</option>
                <option value="tile">EuroSAT · karo</option>
              </select>
            </label>
            <label className="geo-field">{pair ? "İlk tarih" : "Tarih"}
              <input type="date" min="2018-01-01" max={today} value={first} onChange={(event) => setFirst(event.target.value)} required />
            </label>
            {mode === "pixel" && <label className="compare-checkbox"><input type="checkbox" checked={pair} onChange={(event) => setPair(event.target.checked)} /> İki tarihi karşılaştır</label>}
            {pair && <label className="geo-field">İkinci tarih
              <input type="date" min={first} max={today} value={second} onChange={(event) => setSecond(event.target.value)} required />
            </label>}
            <button type="submit" className="button map-submit">{busy ? "Görüntü işleniyor…" : "Analizi başlat"}</button>
          </fieldset>
          {busy && <p className="geo-note" role="status">Sentinel‑2 arşivi taranıyor. Biraz sürebilir.</p>}
          {error && <p className="notice" role="alert">{error}</p>}
          {mode === "tile" && <p className="geo-note">EuroSAT her karoya tek sınıf atar. Canlı görüntülerdeki performansı EuroSAT test setinden farklı olabilir.</p>}
        </form>
        <section className="map-panel" aria-label="Harita ve görüntü katmanları">
          <MapCanvas bounds={bounds} centerOn={centerOn} drawing={drawing} drawCorner={corner} onPoint={onPoint} overlay={overlay} />
          {layers.length > 0 && <div className="layer-bar" role="group" aria-label="Harita katmanı">
            {layers.map(([id, label]) => <button type="button" key={id} className="layer-button"
              aria-pressed={id === layer} onClick={() => setLayer(id)}>{label}</button>)}
          </div>}
        </section>
      </div>
      {result && <LayerResults result={result} layer={layer} />}
      <details className="model-info geo-model-info">
        <summary>Model, veri ve ölçüm</summary>
        <p>Arşiv, seçtiğin tarihin 15 gün öncesi ve sonrasını tarar. Harita gerçek çekim tarihini gösterir. Sentinel‑2 sahne sınıfları bulutlu ve gölgeli pikselleri elemek için kullanılır. Piksel boyutu yaklaşık 10 m’dir.</p>
        {report && <>
          <p>Piksel modeli RGB ve yakın kızılötesi bantlarla çalışır. ESA WorldCover 2021 etiketleriyle {report.areas.train.length} bölgede eğitildi ve Türkiye’de ayrılmış {report.areas.test.length} bölgede ölçüldü.</p>
          <p>Türkiye testi · {percent.format(report.test.macro_iou)} ortalama IoU · {percent.format(report.test.pixel_accuracy)} piksel doğruluğu</p>
          <ul className="iou-list">{Object.entries(report.test.class_iou).map(([id, score]) => (
            <li key={id}>{coverLabels[id] ?? id} <strong>{score === null ? "Örnek yok" : percent.format(score)}</strong></li>
          ))}</ul>
          <p>Test puanları 2021 referans haritasıyla uyumu ölçer. Tarih karşılaştırmasında mevsim farkları ve tahmin hataları da sınıf farkı yaratabilir.</p>
        </>}
        <p>Uydu katmanları, işlenmiş Copernicus Sentinel‑2 verisi içerir.</p>
        <div className="model-links"><a href="https://element84.com/earth-search/">Sentinel‑2 / Earth Search</a><a href="https://esa-worldcover.org/en/data-access">ESA WorldCover</a></div>
      </details>
    </main>
  );
}
