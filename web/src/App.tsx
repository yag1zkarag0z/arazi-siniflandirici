import { lazy, Suspense, useEffect, useRef, useState } from "react";
import type { ChangeEvent, DragEvent } from "react";
import { downloadResults } from "./csv";
import type { Prediction } from "./model";
import modelData from "./model-data.json";

const MapAnalysis = lazy(() => import("./MapAnalysis"));
const uploadOnly = import.meta.env.MODE === "upload";
const limit = 20;
const fileLimit = 10 * 1024 * 1024;
const path = `${import.meta.env.BASE_URL}model/`;
const percent = new Intl.NumberFormat("tr-TR", { style: "percent", maximumFractionDigits: 1 });

type ImageItem = { id: string; name: string; url: string; reference?: string } & (
  | { status: "queued" | "running" }
  | { status: "done"; predictions: Prediction[]; uncertain: boolean }
  | { status: "error"; error: string }
);

function ResultRow({ item, disabled, remove }: { item: ImageItem; disabled: boolean; remove: (id: string) => void }) {
  return (
    <li className="result-row">
      <div className="result-summary">
        <div className="thumb">
          {item.status !== "error" ? <img src={item.url} alt="" width="52" height="52" title="Analizde kullanılan orta kare" /> : null}
        </div>
        <div className="item-copy">
          <h3 title={item.name}>{item.name}</h3>
          {item.status === "done" ? (
            <p><strong>{item.uncertain ? "Belirsiz sonuç" : item.predictions[0].label}</strong> <span>· {percent.format(item.predictions[0].score)} en yüksek skor</span></p>
          ) : item.status === "error" ? (
            <p className="error-message">{item.error}</p>
          ) : (
            <p>{item.status === "running" ? "Sınıflandırılıyor…" : "Analiz bekliyor"}</p>
          )}
        </div>
        <button className="remove" type="button" onClick={() => remove(item.id)} disabled={disabled} aria-label={`${item.name} dosyasını kaldır`}>×</button>
      </div>
      {item.status === "done" ? (
        <details className="prediction-details">
          <summary>Üç tahmini gör</summary>
          {item.uncertain ? <p>En yüksek skor, modelin doğrulama verisiyle belirlenen eşiğin altında.</p> : null}
          {item.reference ? <p>Veri setindeki sınıf · {item.reference}</p> : null}
          <ul>
            {item.predictions.map(({ label, score }) => <li key={label}><span>{label}</span><span>{percent.format(score)}</span></li>)}
          </ul>
        </details>
      ) : null}
    </li>
  );
}

export function App() {
  const [view, setView] = useState(() => uploadOnly || window.location.hash === "#dosya" ? "upload" : "map");
  useEffect(() => {
    if (uploadOnly) return;
    function navigate() { setView(window.location.hash === "#dosya" ? "upload" : "map"); }
    window.addEventListener("hashchange", navigate);
    return () => window.removeEventListener("hashchange", navigate);
  }, []);
  return (
    <>
      <header className="site-header">
        <div className="shell header-content">
          <span className="wordmark"><span className="mark" aria-hidden="true" />Arazi Sınıflandırıcı</span>
          {uploadOnly ? null : <nav className="view-nav" aria-label="Analiz türü">
            <a href="#harita" aria-current={view === "map" ? "page" : undefined}>Harita</a>
            <a href="#dosya" aria-current={view === "upload" ? "page" : undefined}>Dosya yükle</a>
          </nav>}
        </div>
      </header>
      {view === "map" ? <Suspense fallback={<main className="shell" role="status">Harita yükleniyor…</main>}><MapAnalysis /></Suspense> : null}
      <div hidden={view !== "upload"}><UploadAnalysis /></div>
    </>
  );
}

function UploadAnalysis() {
  const [items, setItems] = useState<ImageItem[]>([]);
  const [running, setRunning] = useState(false);
  const [message, setMessage] = useState("");
  const [status, setStatus] = useState("");
  const input = useRef<HTMLInputElement>(null);
  const urls = useRef(new Set<string>());
  const batchActive = useRef(false);

  useEffect(() => {
    const localUrls = urls.current;
    return () => localUrls.forEach((url) => URL.revokeObjectURL(url));
  }, []);

  const predictions = items.filter((item) => item.status === "done");
  const waiting = items.filter((item) => item.status === "queued" || item.status === "error");

  function addFiles(files: FileList | File[]) {
    if (batchActive.current) return;
    const added: ImageItem[] = [];
    let rejected = 0;
    for (const file of files) {
      const supported = /\.(jpe?g|png|webp)$/i.test(file.name) && (!file.type || /^image\/(jpeg|png|webp)$/.test(file.type));
      if (!supported || !file.size || file.size > fileLimit || items.length + added.length >= limit) {
        rejected += 1;
        continue;
      }
      const url = URL.createObjectURL(file);
      urls.current.add(url);
      added.push({ id: crypto.randomUUID(), name: file.name, url, status: "queued" });
    }
    setItems((current) => [...current, ...added]);
    setMessage(rejected ? `${rejected} dosya eklenemedi. JPG, PNG veya WebP kullan. Görsel başına 10 MB, liste başına 20 görsel sınırı var.` : "");
    if (added.length) setStatus(`${added.length} görüntü eklendi.`);
  }

  function addExamples() {
    if (batchActive.current) return;
    const known = new Set(items.map(({ id }) => id));
    const samples: ImageItem[] = modelData.examples
      .filter(({ file }) => !known.has(file))
      .slice(0, limit - items.length)
      .map(({ file, label }) => ({ id: file, name: file, url: `${path}${file}`, reference: label, status: "queued" }));
    setItems((current) => [...current, ...samples]);
    setMessage("");
    setStatus(samples.length ? `${samples.length} EuroSAT örneği eklendi.` : "Örnekler listede veya liste dolu.");
  }

  function remove(id: string) {
    if (batchActive.current) return;
    const item = items.find((candidate) => candidate.id === id);
    if (item && urls.current.delete(item.url)) URL.revokeObjectURL(item.url);
    setItems((current) => current.filter((candidate) => candidate.id !== id));
    setMessage("");
  }

  function clear() {
    if (batchActive.current) return;
    urls.current.forEach((url) => URL.revokeObjectURL(url));
    urls.current.clear();
    setItems([]);
    setMessage("");
    setStatus("Liste temizlendi.");
  }

  async function analyze() {
    if (batchActive.current || !waiting.length) return;
    batchActive.current = true;
    setRunning(true);
    setMessage("");
    setStatus("Model yükleniyor…");
    let completed = 0;
    try {
      const { loadSession, predict } = await import("./model");
      const session = await loadSession();
      for (const [index, item] of waiting.entries()) {
        setStatus(`${index + 1} / ${waiting.length} görüntü işleniyor…`);
        setItems((current) => current.map((candidate) => candidate.id === item.id ? { ...item, status: "running" } : candidate));
        let updated: ImageItem;
        try {
          const result = await predict(session, item.url);
          updated = { ...item, status: "done", predictions: result, uncertain: result[0].score < modelData.minScore };
          completed += 1;
        } catch (error) {
          updated = { ...item, status: "error", error: error instanceof Error ? error.message : "Tahmin alınamadı." };
        }
        setItems((current) => current.map((candidate) => candidate.id === item.id ? updated : candidate));
      }
      setStatus(`${completed} / ${waiting.length} görüntü tamamlandı.`);
    } catch {
      setStatus("");
      setMessage("Model yüklenemedi. Bağlantını kontrol edip tekrar dene.");
    } finally {
      batchActive.current = false;
      setRunning(false);
    }
  }

  function onFileInput(event: ChangeEvent<HTMLInputElement>) {
    if (event.target.files) addFiles(event.target.files);
    event.target.value = "";
  }

  function onDrop(event: DragEvent<HTMLElement>) {
    event.preventDefault();
    addFiles(event.dataTransfer.files);
  }

  return (
      <main id="dosya" className="shell">
        <section className="intro" aria-labelledby="title">
          <div>
            <h1 id="title">Uydu görüntülerini sınıflandır</h1>
            <p>Birden fazla uydu görüntüsü ekle, arazi tahminlerini karşılaştır ve sonuçları CSV olarak indir.</p>
          </div>
          <figure className="tile-strip">
            <div>
              {modelData.examples.map(({ file, label }) => <img key={file} src={`${path}${file}`} alt={label} width="80" height="80" />)}
            </div>
            <figcaption>EuroSAT örnekleri</figcaption>
          </figure>
        </section>

        <div className="workspace">
          <section className="panel input-panel" aria-labelledby="input-title">
            <h2 id="input-title">Görüntü ekle</h2>
            <div className="drop-zone" onDragOver={(event) => event.preventDefault()} onDrop={onDrop}>
              <span className="upload-mark" aria-hidden="true">+</span>
              <p>Görüntüleri buraya bırak</p>
              <button type="button" className="button secondary" onClick={() => input.current?.click()} disabled={running || items.length >= limit}>Dosya seç</button>
              <input ref={input} type="file" accept=".jpg,.jpeg,.png,.webp" multiple hidden onChange={onFileInput} />
            </div>
            <p className="limits">JPG, PNG, WebP · En fazla 20 görsel, görsel başına 10 MB</p>
            <p className="limits">Tek bir arazi türünün baskın olduğu, yaklaşık 640 m genişliğinde üstten uydu kesiti kullan. Model görüntünün ortasındaki kareyi inceler.</p>
            <div className="actions">
              <button type="button" className="button" onClick={analyze} disabled={running || !waiting.length}>{running ? "İşleniyor…" : "Analizi başlat"}</button>
              <button type="button" className="button secondary" onClick={addExamples} disabled={running || items.length >= limit}>Örnekleri ekle</button>
            </div>
            {message ? <p className="error-message notice" role="alert">{message}</p> : null}
            <p className="local-note">Tahmin tarayıcıda yapılır. Görüntüler cihazında kalır.</p>
          </section>

          <section className="panel output-panel" aria-labelledby="output-title" aria-busy={running}>
            <div className="panel-heading">
              <div><h2 id="output-title">Sonuçlar</h2><p>{predictions.length} tahmin · {items.length} görüntü</p></div>
              <button type="button" className="button secondary" onClick={() => downloadResults(predictions)} disabled={!predictions.length}>CSV indir</button>
            </div>
            {items.length ? (
              <>
                <ul className="results">{items.map((item) => <ResultRow key={item.id} item={item} disabled={running} remove={remove} />)}</ul>
                <button type="button" className="clear" onClick={clear} disabled={running}>Listeyi temizle</button>
              </>
            ) : <p className="empty">Analiz ettiğin görüntülerin tahminleri burada görünecek.</p>}
          </section>
        </div>
        <p className="status" role="status" aria-live="polite">{status}</p>

        <details id="model" className="model-info">
          <summary>Model ve veri seti</summary>
          <p>Model EuroSAT RGB görüntülerinden on arazi sınıfı öğrenir. Kapsamı uydu görüntüsü kesitleriyle sınırlı. Test puanları EuroSAT kesitleri için ölçüldü.</p>
          {modelData.minScore > 0 ? <p>En yüksek skor {percent.format(modelData.minScore)} eşiğinin altındaysa sonuç belirsiz olarak işaretlenir. Skor test kapsamı dışındaki görüntülerde güvenilir olmayabilir.</p> : null}
          <p>Coğrafi test seti · {new Intl.NumberFormat("tr-TR").format(modelData.testSize)} görüntü · {percent.format(modelData.testAccuracy)} doğruluk · {modelData.macroF1.toLocaleString("tr-TR", { maximumFractionDigits: 3 })} macro F1</p>
          <div className="model-links"><a href="https://zenodo.org/records/7711810">EuroSAT veri seti</a><a href={`${path}license.txt`}>Veri lisansı</a></div>
        </details>
      </main>
  );
}
