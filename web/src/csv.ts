import type { Prediction } from "./model";

type Result = { name: string; predictions: Prediction[]; uncertain?: boolean };

function csvField(value: string): string {
  const safe = /^\s*[=+@-]|^[\t\r\n]/.test(value) ? `'${value}` : value;
  return `"${safe.replaceAll('"', '""')}"`;
}

export function resultsCsv(results: Result[]): string {
  const header = ["dosya", "tahmin_1", "skor_1", "tahmin_2", "skor_2", "tahmin_3", "skor_3", "durum"];
  const rows = results.map(({ name, predictions, uncertain }) => [
    name,
    ...predictions.flatMap(({ label, score }) => [label, score.toFixed(6)]),
    uncertain ? "Belirsiz" : "Tahmin",
  ]);
  return `\ufeff${[header, ...rows].map((row) => row.map(csvField).join(",")).join("\r\n")}\r\n`;
}

export function downloadResults(results: Result[]): void {
  const blob = new Blob([resultsCsv(results)], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "arazi-tahminleri.csv";
  document.body.append(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
