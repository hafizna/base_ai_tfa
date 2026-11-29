import type { IncidentOut, IncidentRecordOut, CanonicalRecordAnalysis } from "../../api/client";

export interface EpisodeContext {
  episodeId: string;
  number: number;
  kind: "line" | "station" | "unknown" | "conflict";
  label: string;
  evidence: string[];
  module: string;
  readiness: string;
}

const LINE_TYPES = new Set(["21", "87L"]);
const STATION_TYPES = new Set(["87T", "87B", "64REF", "REF"]);
const STATION_ASSETS = new Set(["TRANSFORMER", "BUSBAR", "REACTOR", "CAPACITOR"]);

/** Routing is provisional: a protection response never establishes the physical fault location. */
export function inferEpisodeContext(
  incident: IncidentOut,
  episodeId: string,
  number: number,
  records: IncidentRecordOut[],
  hasRemote: boolean,
): EpisodeContext {
  const evidence: string[] = [];
  let line = false;
  let station = false;
  for (const record of records.filter((r) => r.inclusion_status !== "EXCLUDED")) {
    const snapshot = record.canonical_snapshot as Partial<CanonicalRecordAnalysis>;
    const type = (record.protection_type ?? "").toUpperCase().trim();
    const window = snapshot.event_window;
    const operated = window?.inception_time_ms != null && (snapshot.protection_operations ?? []).some(
      (op) => !op.initially_on && op.on_ms.some((t) =>
        t >= window.inception_time_ms! - 20 &&
        (window.clearing_time_ms == null || t <= window.clearing_time_ms + 20)) &&
        ["trip", "zone", "protection"].includes(op.role),
    );
    if (!operated || (!LINE_TYPES.has(type) && !STATION_TYPES.has(type))) continue;
    line ||= LINE_TYPES.has(type);
    station ||= STATION_TYPES.has(type);
    evidence.push(`Rekaman ${record.source_filename || record.incident_record_id}: respons proteksi ${type} saat gangguan.`);
  }
  // Asset metadata describes what is monitored, not necessarily what faulted.
  const assetLine = incident.asset_type === "TRANSMISSION_LINE";
  const assetStation = STATION_ASSETS.has(incident.asset_type ?? "");
  if (incident.asset_type && incident.asset_type !== "UNKNOWN") {
    evidence.push(`Aset yang dipantau: ${incident.asset_type}; lokasi fisik gangguan belum terkonfirmasi.`);
  }
  const conflict = (line && station) || (line && assetStation) || (station && assetLine);
  const kind = conflict ? "conflict" : line ? "line" : station ? "station" : "unknown";
  return {
    episodeId, number, kind,
    label: kind === "line" ? "Indikasi gangguan penghantar" : kind === "station"
      ? "Indikasi gangguan dalam GI / zona peralatan" : kind === "conflict"
        ? "Konteks bertentangan — perlu ditinjau" : "Konteks belum dapat ditentukan",
    evidence: evidence.length ? evidence : ["Belum ada bukti operasi proteksi yang cukup untuk memilih konteks."],
    module: kind === "line" ? "Double Ended FL — jarak gangguan pada penghantar" : kind === "station"
      ? "Analisis zona peralatan — batas CT dan topologi" : "Tinjau konteks sebelum memilih modul lokasi",
    readiness: kind === "line" ? hasRemote
      ? "Rekaman ujung lain terhubung ke episode ini. Verifikasi pasangan penghantar, kanal V/I, sinkronisasi, panjang dan impedansi sebelum menghitung."
      : "Tambahkan rekaman ujung lawan untuk episode ini; lengkapi kanal V/I serta parameter penghantar."
      : kind === "station"
        ? "Perlu konfigurasi CT, topologi bay dan urutan operasi proteksi untuk menguji gangguan internal atau eksternal."
        : "Periksa pemetaan kanal, aset, zona proteksi dan hubungan antarrekaman. Respons proteksi atau lokasi perekam saja belum membuktikan lokasi gangguan.",
  };
}
