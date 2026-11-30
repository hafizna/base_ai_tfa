import { useRef, useState } from "react";
import {
  addIncidentEvidence,
  importIncidentEvidenceCsv,
  type ClaimKind,
  type ClaimSource,
  type EvidenceType,
  type ExternalClaim,
  type ExternalEvidenceAssessment,
} from "../../api/client";
import styles from "./ExternalEvidenceSection.module.css";

const SOURCE_TEXT: Record<ClaimSource, string> = {
  PATROL: "Patroli",
  FIELD_INSPECTION: "Inspeksi lapangan",
  SMDE_RIFLE: "SMDE / RIFLE",
  LOCAL_DE_FL: "FL dua ujung (TFA)",
  LIGHTNING_DETECTION: "Data sambaran petir",
  MANUAL_IMPORT: "Import manual",
};

const EVIDENCE_TYPE: Record<ClaimSource, EvidenceType> = {
  PATROL: "PATROL_REPORT",
  FIELD_INSPECTION: "FIELD_INSPECTION",
  SMDE_RIFLE: "EXTERNAL_SYSTEM",
  LOCAL_DE_FL: "REMOTE_END_COMTRADE",
  LIGHTNING_DETECTION: "LIGHTNING_DETECTION",
  MANUAL_IMPORT: "EXTERNAL_SYSTEM",
};

const KIND_TEXT: Record<ClaimKind, string> = {
  CAUSE: "Penyebab",
  LOCATION: "Lokasi",
  RECLOSE_OUTCOME: "Hasil reclose",
};

const CAUSES = ["PETIR", "LAYANG", "POHON", "HEWAN", "BENDA_ASING", "KONDUKTOR", "PERALATAN"];

const CONFLICT_TEXT: Record<string, string> = {
  FIELD_SOURCES_DISAGREE: "Laporan lapangan tidak sepakat",
  EXTERNAL_SOURCES_DISAGREE: "Sumber luar tidak sepakat",
  RECORDS_DISAGREE_WITH_EXTERNAL: "Bacaan rekaman berbeda dengan sumber luar",
};

function claimValue(claim: ExternalClaim) {
  if (typeof claim.value === "string") return claim.value;
  const parts = [];
  if (claim.value.distance_km !== null && claim.value.distance_km !== undefined) parts.push(`${claim.value.distance_km} km`);
  if (claim.value.tower) parts.push(`tower ${claim.value.tower}`);
  if (claim.value.from_gi_code) parts.push(`dari ${claim.value.from_gi_code}`);
  if (claim.uncertainty) parts.push(`±${claim.uncertainty} km`);
  return parts.join(", ");
}

/**
 * Evidence from outside the records (patrol, SMDE/RIFLE, lightning data),
 * laid next to the records' own reading. Only a confirmed patrol or field
 * cause confirms the root cause; disagreements are shown, not resolved.
 */
export default function ExternalEvidenceSection({
  incidentId,
  assessment,
  onChanged,
}: {
  incidentId: string;
  assessment: ExternalEvidenceAssessment | undefined;
  onChanged: () => void;
}) {
  const fileRef = useRef<HTMLInputElement>(null);
  const [formOpen, setFormOpen] = useState(false);
  const [kind, setKind] = useState<ClaimKind>("CAUSE");
  const [source, setSource] = useState<ClaimSource>("PATROL");
  const [cause, setCause] = useState("PETIR");
  const [distance, setDistance] = useState("");
  const [tower, setTower] = useState("");
  const [reclose, setReclose] = useState("SUCCESSFUL");
  const [status, setStatus] = useState<"CONFIRMED" | "REPORTED">("CONFIRMED");
  const [ref, setRef] = useState("");
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<string | null>(null);

  const claims = assessment?.claims ?? [];
  const confirmed = assessment && assessment.incident_root_cause !== "UNCONFIRMED";

  async function submit() {
    setBusy(true);
    setMessage(null);
    const value =
      kind === "CAUSE"
        ? cause
        : kind === "RECLOSE_OUTCOME"
          ? reclose
          : { distance_km: distance ? Number(distance) : null, tower: tower || null };
    try {
      await addIncidentEvidence(incidentId, {
        evidence_type: EVIDENCE_TYPE[source],
        source,
        description: `${KIND_TEXT[kind]} dari ${SOURCE_TEXT[source]}`,
        confidence: status === "CONFIRMED" ? "CONFIRMED" : "UNKNOWN",
        claim: { kind, source_system: source, value, status, source_ref: ref || null },
      });
      setFormOpen(false);
      setRef("");
      setDistance("");
      setTower("");
      onChanged();
    } catch (err) {
      const detail = (err as { response?: { data?: { detail?: string } } })?.response?.data?.detail;
      setMessage(detail || "Bukti tidak bisa disimpan.");
    } finally {
      setBusy(false);
    }
  }

  async function importCsv(file: File | undefined) {
    if (!file) return;
    setBusy(true);
    setMessage(null);
    try {
      const result = await importIncidentEvidenceCsv(incidentId, file);
      const failed = result.errors.map((e) => `baris ${e.line}: ${e.reason}`).join(" · ");
      setMessage(
        `${result.created_evidence_ids.length} bukti ditambahkan` + (failed ? `. Tidak diimpor: ${failed}` : "."),
      );
      if (result.created_evidence_ids.length) onChanged();
    } catch (err) {
      const detail = (err as { response?: { data?: { detail?: string } } })?.response?.data?.detail;
      setMessage(detail || "File tidak bisa diimpor.");
    } finally {
      setBusy(false);
      if (fileRef.current) fileRef.current.value = "";
    }
  }

  return (
    <section className={styles.card} aria-labelledby="bukti-luar">
      <div className={styles.top}>
        <div>
          <span className={styles.eyebrow}>Bukti dari luar rekaman</span>
          <h2 id="bukti-luar" className={styles.title}>
            {confirmed
              ? `Penyebab terkonfirmasi lapangan: ${assessment!.incident_root_cause}`
              : "Penyebab belum terkonfirmasi lapangan"}
          </h2>
        </div>
        <div className={styles.actions}>
          <button type="button" className={styles.secondary} disabled={busy} onClick={() => setFormOpen((o) => !o)}>
            Tambah bukti
          </button>
          <button type="button" className={styles.secondary} disabled={busy} onClick={() => fileRef.current?.click()}>
            Import CSV
          </button>
          <input
            ref={fileRef}
            type="file"
            accept=".csv"
            className={styles.hidden}
            aria-label="Pilih file CSV bukti"
            onChange={(e) => void importCsv(e.target.files?.[0])}
          />
        </div>
      </div>
      <p className={styles.muted}>
        Hanya penyebab berstatus terkonfirmasi dari patroli atau inspeksi lapangan yang mengonfirmasi penyebab insiden.
        SMDE/RIFLE dan data lain tampil sebagai pembanding.
      </p>

      {formOpen && (
        <div className={styles.form}>
          <label>
            Jenis
            <select value={kind} onChange={(e) => setKind(e.target.value as ClaimKind)}>
              {Object.entries(KIND_TEXT).map(([k, t]) => (
                <option key={k} value={k}>{t}</option>
              ))}
            </select>
          </label>
          <label>
            Sumber
            <select value={source} onChange={(e) => setSource(e.target.value as ClaimSource)}>
              {Object.entries(SOURCE_TEXT).map(([k, t]) => (
                <option key={k} value={k}>{t}</option>
              ))}
            </select>
          </label>
          {kind === "CAUSE" && (
            <label>
              Penyebab
              <select value={cause} onChange={(e) => setCause(e.target.value)}>
                {CAUSES.map((c) => (
                  <option key={c} value={c}>{c}</option>
                ))}
              </select>
            </label>
          )}
          {kind === "LOCATION" && (
            <>
              <label>
                Jarak (km)
                <input type="number" step="0.1" value={distance} onChange={(e) => setDistance(e.target.value)} />
              </label>
              <label>
                Tower
                <input value={tower} onChange={(e) => setTower(e.target.value)} placeholder="mis. T.45" />
              </label>
            </>
          )}
          {kind === "RECLOSE_OUTCOME" && (
            <label>
              Hasil
              <select value={reclose} onChange={(e) => setReclose(e.target.value)}>
                <option value="SUCCESSFUL">AR sukses</option>
                <option value="FAILED">AR gagal</option>
              </select>
            </label>
          )}
          <label>
            Status
            <select value={status} onChange={(e) => setStatus(e.target.value as "CONFIRMED" | "REPORTED")}>
              <option value="CONFIRMED">Terkonfirmasi</option>
              <option value="REPORTED">Dilaporkan</option>
            </select>
          </label>
          <label>
            No. referensi
            <input value={ref} onChange={(e) => setRef(e.target.value)} placeholder="mis. no. laporan patroli" />
          </label>
          <button
            type="button"
            className={styles.primary}
            disabled={busy || (kind === "LOCATION" && !distance && !tower)}
            onClick={() => void submit()}
          >
            Simpan
          </button>
        </div>
      )}

      {message && <p className={styles.message} role="status">{message}</p>}

      {assessment && assessment.conflicts.length > 0 && (
        <ul className={styles.conflicts}>
          {assessment.conflicts.map((c, i) => (
            <li key={i}>
              {CONFLICT_TEXT[c.type] ?? c.type}
              {c.records ? `: rekaman ${c.records}, sumber luar ${(c.external ?? []).join(", ")}` : ""}
              {c.values ? `: ${c.values.join(", ")}` : ""}
            </li>
          ))}
        </ul>
      )}

      {claims.length === 0 ? (
        <p className={styles.muted}>Belum ada bukti dari luar rekaman.</p>
      ) : (
        <table className={styles.table}>
          <thead>
            <tr>
              <th>Jenis</th>
              <th>Sumber</th>
              <th>Isi</th>
              <th>Status</th>
              <th>Referensi</th>
            </tr>
          </thead>
          <tbody>
            {claims.map((c, i) => (
              <tr key={i}>
                <td>{KIND_TEXT[c.kind]}</td>
                <td>{SOURCE_TEXT[c.source_system] ?? c.source_system}</td>
                <td>{claimValue(c)}</td>
                <td>{c.status === "CONFIRMED" ? "Terkonfirmasi" : "Dilaporkan"}</td>
                <td className={styles.muted}>{c.source_ref || "-"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {assessment?.location_spread_km != null && (
        <p className={styles.muted}>Selisih lokasi antar-sumber: {assessment.location_spread_km} km.</p>
      )}
    </section>
  );
}
