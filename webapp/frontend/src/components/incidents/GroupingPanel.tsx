import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  createIncidentFromGroup,
  ingestAndProposeGroups,
  type IngestProposal,
  type ProposedGroup,
  type ProposedGroupLink,
} from "../../api/client";
import { filesFromDrop, keepSupported } from "../../api/uploadFiles";
import styles from "./GroupingPanel.module.css";

const LINK_TEXT: Record<string, string> = {
  same_recorder_sequence: "Recorder yang sama, rekaman berurutan",
  same_station_coincident: "GI yang sama, waktu gangguan sama",
  far_end_line_match: "Dua ujung penghantar yang sama",
  far_end_sld_relation: "GI bertetangga di SLD, jam sinkron",
  clock_corrected_match: "Dua ujung, setelah koreksi jam yang dipelajari",
  far_end_clock_drift: "Dua ujung penghantar, jam berbeda",
  same_station_clock_drift: "GI yang sama, jam berbeda",
  time_only_coincident: "Waktu bersamaan, nama tidak saling menyebut",
  phase_mismatch: "Cocok, tetapi fasa gangguan berbeda",
};

const STATUS_TEXT: Record<ProposedGroup["status"], string> = {
  PROPOSED: "Siap",
  NEEDS_REVIEW: "Perlu dicek",
  SINGLE_RECORD: "Satu rekaman",
};

function when(iso: string | null) {
  if (!iso) return "-";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString("id-ID");
}

function offsetText(link: ProposedGroupLink) {
  const parts: string[] = [];
  if (link.zone_offset_h) parts.push(`zona ${link.zone_offset_h > 0 ? "+" : ""}${link.zone_offset_h} jam`);
  const s = (link.learned_offset_s ?? link.clock_offset_s) as number | undefined;
  if (typeof s === "number" && Math.abs(s) >= 0.001) parts.push(`selisih ${s.toFixed(Math.abs(s) < 10 ? 3 : 1)} s`);
  return parts.join(", ");
}

/**
 * A folder holding records of several faults: analyse them, propose which
 * records belong to one incident, and let the operator turn each confirmed
 * group into an incident. Nothing is attached until a group is confirmed.
 */
export default function GroupingPanel({ onClose }: { onClose: () => void }) {
  const navigate = useNavigate();
  const inputRef = useRef<HTMLInputElement>(null);
  const folderRef = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [proposal, setProposal] = useState<IngestProposal | null>(null);
  const [created, setCreated] = useState<Record<string, string>>({});
  const [dragOver, setDragOver] = useState(false);

  useEffect(() => {
    folderRef.current?.setAttribute("webkitdirectory", "");
  }, []);

  async function analyse(picked: File[]) {
    const { accepted } = keepSupported(picked);
    if (accepted.length === 0) {
      setError("Tidak ada file COMTRADE (.cfg/.dat/.cff) di pilihan ini.");
      return;
    }
    setError(null);
    setBusy(`Menganalisa ${accepted.length} file…`);
    try {
      setProposal(await ingestAndProposeGroups(accepted));
      setCreated({});
    } catch (err) {
      const detail = (err as { response?: { data?: { detail?: string } } })?.response?.data?.detail;
      setError(detail || (err instanceof Error ? err.message : "Gagal menganalisa rekaman."));
    } finally {
      setBusy(null);
    }
  }

  async function createIncident(group: ProposedGroup) {
    if (!proposal) return;
    const names = Object.fromEntries(proposal.records.map((r) => [r.analysis_id, r.source_filename]));
    setBusy("Membuat insiden…");
    try {
      const incident = await createIncidentFromGroup({ analysis_ids: group.analysis_ids, source_filenames: names });
      setCreated((c) => ({ ...c, [group.group_key]: incident.incident_id }));
    } catch (err) {
      const detail = (err as { response?: { data?: { detail?: string } } })?.response?.data?.detail;
      setError(detail || "Gagal membuat insiden.");
    } finally {
      setBusy(null);
    }
  }

  async function createAllReady() {
    if (!proposal) return;
    for (const group of proposal.groups) {
      if (group.status === "PROPOSED" && !created[group.group_key]) await createIncident(group);
    }
  }

  const records = Object.fromEntries((proposal?.records ?? []).map((r) => [r.analysis_id, r]));
  const ready = proposal?.groups.filter((g) => g.status === "PROPOSED" && !created[g.group_key]).length ?? 0;

  return (
    <div className={styles.overlay} onClick={onClose}>
      <div className={styles.modal} role="dialog" aria-modal="true" aria-labelledby="grouping-title" onClick={(e) => e.stopPropagation()}>
        <div className={styles.header}>
          <h2 id="grouping-title">Kelompokkan rekaman dari banyak kejadian</h2>
          <button type="button" className={styles.close} aria-label="Tutup" onClick={onClose}>
            ×
          </button>
        </div>
        <p className={styles.muted}>
          Untuk satu folder yang berisi rekaman dari beberapa gangguan dan beberapa GI. Rekaman dianalisa, lalu
          diusulkan mana yang satu kejadian beserta alasannya. Insiden baru dibuat setelah kamu konfirmasi per kelompok.
        </p>

        {!proposal && (
          <div
            className={`${styles.dropzone} ${dragOver ? styles.dropzoneActive : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragOver(false);
              void filesFromDrop(e.dataTransfer).then(analyse);
            }}
          >
            <input ref={inputRef} type="file" multiple accept=".cfg,.dat,.cff" className={styles.hidden}
              aria-label="Pilih file rekaman" onChange={(e) => void analyse(Array.from(e.target.files || []))} />
            <input ref={folderRef} type="file" multiple className={styles.hidden}
              aria-label="Pilih folder rekaman" onChange={(e) => void analyse(Array.from(e.target.files || []))} />
            {busy ? (
              <p className={styles.dropTitle} role="status">{busy}</p>
            ) : (
              <>
                <p className={styles.dropTitle}>Tarik folder rekaman ke sini</p>
                <div className={styles.actions}>
                  <button type="button" className={styles.primary} onClick={() => folderRef.current?.click()}>
                    Pilih folder
                  </button>
                  <button type="button" className={styles.secondary} onClick={() => inputRef.current?.click()}>
                    Pilih file
                  </button>
                </div>
              </>
            )}
          </div>
        )}

        {error && <div className={styles.error}>{error}</div>}

        {proposal && (
          <>
            <div className={styles.summary}>
              <span>{proposal.records.length} rekaman dianalisa</span>
              <span>{proposal.groups.length} kelompok</span>
              {proposal.errors.length > 0 && <span className={styles.warn}>{proposal.errors.length} file gagal</span>}
              <span className={styles.spacer} />
              <button type="button" className={styles.primary} disabled={!ready || Boolean(busy)} onClick={() => void createAllReady()}>
                Buat semua yang siap ({ready})
              </button>
            </div>

            {proposal.clock_corrections.length > 0 && (
              <div className={styles.note}>
                <strong>Koreksi jam yang dipelajari</strong>
                {proposal.clock_corrections.map((c, i) => (
                  <div key={i} className={styles.meta}>
                    {c.recorder_a} terhadap {c.recorder_b}: {c.offset_s.toFixed(1)} s dari {c.events} kejadian
                    {c.drift_s_per_day !== null ? `, bergeser ${c.drift_s_per_day} s/hari` : ""}
                  </div>
                ))}
              </div>
            )}

            <ul className={styles.groups}>
              {proposal.groups.map((group) => (
                <li key={group.group_key} className={styles.group}>
                  <div className={styles.groupTop}>
                    <span className={`${styles.chip} ${styles[`chip_${group.status}`]}`}>{STATUS_TEXT[group.status]}</span>
                    <span className={styles.groupTitle}>{group.stations.join(" · ") || "GI tidak terbaca"}</span>
                    <span className={styles.meta}>{when(group.start_iso)}</span>
                    <span className={styles.spacer} />
                    {created[group.group_key] ? (
                      <button type="button" className={styles.secondary} onClick={() => navigate(`/incidents/${created[group.group_key]}`)}>
                        Buka insiden
                      </button>
                    ) : (
                      <button type="button" className={styles.secondary} disabled={Boolean(busy)} onClick={() => void createIncident(group)}>
                        Buat insiden
                      </button>
                    )}
                  </div>
                  <ul className={styles.records}>
                    {group.analysis_ids.map((id) => (
                      <li key={id}>
                        <span className={styles.mono}>{records[id]?.source_filename ?? id}</span>
                        <span className={styles.meta}>
                          {records[id]?.station_name ?? "-"} · {records[id]?.rec_dev_id ?? "-"}
                        </span>
                      </li>
                    ))}
                  </ul>
                  {group.links.length > 0 && (
                    <ul className={styles.reasons}>
                      {group.links.map((l, i) => (
                        <li key={i}>
                          {LINK_TEXT[l.reason] ?? l.reason}
                          {offsetText(l) && <span className={styles.meta}> ({offsetText(l)})</span>}
                        </li>
                      ))}
                    </ul>
                  )}
                  {group.review.length > 0 && (
                    <ul className={`${styles.reasons} ${styles.review}`}>
                      {group.review.map((l, i) => (
                        <li key={i}>
                          Mungkin satu kejadian dengan kelompok lain: {LINK_TEXT[l.reason] ?? l.reason}
                          {offsetText(l) && <span className={styles.meta}> ({offsetText(l)})</span>}
                        </li>
                      ))}
                    </ul>
                  )}
                </li>
              ))}
            </ul>

            {proposal.errors.length > 0 && (
              <details className={styles.errors}>
                <summary>File yang gagal dianalisa</summary>
                <ul>
                  {proposal.errors.map((e, i) => (
                    <li key={i}>
                      <span className={styles.mono}>{e.files.join(", ")}</span>: {e.reason}
                    </li>
                  ))}
                </ul>
              </details>
            )}
          </>
        )}
      </div>
    </div>
  );
}
