import { useEffect, useState, type ReactNode } from "react";

import { fetchElectricalParams21 } from "../../../api/client";
import styles from "../../panels/Panel.module.css";

interface Props {
  analysisId: string;
  dataRevision?: number;
}

type Params = Awaited<ReturnType<typeof fetchElectricalParams21>>;

function Param({ label, value, unit, highlight, precision }: { label: string; value?: number | null; unit: string; highlight?: boolean; precision?: number }) {
  if (value === undefined || value === null) return null;
  return (
    <div className={`${styles.paramTile} ${highlight ? styles.paramTileHot : ""}`}>
      <span>{label}</span>
      <strong>
        {value.toFixed(precision ?? (value < 10 ? 2 : 1))}
        <small>{unit}</small>
      </strong>
    </div>
  );
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className={styles.paramSection}>
      <div className={styles.paramSectionTitle}>{title}</div>
      <div className={styles.paramGrid}>{children}</div>
    </div>
  );
}

export default function ElectricalParams21({ analysisId, dataRevision = 0 }: Props) {
  const [params, setParams] = useState<Params | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    setLoading(true);
    setParams(null);
    fetchElectricalParams21(analysisId)
      .then(setParams)
      .catch(() => setParams(null))
      .finally(() => setLoading(false));
  }, [analysisId, dataRevision]);

  const hasAnyPhase = params && (params.i_peak_ia_a !== undefined || params.i_peak_ib_a !== undefined || params.i_peak_ic_a !== undefined);
  const hasSeq = params && (params.i_pos_seq_a !== undefined || params.i_neg_seq_a !== undefined || params.i_zero_seq_a !== undefined);
  const hasImpedance = params && (
    params.z_stable_ohm !== undefined ||
    params.z_min_ohm !== undefined ||
    params.r_at_fault_ohm !== undefined ||
    params.z_angle_deg !== undefined
  );
  const zMin = params?.z_min_ohm ?? params?.z_stable_ohm;
  const peakValues = [params?.i_peak_ia_a, params?.i_peak_ib_a, params?.i_peak_ic_a]
    .filter((value): value is number => typeof value === "number" && Number.isFinite(value));
  const maxPeakCurrent = peakValues.length ? Math.max(...peakValues.map((value) => Math.abs(value))) : 0;
  const hasSuspiciousCurrentRatio = maxPeakCurrent > 100_000;

  return (
    <div className={styles.panel}>
      <div className={styles.panelHeader}>
        <h2 className={styles.panelTitle}>Parameter Elektrikal Gangguan</h2>
        {loading && <span className={styles.badge}>Menghitung...</span>}
      </div>

      {!loading && !params && (
        <p className={styles.emptyText}>Data tidak tersedia untuk rekaman ini.</p>
      )}

      {params && params.no_fault && (
        <div className={styles.warning} style={{ borderLeft: "4px solid #16a34a" }}>
          <strong style={{ color: "#16a34a" }}>Tidak ada gangguan.</strong>{" "}
          Rekaman ter-trigger tanpa proteksi bekerja (kemungkinan pickup fault detector yang
          reset sendiri). Parameter gangguan & impedansi tidak dihitung karena akan diambil dari
          arus/tegangan beban dan menyesatkan.
        </div>
      )}

      {params && !params.no_fault && (
        <>
          {hasSuspiciousCurrentRatio && (
            <div className={styles.warning} style={{ marginBottom: 12 }}>
              Peringatan rasio: I puncak mencapai {maxPeakCurrent.toFixed(0)} A (&gt;100 kA).
              Nilai sebesar ini sering menandakan CT/VT ratio belum sesuai. Periksa kembali rasio COMTRADE,
              setting relay/RIO, dan input manual sebelum menarik kesimpulan.
            </div>
          )}

          <Section title="Durasi & Arus Puncak">
            <Param label="Durasi Gangguan" value={params.fault_duration_ms} unit="ms" highlight />
            <Param label="I puncak fasa A" value={params.i_peak_ia_a} unit="A" />
            <Param label="I puncak fasa B" value={params.i_peak_ib_a} unit="A" />
            <Param label="I puncak fasa C" value={params.i_peak_ic_a} unit="A" />
            {params.v_sag_pct !== undefined && (
              <Param label={`Tegangan Sag Fasa ${params.reference_phase ?? "?"}`} value={params.v_sag_pct} unit="%" highlight={params.v_sag_pct > 30} />
            )}
          </Section>

          {hasSeq && (
            <Section title="Komponen Simetris (Fortescue)">
              <Param label="I1 urutan positif" value={params.i_pos_seq_a} unit="A" />
              <Param label="I2 urutan negatif" value={params.i_neg_seq_a} unit="A" highlight={(params.i_neg_seq_a ?? 0) > (params.i_pos_seq_a ?? 0) * 0.3} />
              <Param label="I0 urutan nol" value={params.i_zero_seq_a} unit="A" highlight={(params.i_zero_seq_a ?? 0) > (params.i_pos_seq_a ?? 0) * 0.2} />
            </Section>
          )}

          {hasImpedance && (
            <Section title="Impedansi Semu Fasa Terpilih">
              <Param label={`|Z_${params.reference_phase ?? "?"}| semu pada siklus stabil`} value={params.z_stable_ohm} unit="ohm" highlight />
              <Param label="|Z| minimum" value={zMin} unit="ohm" highlight />
              <Param label="R (resistif)" value={params.r_at_fault_ohm} unit="ohm" />
              <Param label="X (reaktif)" value={params.x_at_fault_ohm} unit="ohm" />
              <Param label="Rasio R/X" value={params.rx_ratio} unit="" />
              <Param label="Sudut Z" value={params.z_angle_deg} unit="deg" />
              {params.impedance_note && <p>{params.impedance_note}</p>}
            </Section>
          )}

          {params.episodes?.map((episode) => (
            <Section key={episode.episode_index} title={`Episode ${episode.episode_index + 1}`}>
              {Object.entries(episode.phases).map(([phase, metrics]) => (
                <div key={phase}>
                  <Param label={`I puncak fasa ${phase}`} value={metrics.i_peak_a} unit="A" />
                  <Param label={`V sag fasa ${phase}`} value={metrics.v_sag_pct} unit="%" precision={1} />
                  <Param label={`|Z| semu fasa ${phase}`} value={metrics.z_stable_ohm} unit="ohm" />
                </div>
              ))}
            </Section>
          ))}
          {params.reclose_attempts?.map((attempt, index) => (
            <Section key={index} title={`A/R ${index + 1}`}>
              <p>{{ successful: "Berhasil", failed: "Gagal", unknown: "Belum terverifikasi" }[attempt.outcome]}</p>
              <Param label="Dead time hingga perintah A/R Close" value={attempt.dead_time_ms} unit="ms" precision={2} />
              {attempt.lockout_ms !== null && <p>Lockout terkonfirmasi.</p>}
            </Section>
          ))}

          {!hasAnyPhase && !hasSeq && !hasImpedance && (
            <p className={styles.emptyText}>Tidak ada parameter tambahan yang dapat dihitung dari rekaman ini.</p>
          )}
        </>
      )}
    </div>
  );
}
