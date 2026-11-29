import { useEffect, useState } from "react";
import { fetchCanonicalAnalysis, type CanonicalRecordAnalysis } from "../../api/client";
import styles from "./Panel.module.css";

export default function RecordContextPanel({ analysisId, dataRevision = 0 }: { analysisId: string; dataRevision?: number }) {
  const [data, setData] = useState<CanonicalRecordAnalysis | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let active = true;
    setData(null);
    setFailed(false);
    fetchCanonicalAnalysis(analysisId, dataRevision).then((value) => { if (active) setData(value); })
      .catch(() => { if (active) setFailed(true); });
    return () => { active = false; };
  }, [analysisId, dataRevision]);
  const sequence = data?.event_window?.sequence;
  const episodes = data?.fault_episodes ?? [];
  return <section className={styles.panel}>
    <h2>Konteks &amp; urutan kejadian</h2>
    {!data && <p>{failed ? "Konteks belum tersedia." : "Membaca urutan kejadian..."}</p>}
    {data && <>
      <p>{episodes.length} episode gangguan dalam satu rekaman.</p>
      {sequence?.mechanical_close_confirmed && <p>
        PMT menutup kembali. {sequence.restoration_outcome === "failed"
          ? "Pemulihan gagal; penutupan PMT tidak berarti gangguan sudah hilang."
          : sequence.restoration_outcome === "successful" ? "Pemulihan bertahan selama rekaman." : "Hasil pemulihan belum dapat ditentukan."}
      </p>}
      {sequence?.refault_after_reclose && <p>Gangguan muncul kembali setelah reclose.</p>}
      {sequence?.sotf_after_reclose && <p>SOTF/TOR trip setelah penutupan kembali.</p>}
      {Object.keys(sequence?.electrical_recovery?.voltage_recovered_ms ?? {}).map(phase => {
        const voltage = sequence?.electrical_recovery?.voltage_recovered_ms[phase];
        const current = sequence?.electrical_recovery?.load_current_return_ms[phase];
        return <p key={phase}>Fasa {phase}: tegangan pulih sekitar {voltage?.toFixed(1)} ms
          {typeof current === "number" ? `; arus kembali sekitar ${current.toFixed(1)} ms` : ""}.
          {typeof current === "number" && typeof voltage === "number" && current - voltage > 100
            ? " Tegangan sudah pulih sebelum arus beban kembali; arus nol saja tidak membuktikan PMT terbuka." : ""}
        </p>;
      })}
      {episodes.length > 0 && <table style={{ width: "100%", textAlign: "left" }}>
        <thead><tr><th>Episode</th><th>Mulai (ms)</th><th>Padam (ms)</th><th>Durasi (ms)</th></tr></thead>
        <tbody>{episodes.map((episode, index) => <tr key={index}>
          <td>{index + 1}{episode.after_reclose ? " — setelah reclose" : episode.before_reclose ? " — sebelum reclose terverifikasi" : ""}</td>
          {[episode.inception_time_ms, episode.clearing_time_ms, episode.fault_duration_ms].map((value, i) =>
            <td key={i}>{typeof value === "number" ? value.toFixed(1) : "Belum diketahui"}</td>)}
        </tr>)}</tbody>
      </table>}
      {episodes.length > 1 && <p>Waktu episode berasal dari waveform dan dapat bergeser sekitar satu siklus terhadap kontak digital. Dead time tidak dihitung sebagai durasi gangguan.</p>}
      {data.episode_signatures && <details>
        <summary>Signature elektrikal per episode</summary>
        <p>Hasil pemulihan tidak menentukan penyebab fisik. Fitur tambahan ini belum menjadi input model aktif.</p>
        {data.episode_signatures.episodes.map(episode => <div key={episode.episode_index}>
          <strong>Episode {episode.episode_index + 1}</strong>
          <p>Referensi sehat: {episode.reference === "first_episode_prefault" ? "sebelum gangguan pertama" : "tidak tersedia"}.</p>
          {episode.channels.filter(channel => channel.measurement === "current").map((channel, index) => <p key={index}>
            Fasa {channel.phase ?? "?"}: puncak {channel.peak_abs.toFixed(1)}, RMS {channel.rms.toFixed(1)} {channel.unit}.
          </p>)}
        </div>)}
      </details>}
      <details>
        <summary>Alasan dan bukti sinyal</summary>
        {data.reasoning?.conclusions.map((row) => <div key={row.key}>
          <h3>{row.label}: {row.title}</h3>
          <ul>{row.evidence.map((evidence, i) => <li key={i}>{evidence}</li>)}</ul>
          {row.conflicts.length > 0 && <p>Perlu dicek: {row.conflicts.join(" ")}</p>}
        </div>)}
      </details>
    </>}
  </section>;
}
