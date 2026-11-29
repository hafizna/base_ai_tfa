import { describe, expect, it } from "vitest";
import type { IncidentOut, ReconstructionOut } from "../api/client";
import {
  buildIncidentStory,
  formatClock,
  isReconstructionStale,
  isoToMs,
  phaseLabel,
  type SequenceEntry,
} from "../components/incidents/incidentStory";
import bringinRaw from "./fixtures/incident_bringin.json";
import cibatuRaw from "./fixtures/incident_cibatu.json";
import tjatiJeparaRaw from "./fixtures/incident_tjati_jepara_open_at_end.json";
import twoEndedRaw from "./fixtures/incident_two_ended.json";

// Real API responses (incident + reconstruction) built from the field records:
// - Bringin ZQ6D/E/F, 21 Aug 2023: S-T fault, reclose after 5.0 s, same fault 5.7 s later.
// - Cibatu–Mekarsari 2, 26 Apr 2024: R-N fault tripped by Z2 + carrier receive, 1-pole reclose.
// - The same Bringin incident with the Mojosongo end's three Qualitrol files, stamped in UTC.
type Fixture = { incident: IncidentOut; reconstruction: ReconstructionOut };
const bringin = bringinRaw as unknown as Fixture;
const cibatu = cibatuRaw as unknown as Fixture;
const twoEnded = twoEndedRaw as unknown as Fixture;
const tjatiJepara = tjatiJeparaRaw as unknown as Fixture;

function cards(sequence: SequenceEntry[]) {
  return sequence.flatMap((e) => (e.type === "card" ? [e.card] : []));
}
function connectors(sequence: SequenceEntry[]) {
  return sequence.flatMap((e) => (e.type === "connector" ? [e.connector] : []));
}

describe("formatting helpers", () => {
  it("uses PLN phase names", () => {
    expect(phaseLabel(["B", "C"])).toBe("S-T");
    expect(phaseLabel(["A"])).toBe("R-N");
    expect(phaseLabel(["C", "A", "B"])).toBe("R-S-T");
  });

  it("reads naive ISO times as written and prints milliseconds with a comma", () => {
    const ms = isoToMs("2023-08-21T15:15:03.738333");
    expect(ms).not.toBeNull();
    expect(formatClock(ms as number)).toBe("15:15:03,738");
    expect(isoToMs(null)).toBeNull();
  });
});

describe("incident story — Bringin reclose then re-fault", () => {
  const story = buildIncidentStory(bringin.incident, bringin.reconstruction);

  it("summarises the sequence", () => {
    expect(story.headline).toBe("Gangguan berulang setelah reclose");
    expect(story.chips.map((c) => c.label)).toEqual(["Reclose did not hold", "Final state: trip — no further reclose"]);
    expect(story.narrative).toBe(
      "Line MJSNG2 trip karena gangguan fasa S-T, berhasil reclose setelah 5,0 detik, lalu terganggu lagi " +
        "5,7 detik kemudian di fasa yang sama dan trip kembali. Tidak ada reclose berikutnya yang terekam.",
    );
    expect(story.tiles.map((t) => [t.label, t.value])).toEqual([
      ["First fault", "15:15:03,738"],
      ["Fault current", "±6,4 kA"],
      ["Dead time", "5,0 s"],
      ["Re-fault after reclose", "+5,7 s"],
      ["Analysed line", "MJSNG2"],
    ]);
    expect(story.sequenceMeta).toBe("Dari 3 rekaman · waktu menurut jam DFR GI BRINGIN");
  });

  it("lays out fault, reclose, re-fault and the final state in order", () => {
    const [fault1, reclose, fault2, after] = cards(story.sequence);
    expect(fault1).toMatchObject({ title: "Gangguan #1", time: "15:15:03,738", headline: "Fasa S-T · ±6,4 kA", recordName: "ZQ6D" });
    // 77 ms: the last current zero on phases S and T. The 65 ms this used to
    // show was the trip contact's pulse width.
    expect(fault1.bullets).toEqual(["Trip 3-pole +45 ms · Z1", "Gangguan padam setelah 77 ms"]);
    expect(reclose).toMatchObject({ title: "Reclose successful", time: "15:15:08,834", headline: "Line bertegangan kembali", recordName: "ZQ6E" });
    expect(reclose.bullets).toEqual(["Voltage 83 kV, load ±470 A", "No fault current"]);
    expect(fault2).toMatchObject({ title: "Gangguan #2", time: "15:15:14,564", headline: "Fasa S-T · ±6,0 kA", emphasis: true });
    expect(fault2.bullets).toContain("Fasa sama dengan gangguan #1");
    expect(fault2.bullets).toContain("Gangguan padam setelah 78 ms");
    expect(after).toMatchObject({ kind: "after", headline: "Tidak ada reclose berikutnya terekam" });
    expect(connectors(story.sequence)).toEqual([
      { kind: "dead_time", label: "Dead time 5,0 s", detail: "CB open" },
      { kind: "refault", label: "5,7 s kemudian", detail: "reclose did not hold" },
    ]);
  });

  it("separates the sequence pattern from the per-record AI readings", () => {
    const { cause } = story;
    expect(cause.status.label).toBe("Unconfirmed");
    expect(cause.headline).toBe("Indikasi kontak fisik (pohon / benda asing)");
    expect(cause.pattern?.strength).toBe("Pattern evidence · medium");
    expect(cause.pattern?.text).toContain("5,7 detik setelah reclose berhasil, di fasa yang sama (S-T)");
    expect(cause.ai).toEqual([
      {
        title: "Gangguan #1",
        recordName: "ZQ6D",
        kind: "reading",
        cause: "Petir",
        percent: 82,
        note: "Turun dari 92% karena gangguan berulang setelah reclose tidak cocok dengan penyebab transien",
      },
      { title: "Reclose", recordName: "ZQ6E", kind: "skipped", note: "Tidak dianalisa — rekaman reclose, tanpa gangguan" },
      {
        title: "Gangguan #2",
        recordName: "ZQ6F",
        kind: "no_dominant",
        candidates: [
          { cause: "Petir", percent: 35 },
          { cause: "Benda asing", percent: 32 },
          { cause: "Layang-layang", percent: 31 },
        ],
      },
    ]);
    expect(cause.footnote).toContain("belum sepakat");
  });

  it("lists what to check and the records with their roles", () => {
    expect(story.checklist.map((c) => c.id)).toEqual(["row", "lds", "two-ended", "bay"]);
    expect(story.checklist.find((c) => c.id === "lds")?.detail).toBe("21 Agu 2023 sekitar 15:15 (jam DFR) di koridor line");
    expect(story.records.map((r) => [r.name, `${r.roleLabel}${r.roleSuffix}`, r.start, r.line])).toEqual([
      ["ZQ6D", "Gangguan #1 + trip", "15:15:03,620", "MJSNG2"],
      ["ZQ6E", "Reclose (mulai saat dead time)", "15:15:08,700", "MJSNG2"],
      ["ZQ6F", "Gangguan #2 + trip", "15:15:14,440", "MJSNG2"],
    ]);
    expect(story.records[0].note).toContain("MJSNG1 de-energized");
    expect(story.records[2].note).toContain("5,7 s setelah reclose");
  });
});

describe("incident story — Bringin with the Mojosongo end attached", () => {
  const story = buildIncidentStory(twoEnded.incident, twoEnded.reconstruction);

  it("still tells the story from this end", () => {
    expect(story.narrative).toBe(bringinStory().narrative);
    expect(story.tiles).toEqual(bringinStory().tiles);
    expect(story.sequenceMeta).toBe("Dari 6 rekaman · waktu menurut jam DFR GI BRINGIN");
  });

  it("adds what the far end saw to each card", () => {
    const [fault1, reclose, fault2] = cards(story.sequence);
    expect(fault1.recordName).toBe("ZQ6D");
    expect(fault1.bullets).toEqual([
      "Trip 3-pole +45 ms · Z1",
      "Gangguan padam setelah 77 ms",
      "Ujung GI MOJOSONGO: fasa S-T, padam setelah 59 ms",
    ]);
    expect(reclose.recordName).toBe("ZQ6E");
    expect(reclose.bullets).toContain("Ujung GI MOJOSONGO: reclose berhasil setelah dead time 5,1 s");
    expect(fault2.bullets).toContain("Ujung GI MOJOSONGO: fasa S-T, padam setelah 79 ms");
  });

  it("puts the far end's records on this end's clock", () => {
    const far = story.records.filter((r) => r.name.startsWith("230821,"));
    expect(far.map((r) => [r.name, `${r.roleLabel}${r.roleSuffix}`, r.start])).toEqual([
      ["230821,081503670", "Gangguan #1 (ujung lain)", "15:15:03,670"],
      ["230821,081508780", "Reclose (ujung lain, mulai saat dead time)", "15:15:08,780"],
      ["230821,081514490", "Gangguan #2 (ujung lain)", "15:15:14,490"],
    ]);
    expect(far[0].note).toContain("Jam perekam −7 jam dari jam acuan — diselaraskan pada awal gangguan");
  });

  it("keeps the far end's AI readings out of the cause evidence", () => {
    const farReadings = story.cause.ai.filter((a) => a.title === "Ujung GI MOJOSONGO");
    expect(farReadings).toHaveLength(3);
    expect(farReadings.filter((a) => a.kind === "reading").map((a) => a.note)).toEqual([
      "Rekaman ujung lain — bukan bukti penyebab terpisah",
      "Rekaman ujung lain — bukan bukti penyebab terpisah",
    ]);
    expect(story.cause.headline).toBe(bringinStory().cause.headline);
    expect(story.checklist.find((c) => c.id === "two-ended")?.detail).toBe(
      "Verifikasi pasangan rekaman per episode dan parameter penghantar sebelum menghitung jarak dari dua ujung.",
    );
  });
});

function bringinStory() {
  return buildIncidentStory(bringin.incident, bringin.reconstruction);
}

describe("incident story — Cibatu teleprotection-aided trip", () => {
  const story = buildIncidentStory(cibatu.incident, cibatu.reconstruction);

  it("reads the trip as Z2 accelerated by carrier receive, single pole R", () => {
    const [fault, reclose, after] = cards(story.sequence);
    expect(fault.headline).toBe("Fasa R-N · ±12,0 kA");
    expect(fault.bullets[0]).toBe("Trip pole R +37 ms · Z2 + carrier receive (teleprotection-aided)");
    expect(fault.bullets).toContain("Gangguan padam setelah 82 ms");
    expect(reclose).toMatchObject({ title: "Reclose successful", headline: "CB menutup kembali" });
    expect(reclose.bullets).toContain("Single-pole reclose");
    expect(after.headline).toBe("Line kembali beroperasi");
    expect(connectors(story.sequence)).toEqual([{ kind: "dead_time", label: "Dead time 1,0 s", detail: "CB open" }]);
  });

  it("summarises a transient fault and asks to confirm Zone 1 at the remote end", () => {
    expect(story.headline).toBe("Gangguan sementara, reclose berhasil");
    expect(story.chips.map((c) => c.label)).toEqual(["Reclose successful", "Final state: line in service"]);
    expect(story.cause.headline).toBe("Gangguan sementara (transien)");
    expect(story.cause.pattern?.strength).toBe("Pattern evidence · weak");
    expect(story.cause.ai[0]).toMatchObject({ kind: "reading", cause: "Petir", percent: 92 });
    expect(story.cause.ai[0].note).toBeUndefined();
    expect(story.cause.footnote).toContain("searah");
    expect(story.checklist.map((c) => c.id)).toEqual(["lds", "remote-z1", "two-ended", "bay"]);
  });
});

describe("incident story — Jepara record ends in the dead time, Tanjungjati sees the reclose", () => {
  // Tanjungjati–Jepara #1, 26 Feb 2024: R-N fault, single-pole trip at both
  // ends. The Jepara DFR stops 0.8 s in, with pole R still open; the
  // Tanjungjati DFR (no breaker contacts) shows pole R closing ~1.0 s later and
  // the load current coming back.
  const story = buildIncidentStory(tjatiJepara.incident, tjatiJepara.reconstruction);

  it("reads the reclose from the far end, and says so", () => {
    expect(story.headline).toBe("Gangguan sementara, reclose berhasil");
    expect(story.chips.map((c) => c.label)).toEqual(["Reclose successful", "Final state: line in service"]);
    expect(story.narrative).toBe(
      "Line TJ JATI 1 trip karena gangguan fasa R-N, berhasil reclose setelah 1,0 detik (terlihat di ujung GI " +
        "TANJUNGJATI). Reclose bertahan sampai akhir rekaman ujung GI TANJUNGJATI.",
    );
    expect(story.tiles.find((t) => t.label === "Dead time")?.value).toBe("1,0 s");
    expect(story.sequenceMeta).toBe("Dari 2 rekaman · waktu menurut jam DFR GI JEPARA");
  });

  it("shows the far end's reclose card and this end's open pole", () => {
    const [, reclose, after] = cards(story.sequence);
    expect(reclose).toMatchObject({ title: "Reclose successful", headline: "Line bertegangan kembali", recordName: "ZQF" });
    expect(reclose.bullets).toEqual([
      "Single-pole reclose",
      "Terlihat di rekaman ujung GI TANJUNGJATI",
      "Rekaman ujung ini berakhir saat PMT fasa R masih terbuka",
      "No fault current",
    ]);
    expect(after).toMatchObject({ headline: "Line kembali beroperasi", bullets: ["Reclose bertahan sampai akhir rekaman ujung GI TANJUNGJATI."] });
    expect(connectors(story.sequence)).toEqual([
      { kind: "dead_time", label: "Dead time 1,0 s", detail: "CB open · ujung GI TANJUNGJATI" },
    ]);
  });

  it("does not call a record that stopped in the dead time a lockout", () => {
    const reconstruction = structuredClone(tjatiJepara.reconstruction);
    for (const episode of reconstruction.episodes ?? []) {
      episode.reclose_outcome = null;
      delete (episode.observed_facts as Record<string, unknown>).reclose_outcome_source;
    }
    const alone = buildIncidentStory(tjatiJepara.incident, reconstruction);
    expect(alone.chips.map((c) => c.label)).toEqual(["Final state: not recorded — record ended in dead time"]);
    expect(alone.narrative).toContain("Rekaman berakhir saat dead time, jadi hasil reclose belum terlihat.");
    const after = cards(alone.sequence).at(-1);
    expect(after?.headline).toBe("Hasil reclose tidak terekam");
    expect(after?.bullets[0]).toContain("PMT fasa R masih terbuka (dead time belum selesai), bukan lockout");
  });
});

describe("isReconstructionStale", () => {
  it("is fresh when the reconstruction covers exactly the attached records", () => {
    expect(isReconstructionStale(bringin.incident, bringin.reconstruction)).toBe(false);
  });

  it("is stale when a record was added or none exists yet", () => {
    const extra = { ...bringin.incident.records[0], analysis_id: "new-record", incident_record_id: "new" };
    expect(isReconstructionStale({ ...bringin.incident, records: [...bringin.incident.records, extra] }, bringin.reconstruction)).toBe(true);
    expect(isReconstructionStale(bringin.incident, null)).toBe(true);
    expect(isReconstructionStale({ ...bringin.incident, records: [] }, null)).toBe(false);
  });
});

describe("episode context routing", () => {
  it("does not infer a physical location from asset metadata alone", () => {
    const incident = structuredClone(bringin.incident);
    incident.asset_type = "TRANSFORMER";
    incident.records.forEach((r) => { r.protection_type = "50/51"; });
    const story = buildIncidentStory(incident, bringin.reconstruction);
    expect(story.contexts.every((c) => c.kind === "unknown")).toBe(true);
    expect(story.checklist.some((c) => c.id === "two-ended")).toBe(false);
  });
  it("flags conflicting line responses and transformer metadata", () => {
    const incident = structuredClone(bringin.incident);
    incident.asset_type = "TRANSFORMER";
    const story = buildIncidentStory(incident, bringin.reconstruction);
    expect(story.contexts.some((c) => c.kind === "conflict")).toBe(true);
    expect(story.checklist.some((c) => c.id === "two-ended")).toBe(false);
  });
  it("routes transformer protection separately and ignores excluded records", () => {
    const incident = structuredClone(bringin.incident);
    incident.asset_type = "TRANSFORMER";
    incident.records.forEach((r) => { r.protection_type = "87T"; });
    expect(buildIncidentStory(incident, bringin.reconstruction).contexts.some((c) => c.kind === "station")).toBe(true);
    incident.records.forEach((r) => { r.inclusion_status = "EXCLUDED"; });
    expect(buildIncidentStory(incident, bringin.reconstruction).contexts.every((c) => c.kind === "unknown")).toBe(true);
  });
});
