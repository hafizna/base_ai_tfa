import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import ExternalEvidenceSection from "../components/incidents/ExternalEvidenceSection";

describe("ExternalEvidenceSection", () => {
  it("shows the field-confirmed cause, conflicts and claims", () => {
    render(
      <ExternalEvidenceSection
        incidentId="i1"
        onChanged={() => undefined}
        assessment={{
          claims: [
            { kind: "CAUSE", source_system: "PATROL", value: "LAYANG", status: "CONFIRMED", source_ref: "P-7" },
            { kind: "LOCATION", source_system: "SMDE_RIFLE", value: { distance_km: 12.5 }, status: "REPORTED" },
          ],
          cause_claims: [],
          location_claims: [],
          reclose_claims: [],
          incident_root_cause: "LAYANG",
          root_cause_basis: ["P-7"],
          location_spread_km: null,
          conflicts: [{ type: "RECORDS_DISAGREE_WITH_EXTERNAL", records: "PETIR", external: ["LAYANG"] }],
        }}
      />,
    );
    expect(screen.getByText("Penyebab terkonfirmasi lapangan: LAYANG")).toBeInTheDocument();
    expect(screen.getByText(/Bacaan rekaman berbeda dengan sumber luar/)).toBeInTheDocument();
    expect(screen.getByText("12.5 km")).toBeInTheDocument();
  });

  it("says when nothing outside the records is known", () => {
    render(<ExternalEvidenceSection incidentId="i1" onChanged={() => undefined} assessment={undefined} />);
    expect(screen.getByText("Penyebab belum terkonfirmasi lapangan")).toBeInTheDocument();
    expect(screen.getByText("Belum ada bukti dari luar rekaman.")).toBeInTheDocument();
  });
});
