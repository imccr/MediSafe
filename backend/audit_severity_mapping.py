"""Export an auditable graph-drug to severity-embedding-name report."""

import json

from catalog import DrugCatalog
import config
from severity import SeverityModel


def main():
    catalog = DrugCatalog()
    severity = SeverityModel(catalog)
    if not severity.loaded:
        raise RuntimeError("Severity model and embedding files must load to audit mappings.")

    mappings = []
    for drug in catalog.drugs.values():
        mapping = severity.mapping_for(drug["node_id"])
        mappings.append({
            "node_id": drug["node_id"],
            "drugbank_id": drug["drugbank_id"],
            "drugbank_name": drug["name"],
            "nlem_name": drug["nlem_name"],
            **mapping,
        })

    mapped = sum(row["status"] == "matched" for row in mappings)
    nlem = [row for row in mappings if row["nlem_name"]]
    nlem_mapped = sum(row["status"] == "matched" for row in nlem)
    report = {
        "summary": {
            "graph_drugs": len(mappings),
            "mapped_drugs": mapped,
            "unmapped_drugs": len(mappings) - mapped,
            "in_graph_nlem_drugs": len(nlem),
            "mapped_in_graph_nlem_drugs": nlem_mapped,
        },
        "mappings": mappings,
    }
    with open(config.SEVERITY_MAPPING_AUDIT, "w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(
        f"Wrote {config.SEVERITY_MAPPING_AUDIT}: "
        f"{mapped}/{len(mappings)} graph drugs; "
        f"{nlem_mapped}/{len(nlem)} in-graph NLEM drugs mapped."
    )


if __name__ == "__main__":
    main()
