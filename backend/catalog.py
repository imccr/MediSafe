"""
Drug catalog: every drug that is a node in the model's graph, searchable by
DrugBank name, NLEM name or synonym.

  drug name -> DrugBank ID -> node ID
  - node2id.json        DrugBank ID -> node ID   (all 1,744 drugs)
  - drugbank_drugs.csv  DrugBank ID -> name, synonyms
  - MAPPED_286.json / APPENDED_34.json   NLEM name -> DrugBank ID (NLEM flag)
"""

import csv
import json

import config


class DrugCatalog:
    def __init__(self):
        with open(config.NODE2ID) as f:
            node2id = json.load(f)                      # "DB00682": 1234

        names, synonyms = {}, {}
        with open(config.DRUGS_CSV, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                names[row["drugbank_id"]] = row["name"]
                synonyms[row["drugbank_id"]] = [s for s in row["synonyms"].split("|") if s]

        nlem = {}                                        # DrugBank ID -> NLEM name
        nlem_entries = []
        for path in config.NLEM_FILES:
            with open(path) as f:
                for nlem_name, info in json.load(f).items():
                    db_id = info["drugbank_id"]
                    nlem[db_id] = nlem_name
                    nlem_entries.append((nlem_name, db_id))

        self.drugs = {}                                  # node ID -> drug dict
        for db_id, node_id in node2id.items():
            name = names.get(db_id, db_id)
            nlem_name = nlem.get(db_id)
            self.drugs[node_id] = {
                "node_id": node_id,
                "drugbank_id": db_id,
                "name": name,
                "nlem_name": nlem_name.title() if nlem_name else None,
                "nlem": nlem_name is not None,
                "_search": [s.lower() for s in
                            [name, nlem_name or ""] + synonyms.get(db_id, []) if s],
            }

        by_db_id = {d["drugbank_id"]: d for d in self.drugs.values()}
        self.nlem_entries = []
        for nlem_name, db_id in nlem_entries:
            drug = by_db_id.get(db_id)
            entry = self.public(drug) if drug else {
                "node_id": None,
                "drugbank_id": db_id,
                "name": names.get(db_id, db_id),
                "nlem_name": nlem_name.title(),
                "nlem": True,
            }
            entry["nlem_name"] = nlem_name.title()
            self.nlem_entries.append(entry)

    @staticmethod
    def public(d):
        return {k: v for k, v in d.items() if not k.startswith("_")}

    def get(self, node_id):
        return self.drugs.get(node_id)

    def search(self, query, limit=20):
        q = query.strip().lower()
        if not q:
            return []
        hits = []
        for d in self.drugs.values():
            terms = d["_search"]
            if any(t.startswith(q) for t in terms):
                rank = 0
            elif any(q in t for t in terms):
                rank = 1
            else:
                continue
            # NLEM drugs first, then prefix matches, then alphabetical
            hits.append((not d["nlem"], rank, d["name"].lower(), d))
        hits.sort(key=lambda h: h[:3])
        return [self.public(h[3]) for h in hits[:limit]]

    def nlem_drugs(self):
        return sorted(
            (self.public(d) for d in self.nlem_entries),
            key=lambda d: (d["nlem_name"].casefold(), d["name"].casefold()),
        )
