"""
Nepal Drug Mapper
=================
Maps drug names → DrugBank IDs → internal node numbers used by the model.

Three tiers:
  1. NLEM Nepal 2021 essential medicines (196 mapped)
  2. Full DrugBank benchmark (1,710 drugs)
  3. Unknown / not in dataset

Usage:
    mapper = DrugMapper("data/raw/nlem_nepal_2021.json", "data/drugbank/node2id.json")
    result = mapper.lookup("Warfarin")
    # result = {"name": "Warfarin", "drugbank_id": "DB00682", "node_id": 412,
    #           "in_nlem": True, "status": "mapped"}
"""

import json
import re
from pathlib import Path


class DrugMapper:
    def __init__(self, nlem_path: str, node2id_path: str):
        """
        Args:
            nlem_path:    Path to nlem_nepal_2021.json
                          Format: [{"name": "...", "drugbank_id": "...", "node_id": ...}, ...]
            node2id_path: Path to node2id.json from KnowDDI Drugbank raw data
                          Format: {"DrugBankID": node_int, ...}
        """
        with open(nlem_path, 'r') as f:
            nlem_list = json.load(f)
        with open(node2id_path, 'r') as f:
            self.node2id: dict = json.load(f)

        # Build lookup structures
        self._nlem_by_name: dict[str, dict] = {}
        self._nlem_by_dbid: dict[str, dict] = {}
        self._nlem_node_ids: set[int] = set()

        for entry in nlem_list:
            norm = self._normalize(entry['name'])
            self._nlem_by_name[norm] = entry
            if entry.get('drugbank_id'):
                self._nlem_by_dbid[entry['drugbank_id'].upper()] = entry
            if entry.get('node_id') is not None:
                self._nlem_node_ids.add(int(entry['node_id']))

        # Reverse map: DrugBank ID → node int (from node2id.json)
        self._dbid2node: dict[str, int] = {k.upper(): int(v) for k, v in self.node2id.items()}
        # Forward map: node int → DrugBank ID
        self._node2dbid: dict[int, str] = {v: k for k, v in self._dbid2node.items()}

    @staticmethod
    def _normalize(name: str) -> str:
        return re.sub(r'\s+', ' ', name.strip().lower())

    def lookup(self, drug_name: str) -> dict:
        """
        Resolve a drug name to its node ID.

        Returns a dict with keys:
            name, drugbank_id, node_id, in_nlem, status
        Status values:
            "mapped"        – found in NLEM and has a node ID
            "mapped_non_nlem" – found in DrugBank but not NLEM
            "not_in_dataset" – name recognized but no node in benchmark
            "unknown"       – name not recognized at all
        """
        norm = self._normalize(drug_name)

        # Try NLEM lookup first
        if norm in self._nlem_by_name:
            entry = self._nlem_by_name[norm]
            if entry.get('node_id') is not None:
                return {
                    'name': drug_name,
                    'drugbank_id': entry.get('drugbank_id'),
                    'node_id': int(entry['node_id']),
                    'in_nlem': True,
                    'status': 'mapped',
                }
            return {
                'name': drug_name,
                'drugbank_id': entry.get('drugbank_id'),
                'node_id': None,
                'in_nlem': True,
                'status': 'not_in_dataset',
            }

        # Try DrugBank ID match (e.g. user typed "DB00682")
        upper = drug_name.strip().upper()
        if upper in self._dbid2node:
            node_id = self._dbid2node[upper]
            return {
                'name': drug_name,
                'drugbank_id': upper,
                'node_id': node_id,
                'in_nlem': upper in self._nlem_by_dbid,
                'status': 'mapped' if upper in self._nlem_by_dbid else 'mapped_non_nlem',
            }

        # Fuzzy: try substring match inside NLEM
        for key, entry in self._nlem_by_name.items():
            if norm in key or key in norm:
                if entry.get('node_id') is not None:
                    return {
                        'name': drug_name,
                        'drugbank_id': entry.get('drugbank_id'),
                        'node_id': int(entry['node_id']),
                        'in_nlem': True,
                        'status': 'mapped',
                    }

        return {
            'name': drug_name,
            'drugbank_id': None,
            'node_id': None,
            'in_nlem': False,
            'status': 'unknown',
        }

    def lookup_many(self, drug_names: list[str]) -> list[dict]:
        return [self.lookup(n) for n in drug_names]

    def is_nlem(self, node_id: int) -> bool:
        return node_id in self._nlem_node_ids

    def node_id_to_name(self, node_id: int) -> str | None:
        """Best-effort reverse lookup: node_id → drug name."""
        dbid = self._node2dbid.get(node_id)
        if dbid and dbid in self._nlem_by_dbid:
            return self._nlem_by_dbid[dbid]['name']
        return dbid  # fall back to DrugBank ID string
