"""Read-only SQLite data access layer enforcing strict `as_of` temporal cutoffs."""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import DATASET_DIR


class CampaignRepository:
    """Thread-safe read-only query interface across all 8 campaign SQLite databases."""

    def __init__(self, dataset_dir: Path = DATASET_DIR) -> None:
        self.dataset_dir = dataset_dir
        self._brief_map = self._index_campaign_briefs()
        self._ads_cache = {row["ad_id"]: row for row in self._query("ads.sqlite", "SELECT * FROM ads")}

    def _connect_ro(self, db_name: str) -> sqlite3.Connection:
        db_path = (self.dataset_dir / db_name).resolve()
        uri = f"file:{db_path.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _query(self, db_name: str, sql: str, params: tuple[Any, ...] = ()) -> List[Dict[str, Any]]:
        conn = self._connect_ro(db_name)
        try:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def _index_campaign_briefs(self) -> Dict[str, Dict[str, str]]:
        briefs: Dict[str, Dict[str, str]] = {}
        brief_dir = self.dataset_dir / "campaign_briefs"
        if not brief_dir.exists():
            return briefs
        for md_file in sorted(brief_dir.glob("*.md")):
            text = md_file.read_text(encoding="utf-8")
            for line in text.splitlines():
                if "Campaign ID" in line and "`campaign_" in line:
                    cid = line.split("`")[1].strip()
                    briefs[cid] = {"filename": md_file.name, "path": f"campaign_briefs/{md_file.name}", "content": text}
                    break
        return briefs

    def load_requests(self, csv_filename: str = "marketing_requests.csv") -> List[Dict[str, str]]:
        csv_path = self.dataset_dir / csv_filename
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def get_campaign_brief(self, campaign_id: str) -> Dict[str, Any]:
        entry = self._brief_map.get(campaign_id)
        if not entry:
            return {"campaign_id": campaign_id, "found": False, "content": ""}
        return {"campaign_id": campaign_id, "found": True, **entry}

    def get_ad(self, ad_id: str) -> Optional[Dict[str, Any]]:
        return self._ads_cache.get(ad_id)

    def get_campaign_ads(self, campaign_id: str, include_peers: bool = True) -> List[Dict[str, Any]]:
        if include_peers:
            return [a for a in self._ads_cache.values() if a["campaign_id"] == campaign_id]
        return [
            a for a in self._ads_cache.values()
            if a["campaign_id"] == campaign_id and a["ad_source"] == "campaign"
        ]

    def get_case_scopes(self, case_id: str) -> List[Dict[str, Any]]:
        return self._query(
            "case_scopes.sqlite",
            "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
            (case_id,),
        )

    def get_scope_by_id(self, scope_id: str) -> Optional[Dict[str, Any]]:
        rows = self._query("case_scopes.sqlite", "SELECT * FROM case_scopes WHERE scope_id = ?", (scope_id,))
        return rows[0] if rows else None

    def get_deliveries_for_scopes(self, scope_ids: List[str], as_of: str) -> List[Dict[str, Any]]:
        if not scope_ids:
            return []
        placeholders = ",".join("?" for _ in scope_ids)
        sql = (
            f"SELECT * FROM delivery_report "
            f"WHERE scope_id IN ({placeholders}) AND delivery_date <= ? "
            f"ORDER BY delivery_date, delivery_id"
        )
        return self._query("delivery_report.sqlite", sql, (*scope_ids, as_of))

    def get_peer_deliveries(self, campaign_id: str, as_of: str) -> List[Dict[str, Any]]:
        peer_ad_ids = [
            a["ad_id"] for a in self._ads_cache.values()
            if a["campaign_id"] == campaign_id and a["ad_source"] == "peer"
        ]
        if not peer_ad_ids:
            return []
        placeholders = ",".join("?" for _ in peer_ad_ids)
        dels = self._query(
            "delivery_report.sqlite",
            f"SELECT * FROM delivery_report WHERE ad_id IN ({placeholders}) AND delivery_date <= ? ORDER BY delivery_id",
            (*peer_ad_ids, as_of),
        )
        for d in dels:
            d["scope"] = self.get_scope_by_id(d["scope_id"])
        return dels

    def get_outcome_reports(self, delivery_ids: List[str], as_of: str) -> List[Dict[str, Any]]:
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        sql = (
            f"SELECT * FROM outcome_reports "
            f"WHERE delivery_id IN ({placeholders}) AND reported_on <= ? "
            f"ORDER BY reported_on DESC, report_id DESC"
        )
        return self._query("outcome_reports.sqlite", sql, (*delivery_ids, as_of))

    def get_secondary_reports(self, delivery_ids: List[str], as_of: str) -> List[Dict[str, Any]]:
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        sql = (
            f"SELECT * FROM secondary_reports "
            f"WHERE delivery_id IN ({placeholders}) AND reported_on <= ? "
            f"ORDER BY reported_on DESC, report_id DESC"
        )
        return self._query("secondary_reports.sqlite", sql, (*delivery_ids, as_of))

    def get_ad_limits(self, scope_ids: List[str], as_of: str) -> List[Dict[str, Any]]:
        if not scope_ids:
            return []
        placeholders = ",".join("?" for _ in scope_ids)
        sql = (
            f"SELECT * FROM ad_limits "
            f"WHERE scope_id IN ({placeholders}) AND reported_on <= ? "
            f"ORDER BY effective_on DESC, reported_on DESC, limit_id DESC"
        )
        return self._query("ad_limits.sqlite", sql, (*scope_ids, as_of))

    def get_ab_tests_for_case(self, case_id: str, as_of: str) -> List[Dict[str, Any]]:
        """Retrieve completed A/B tests strictly tied to deliveries belonging to `case_id`."""
        scopes = self.get_case_scopes(case_id)
        scope_ids = [s["scope_id"] for s in scopes]
        if not scope_ids:
            return []
        dels = self.get_deliveries_for_scopes(scope_ids, as_of)
        del_ids = [d["delivery_id"] for d in dels]
        if not del_ids:
            return []
        del_ph = ",".join("?" for _ in del_ids)
        comp_rows = self._query(
            "ab_tests.sqlite",
            f"SELECT DISTINCT comparison_id FROM ab_tests WHERE delivery_id IN ({del_ph}) AND reported_on <= ?",
            (*del_ids, as_of),
        )
        comp_ids = [r["comparison_id"] for r in comp_rows]
        if not comp_ids:
            return []
        comp_ph = ",".join("?" for _ in comp_ids)
        return self._query(
            "ab_tests.sqlite",
            f"SELECT * FROM ab_tests WHERE comparison_id IN ({comp_ph}) AND reported_on <= ? ORDER BY comparison_id, arm_id, delivery_id",
            (*comp_ids, as_of),
        )

    def get_deliveries_by_ids(self, delivery_ids: List[str], as_of: str) -> List[Dict[str, Any]]:
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        return self._query(
            "delivery_report.sqlite",
            f"SELECT * FROM delivery_report WHERE delivery_id IN ({placeholders}) AND delivery_date <= ?",
            (*delivery_ids, as_of),
        )

    def get_video_segments(self, delivery_ids: List[str], as_of: str) -> List[Dict[str, Any]]:
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        return self._query(
            "video_segment_metrics.sqlite",
            f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({placeholders}) AND reported_on <= ? ORDER BY delivery_id, segment_start_ms",
            (*delivery_ids, as_of),
        )

    def get_all_video_segments_for_ad(self, ad_id: str, as_of: Optional[str] = None) -> List[Dict[str, Any]]:
        if as_of:
            dels = self._query(
                "delivery_report.sqlite",
                "SELECT delivery_id FROM delivery_report WHERE ad_id = ? AND delivery_date <= ?",
                (ad_id, as_of),
            )
        else:
            dels = self._query("delivery_report.sqlite", "SELECT delivery_id FROM delivery_report WHERE ad_id = ?", (ad_id,))
        del_ids = [d["delivery_id"] for d in dels]
        if not del_ids:
            return []
        ph = ",".join("?" for _ in del_ids)
        if as_of:
            return self._query(
                "video_segment_metrics.sqlite",
                f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({ph}) AND reported_on <= ? ORDER BY segment_start_ms",
                (*del_ids, as_of),
            )
        return self._query(
            "video_segment_metrics.sqlite",
            f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({ph}) ORDER BY segment_start_ms",
            tuple(del_ids),
        )

    def verify_source_id_exists_at_cutoff(self, source_id: str, as_of: str) -> tuple[bool, str]:
        """Deterministic citation provenance check used by the guardrail verifier and evaluator."""
        sid = source_id.strip()
        if sid.startswith("case_"):
            return True, "request_case"
        if sid.startswith("campaign_"):
            return (sid in self._brief_map), "campaign_brief"
        if sid.startswith("ad_"):
            return (sid in self._ads_cache), "ad_catalog"
        if sid.startswith("scope_"):
            r = self._query("case_scopes.sqlite", "SELECT scope_id FROM case_scopes WHERE scope_id = ?", (sid,))
            return (len(r) > 0), "case_scope"
        if sid.startswith("delivery_"):
            r = self._query("delivery_report.sqlite", "SELECT delivery_date FROM delivery_report WHERE delivery_id = ?", (sid,))
            if not r:
                return False, "missing_delivery"
            return (r[0]["delivery_date"] <= as_of), f"delivery_date={r[0]['delivery_date']}"
        if sid.startswith("outcome-report_"):
            r = self._query("outcome_reports.sqlite", "SELECT reported_on FROM outcome_reports WHERE report_id = ?", (sid,))
            if not r:
                return False, "missing_outcome_report"
            return (r[0]["reported_on"] <= as_of), f"reported_on={r[0]['reported_on']}"
        if sid.startswith("secondary-report_"):
            r = self._query("secondary_reports.sqlite", "SELECT reported_on FROM secondary_reports WHERE report_id = ?", (sid,))
            if not r:
                return False, "missing_secondary_report"
            return (r[0]["reported_on"] <= as_of), f"reported_on={r[0]['reported_on']}"
        if sid.startswith("ad-limit_"):
            r = self._query("ad_limits.sqlite", "SELECT reported_on FROM ad_limits WHERE limit_id = ?", (sid,))
            if not r:
                return False, "missing_ad_limit"
            return (r[0]["reported_on"] <= as_of), f"reported_on={r[0]['reported_on']}"
        if sid.startswith("ab-test_"):
            r = self._query("ab_tests.sqlite", "SELECT MIN(reported_on) AS rep FROM ab_tests WHERE comparison_id = ?", (sid,))
            if not r or r[0]["rep"] is None:
                return False, "missing_ab_test"
            return (r[0]["rep"] <= as_of), f"reported_on={r[0]['rep']}"
        if sid.startswith("video-segment_"):
            r = self._query("video_segment_metrics.sqlite", "SELECT reported_on FROM video_segment_metrics WHERE segment_report_id = ?", (sid,))
            if not r:
                return False, "missing_video_segment"
            return (r[0]["reported_on"] <= as_of), f"reported_on={r[0]['reported_on']}"
        return False, "unrecognized_source_prefix"
