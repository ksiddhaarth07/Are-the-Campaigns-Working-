"""Unit and integration tests for cutoff isolation, solver parity, A/B pooling, and evaluator checks."""

from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from unittest.mock import MagicMock, patch

from agent.config import TokenUsageLedger
from agent.db import CampaignRepository
from agent.llm_client import UnifiedLLMClient, classify_gemini_error
from agent.runner import case_requires_vision
from agent.schemas import AllocationItem, CampaignPlanRow, ScopeRef
from agent.solver import evaluate_test_feasibility, solve_case_allocation
from agent.tools import CampaignToolkit
from agent.verifier import detect_request_intent, verify_campaign_plan
from evaluation.checks import evaluate_single_case, run_negative_control_self_tests


class TestCampaignAgentCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repo = CampaignRepository()
        cls.samples = cls.repo.load_requests("sample_marketing_requests.csv")
        cls.scored = cls.repo.load_requests("marketing_requests.csv")
        cls.sample_map = {r["case_id"]: r for r in cls.samples}
        cls.scored_map = {r["case_id"]: r for r in cls.scored}
        with (cls.repo.dataset_dir / "sample_output.csv").open("r", encoding="utf-8") as f:
            cls.gold_map = {r["case_id"]: r for r in csv.DictReader(f)}

    def test_37_worked_samples_exact_allocation_and_metrics(self) -> None:
        for req in self.samples:
            cid = req["case_id"]
            solved = solve_case_allocation(self.repo, req)
            gold = self.gold_map[cid]
            pred_a = {(a.ad_variant_id, a.scope.scope_id): round(float(a.allocation_usd), 2) for a in solved["allocations"]}
            gold_a = {(a["ad_variant_id"], a["scope"]["scope_id"]): round(float(a["allocation_usd"]), 2) for a in json.loads(gold["allocations_json"])}
            self.assertEqual(pred_a, gold_a, f"Allocation mismatch on {cid}")
            self.assertAlmostEqual(
                float(solved["unallocated_budget_usd"]),
                float(gold["unallocated_budget_usd"]),
                places=2,
                msg=f"Unallocated budget mismatch on {cid}",
            )

    def test_case_scoped_ab_isolation_prevents_cross_case_leak(self) -> None:
        # case_18 (Renault) and case_22 (PUMA) have NO case-scoped A/B tests of their own
        for cid in ("case_18", "case_22"):
            req = self.sample_map[cid]
            tk = CampaignToolkit(self.repo, req)
            res = tk.query_ab_comparisons()
            self.assertEqual(res["comparisons"], [], f"{cid} leaked foreign-case A/B tests")

        # case_01 (Starbucks) and case_32 (CHAGEE) MUST see their own completed A/B tests
        tk_01 = CampaignToolkit(self.repo, self.sample_map["case_01"])
        self.assertEqual([c["comparison_id"] for c in tk_01.query_ab_comparisons()["comparisons"]], ["ab-test_01"])
        tk_32 = CampaignToolkit(self.repo, self.sample_map["case_32"])
        self.assertEqual([c["comparison_id"] for c in tk_32.query_ab_comparisons()["comparisons"]], ["ab-test_32"])

    def test_multi_delivery_arm_pooling_vs_contaminated_refill(self) -> None:
        # case_412 has disjoint preassigned multi-delivery arm_02 -> poolable=True
        tk_412 = CampaignToolkit(self.repo, self.scored_map["case_412"])
        comps_412 = tk_412.query_ab_comparisons()["comparisons"]
        self.assertTrue(len(comps_412) >= 1)
        arm2_412 = [a for a in comps_412[0]["arms"] if a["arm_id"] == "arm_02"][0]
        self.assertTrue(arm2_412["poolable_across_deliveries"])

        # case_219 has automatic audience expansion refill batch -> poolable=False
        tk_219 = CampaignToolkit(self.repo, self.scored_map["case_219"])
        comps_219 = tk_219.query_ab_comparisons()["comparisons"]
        self.assertTrue(len(comps_219) >= 1)
        arm2_219 = [a for a in comps_219[0]["arms"] if a["arm_id"] == "arm_02"][0]
        self.assertFalse(arm2_219["poolable_across_deliveries"])

    def test_request_intent_detection_matches_all_37_samples(self) -> None:
        for req in self.samples:
            cid = req["case_id"]
            intent = detect_request_intent(self.repo, req)
            gold = self.gold_map[cid]
            gold_has_cr = bool(json.loads(gold["creative_recommendations_json"]))
            gold_has_cp = bool(json.loads(gold["comparisons_json"]))
            pred_has_cp = intent["expects_analyzed_ab"] or intent["expects_proposed_test"]
            self.assertEqual(intent["expects_creative_rec"], gold_has_cr, f"Creative intent mismatch on {cid}")
            self.assertEqual(pred_has_cp, gold_has_cp, f"Comparison intent mismatch on {cid}")

    def test_feasibility_and_verifier_negative_controls(self) -> None:
        feas_ok = evaluate_test_feasibility(60.0, "2026-06-05", arm_cost_usd=25.0, num_arms=2)
        self.assertTrue(feas_ok["fits_budget"])
        self.assertEqual(feas_ok["estimated_cost_usd"], 50)

        feas_no = evaluate_test_feasibility(30.0, "2026-06-05", arm_cost_usd=25.0, num_arms=2)
        self.assertFalse(feas_no["fits_budget"])

        neg_results = run_negative_control_self_tests(self.repo)
        self.assertEqual(len(neg_results), 3)
        for item in neg_results:
            self.assertTrue(item["caught"], f"Evaluator failed negative control: {item['test']}")

    def test_asymmetric_verifier_blocks_secondary_limit_breach(self) -> None:
        req = self.sample_map["case_01"]
        solved = solve_case_allocation(self.repo, req)
        bad_plan = CampaignPlanRow(
            case_id="case_01",
            allocations=[AllocationItem(ad_variant_id="ad_13", scope=ScopeRef(scope_id="scope_110"), allocation_usd=55)],
            unallocated_budget_usd=125,
            decision_metrics=solved["decision_metrics"],
            creative_recommendations=[],
            comparisons=[],
            evidence_refs=solved["evidence_refs"],
            rationale="Attempting to fund Boston video ad_13 despite 12% uninstall rate exceeding 10% limit.",
        )
        ok, errs = verify_campaign_plan(self.repo, req, bad_plan, solved)
        self.assertFalse(ok)
        self.assertTrue(any("secondary limit" in e.lower() for e in errs))

    def test_rpm_backoff_vs_rpd_failover_routing(self) -> None:
        self.assertEqual(
            classify_gemini_error(RuntimeError("429 Rate limit exceeded (limit: 500 requests per day on Free Tier)")),
            "rpd",
        )
        self.assertEqual(
            classify_gemini_error(RuntimeError("429 Resource exhausted: too many requests per minute")),
            "rpm",
        )
        self.assertEqual(classify_gemini_error(ValueError("Invalid argument")), "fatal")

        ledger = TokenUsageLedger()
        client = object.__new__(UnifiedLLMClient)
        client.ledger = ledger
        client.provider = "gemini"
        client._openai = None
        client._exhausted_models = set()
        client._quota_lock = __import__("threading").Lock()
        client._gemini = MagicMock()

        fake_ok = MagicMock()
        fake_ok.output_text = "{}"
        fake_ok.usage = MagicMock(total_input_tokens=100, total_output_tokens=50, total_thought_tokens=0)

        # Case 1: Transient RPM 429 retries and succeeds on SAME model without marking it exhausted
        calls_rpm: list[str] = []

        def side_effect_rpm(**kw):
            calls_rpm.append(kw["model"])
            if len(calls_rpm) == 1:
                raise RuntimeError("429 Resource exhausted: rate limit per minute")
            return fake_ok

        client._gemini.interactions.create.side_effect = side_effect_rpm
        with patch("agent.llm_client.time.sleep", return_value=None):
            _, used_model = client._gemini_create_interaction(model="gemini-3.1-flash-lite", input="hi")
        self.assertEqual(used_model, "gemini-3.1-flash-lite")
        self.assertEqual(calls_rpm, ["gemini-3.1-flash-lite", "gemini-3.1-flash-lite"])
        self.assertNotIn("gemini-3.1-flash-lite", client._exhausted_models)

        # Case 2: Daily RPD 429 immediately marks model exhausted (0 retries) and fails over to next model
        calls_rpd: list[str] = []

        def side_effect_rpd(**kw):
            calls_rpd.append(kw["model"])
            if kw["model"] == "gemini-3.1-flash-lite":
                raise RuntimeError("429 Rate limit exceeded (limit: 500 requests per day on Free Tier)")
            return fake_ok

        client._gemini.interactions.create.side_effect = side_effect_rpd
        with patch("agent.llm_client.get_fallback_models", return_value=["gemini-3.5-flash-lite", "gemini-3.6-flash"]):
            resp, used_model_2 = client._gemini_create_interaction(model="gemini-3.1-flash-lite", input="hi")
            client._record_gemini_usage(resp, used_model_2, "campaign_agent")

        self.assertEqual(used_model_2, "gemini-3.5-flash-lite")
        self.assertEqual(calls_rpd, ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"])
        self.assertIn("gemini-3.1-flash-lite", client._exhausted_models)
        g_key = "Google Gemini API::gemini-3.5-flash-lite"
        self.assertEqual(ledger.by_model[g_key].calls, 1)
        self.assertEqual(ledger.by_model[g_key].input_tokens, 100)

    def test_rpd_fail_fast_never_loops_into_exhausted_models(self) -> None:
        client = object.__new__(UnifiedLLMClient)
        client.ledger = TokenUsageLedger()
        client.provider = "gemini"
        client._openai = None
        client._exhausted_models = {"gemini-3.1-flash-lite", "gemini-3.5-flash-lite"}
        client._quota_lock = __import__("threading").Lock()
        client._gemini = MagicMock()

        with patch("agent.llm_client.get_fallback_models", return_value=["gemini-3.5-flash-lite"]):
            with self.assertRaises(RuntimeError) as ctx:
                client._gemini_create_interaction(model="gemini-3.1-flash-lite", input="hi")
        self.assertIn("exhausted daily RPD quota", str(ctx.exception))
        client._gemini.interactions.create.assert_not_called()

    def test_text_only_vs_multimodal_routing_and_ledger_merge(self) -> None:
        # Vision cases (video opening & still cup framing) must NOT be routed to text-only
        self.assertTrue(case_requires_vision(self.repo, self.sample_map["case_01"]))
        self.assertTrue(case_requires_vision(self.repo, self.sample_map["case_32"]))
        # Pure metrics/budget cases are text-only eligible
        self.assertFalse(case_requires_vision(self.repo, self.sample_map["case_02"]))
        self.assertFalse(case_requires_vision(self.repo, self.sample_map["case_12"]))

        # Multi-provider TokenUsageLedger tracks Gemini + Local Ollama independently
        ledger = TokenUsageLedger()
        ledger.record("gemini-3.1-flash-lite", 1000, 200, "campaign_agent", "Google Gemini API")
        ledger.record("qwen3:4b", 2000, 400, "campaign_agent", "Local Ollama (OpenAI-Compatible)")
        summary = ledger.summary(num_requests=2)
        self.assertEqual(len(summary["models"]), 2)
        self.assertEqual(summary["totals"]["total_tokens"], 3600)
        self.assertEqual(summary["totals"]["calls"], 2)

    def test_verifier_rejects_empty_allocations_without_priced_test(self) -> None:
        scored_map = {r["case_id"]: r for r in self.repo.load_requests("marketing_requests.csv")}
        req = scored_map["case_157"]
        solved = solve_case_allocation(self.repo, req)
        self.assertTrue(len(solved["allocations"]) > 0)

        empty_plan = CampaignPlanRow(
            case_id="case_157",
            allocations=[],
            unallocated_budget_usd=float(req["budget_usd"]),
            decision_metrics=solved["decision_metrics"],
            creative_recommendations=[],
            comparisons=[],
            evidence_refs=solved["evidence_refs"],
            rationale="Holding all $130 unallocated to run an unpriced A/B test on the first-order cue.",
        )
        ok, errs = verify_campaign_plan(self.repo, req, empty_plan, solved)
        self.assertFalse(ok)
        self.assertTrue(any("allocations_json is empty" in e for e in errs))

    def test_failsafe_syncs_rationale_on_allocation_override(self) -> None:
        from agent.runner import _apply_deterministic_failsafe

        scored_map = {r["case_id"]: r for r in self.repo.load_requests("marketing_requests.csv")}
        # Use case_643 where (1+2)/100 = 3% > 2% excludes ad_191 and funds ad_107
        req = scored_map["case_643"]
        solved = solve_case_allocation(self.repo, req)
        drifted_plan = CampaignPlanRow(
            case_id="case_643",
            allocations=[AllocationItem(ad_variant_id="ad_191", scope=ScopeRef(scope_id="scope_1464"), allocation_usd=140)],
            unallocated_budget_usd=0.0,
            decision_metrics=solved["decision_metrics"],
            creative_recommendations=[],
            comparisons=[],
            evidence_refs=solved["evidence_refs"],
            rationale="The Spanish delivery ad_191 has a worst-case rate of 1/100 (1.0%), so commit the budget to ad_191.",
        )
        fixed = _apply_deterministic_failsafe(self.repo, req, drifted_plan, solved)
        self.assertEqual(fixed.allocations[0].ad_variant_id, "ad_107")
        self.assertIn("ad_107", fixed.rationale)
        self.assertIn("scope_1464", fixed.rationale)
        self.assertNotIn("1/100 (1.0%)", fixed.rationale)

    def test_indivisible_signed_blocks_never_split_and_maximize_projected_outcomes(self) -> None:
        scored_map = {r["case_id"]: r for r in self.repo.load_requests("marketing_requests.csv")}
        expected = {
            "case_54": ("ad_41", 150.0, 10.0),
            "case_63": ("ad_28", 131.0, 14.0),
            "case_197": ("ad_76", 142.0, 13.0),
            "case_247": ("ad_132", 107.0, 13.0),
            "case_307": ("ad_42", 151.0, 9.0),
            "case_308": ("ad_131", 112.0, 8.0),
            "case_440": ("ad_29", 138.0, 7.0),
            "case_477": ("ad_12", 116.0, 14.0),
            "case_520": ("ad_13", 123.0, 7.0),
            "case_586": ("ad_75", 139.0, 16.0),
        }
        for cid, (exp_ad, exp_amt, exp_unalloc) in expected.items():
            solved = solve_case_allocation(self.repo, scored_map[cid])
            self.assertEqual(len(solved["allocations"]), 1, f"{cid} must allocate a single complete indivisible block")
            self.assertEqual(solved["allocations"][0].ad_variant_id, exp_ad, cid)
            self.assertAlmostEqual(float(solved["allocations"][0].allocation_usd), exp_amt, places=2, msg=cid)
            self.assertAlmostEqual(float(solved["unallocated_budget_usd"]), exp_unalloc, places=2, msg=cid)

    def test_verifier_catches_rationale_allocation_contradictions(self) -> None:
        from agent.runner import _apply_deterministic_failsafe

        scored_map = {r["case_id"]: r for r in self.repo.load_requests("marketing_requests.csv")}
        # Case 129: rationale claims full $140 remains unallocated while allocating $70 to ad_25
        req129 = scored_map["case_129"]
        solved129 = solve_case_allocation(self.repo, req129)
        bad129 = CampaignPlanRow(
            case_id="case_129",
            allocations=solved129["allocations"],
            unallocated_budget_usd=solved129["unallocated_budget_usd"],
            decision_metrics=solved129["decision_metrics"],
            creative_recommendations=[],
            comparisons=[],
            evidence_refs=solved129["evidence_refs"],
            rationale="We cannot commit the remaining $140.00 budget for ad_25. Consequently, $140.00 remains unallocated.",
        )
        ok, errs = verify_campaign_plan(self.repo, req129, bad129, solved129)
        self.assertFalse(ok)
        self.assertTrue(any("contradict" in e.lower() for e in errs))

        # Fail-safe must replace the contradicting rationale with a grounded one
        fixed129 = _apply_deterministic_failsafe(self.repo, req129, bad129, solved129)
        ok_fixed, errs_fixed = verify_campaign_plan(self.repo, req129, fixed129, solved129)
        self.assertTrue(ok_fixed, f"Fail-safe rationale should pass verifier, got: {errs_fixed}")

    def test_shared_caps_in_request_text_limit_total_spend(self) -> None:
        scored_map = {r["case_id"]: r for r in self.repo.load_requests("marketing_requests.csv")}
        expected_caps = {
            "case_82": (110.0, 15.0),
            "case_207": (105.0, 15.0),
            "case_221": (115.0, 15.0),
            "case_332": (105.0, 15.0),
            "case_333": (135.0, 15.0),
            "case_375": (130.0, 15.0),
            "case_392": (125.0, 15.0),
            "case_416": (125.0, 15.0),
            "case_523": (105.0, 15.0),
        }
        for cid, (exp_tot, exp_unalloc) in expected_caps.items():
            solved = solve_case_allocation(self.repo, scored_map[cid])
            tot = round(sum(float(a.allocation_usd) for a in solved["allocations"]), 2)
            self.assertAlmostEqual(tot, exp_tot, places=2, msg=cid)
            self.assertAlmostEqual(float(solved["unallocated_budget_usd"]), exp_unalloc, places=2, msg=cid)

    def test_fixed_non_proratable_bundle_knapsack_293_and_442(self) -> None:
        scored_map = {r["case_id"]: r for r in self.repo.load_requests("marketing_requests.csv")}
        # case_293: standalone $60 Seattle ad_13 + $60 Boston ad_12 = $120, 20 orders, 10% combined
        s293 = solve_case_allocation(self.repo, scored_map["case_293"])
        a293 = {(a.ad_variant_id, a.scope.scope_id): float(a.allocation_usd) for a in s293["allocations"]}
        self.assertEqual(a293, {("ad_13", "scope_291"): 60.0, ("ad_12", "scope_292"): 60.0})
        self.assertAlmostEqual(float(s293["unallocated_budget_usd"]), 0.0, places=2)

        # case_442: per-market 12% cap disqualifies standalone Seattle (15%), picks bundle $42 + $58 = $100, $20 unalloc
        s442 = solve_case_allocation(self.repo, scored_map["case_442"])
        a442 = {(a.ad_variant_id, a.scope.scope_id): float(a.allocation_usd) for a in s442["allocations"]}
        self.assertEqual(a442, {("ad_13", "scope_293"): 42.0, ("ad_12", "scope_294"): 58.0})
        self.assertAlmostEqual(float(s442["unallocated_budget_usd"]), 20.0, places=2)

    def test_inline_worst_case_cohort_bound_642_vs_643(self) -> None:
        scored_map = {r["case_id"]: r for r in self.repo.load_requests("marketing_requests.csv")}
        # case_642: (0+2)/100 = 2.0% <= 2% -> Spanish ad_191 ($4.03 CPO) eligible & funded
        s642 = solve_case_allocation(self.repo, scored_map["case_642"])
        self.assertEqual(s642["allocations"][0].ad_variant_id, "ad_191")
        self.assertAlmostEqual(float(s642["allocations"][0].allocation_usd), 140.0, places=2)

        # case_643: (1+2)/100 = 3.0% > 2% -> Spanish ad_191 excluded, English ad_107 funded
        s643 = solve_case_allocation(self.repo, scored_map["case_643"])
        self.assertEqual(s643["allocations"][0].ad_variant_id, "ad_107")
        self.assertAlmostEqual(float(s643["allocations"][0].allocation_usd), 140.0, places=2)

    def test_placement_clearance_filter_and_verifier_guard(self) -> None:
        scored_map = {r["case_id"]: r for r in self.repo.load_requests("marketing_requests.csv")}
        expected_ads = {
            "case_61": ("ad_64", "scope_1087"),
            "case_64": ("ad_132", "scope_1089"),
            "case_157": ("ad_98", "scope_1141"),
            "case_267": ("ad_47", "scope_1194"),
            "case_304": ("ad_124", "scope_1227"),
            "case_326": ("ad_61", "scope_1240"),
            "case_407": ("ad_51", "scope_1279"),
            "case_452": ("ad_72", "scope_1297"),
            "case_516": ("ad_11", "scope_1325"),
        }
        for cid, (exp_ad, exp_sc) in expected_ads.items():
            solved = solve_case_allocation(self.repo, scored_map[cid])
            self.assertEqual(solved["allocations"][0].ad_variant_id, exp_ad, cid)
            self.assertEqual(solved["allocations"][0].scope.scope_id, exp_sc, cid)

        # Verifier must reject funding uncleared ad_97 on case_157
        req157 = scored_map["case_157"]
        solved157 = solve_case_allocation(self.repo, req157)
        bad_plan = CampaignPlanRow(
            case_id="case_157",
            allocations=[AllocationItem(ad_variant_id="ad_97", scope=ScopeRef(scope_id="scope_1141"), allocation_usd=130)],
            unallocated_budget_usd=0.0,
            decision_metrics=solved157["decision_metrics"],
            creative_recommendations=[],
            comparisons=[],
            evidence_refs=solved157["evidence_refs"],
            rationale="Allocate $130 to ad_97 in scope_1141 ($4.50 CPO, 7.41% <= 10%).",
        )
        ok, errs = verify_campaign_plan(self.repo, req157, bad_plan, solved157)
        self.assertFalse(ok)
        self.assertTrue(any("placement-approval" in e.lower() for e in errs))

    def test_signed_reconciliation_overrides_operational_dashboard(self) -> None:
        scored_map = {r["case_id"]: r for r in self.repo.load_requests("marketing_requests.csv")}
        # case_323: signed outcome-report_2200 = 13 for ad_01 ($8.60 CPO) vs ad_05 17 ($6.58 CPO) -> ad_05 ($120)
        s323 = solve_case_allocation(self.repo, scored_map["case_323"])
        self.assertEqual(s323["allocations"][0].ad_variant_id, "ad_05")
        self.assertAlmostEqual(float(s323["allocations"][0].allocation_usd), 120.0, places=2)
        dm01_323 = next(m for m in s323["decision_metrics"] if m.ad_variant_id == "ad_01")
        self.assertEqual(dm01_323.qualifying_outcomes, 13)

        # case_164: signed 23 outcomes ($4.86 CPO) for ad_01 -> ad_01 ($120)
        s164 = solve_case_allocation(self.repo, scored_map["case_164"])
        self.assertEqual(s164["allocations"][0].ad_variant_id, "ad_01")
        dm01_164 = next(m for m in s164["decision_metrics"] if m.ad_variant_id == "ad_01")
        self.assertEqual(dm01_164.qualifying_outcomes, 23)
        self.assertAlmostEqual(float(dm01_164.primary.value), 4.86, places=2)

        # Verifier must reject a plan funding ad_01 on case_323 with operational dashboard count 27
        bad_dms = [m.model_copy(deep=True) for m in s323["decision_metrics"]]
        for m in bad_dms:
            if m.ad_variant_id == "ad_01":
                m.qualifying_outcomes = 27
        bad_plan = CampaignPlanRow(
            case_id="case_323",
            allocations=[AllocationItem(ad_variant_id="ad_01", scope=ScopeRef(scope_id="scope_490"), allocation_usd=120)],
            unallocated_budget_usd=0.0,
            decision_metrics=bad_dms,
            creative_recommendations=[],
            comparisons=[],
            evidence_refs=s323["evidence_refs"],
            rationale="Allocate $120 to ad_01 in scope_490 based on 27 kit requests.",
        )
        ok, errs = verify_campaign_plan(self.repo, scored_map["case_323"], bad_plan, s323)
        self.assertFalse(ok)
        self.assertTrue(any("operational dashboard" in e.lower() for e in errs))


if __name__ == "__main__":
    unittest.main()
