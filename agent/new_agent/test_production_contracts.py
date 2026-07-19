"""Lightweight contract tests for production-hardening helpers.

Run with:
    python -m unittest agent.new_agent.test_production_contracts
"""

from __future__ import annotations

import json
import unittest

from .policy import validate_tool_call
from .schemas import HRMDecision, HRMResult, ToolStatus
from .tools import request_as_dispatch, search_manual


class ProductionContractTests(unittest.TestCase):
    def test_hrm_result_keeps_legacy_and_standard_decisions(self):
        payload = HRMResult(
            status=ToolStatus.OK.value,
            decision=HRMDecision.DEFECT_CONFIRMED,
            customer_message="AS 방문이 필요합니다.",
        ).to_tool_payload()

        self.assertEqual(payload["hrm_decision"], "Defect")
        self.assertEqual(payload["hrm_decision_code"], "DEFECT_CONFIRMED")
        self.assertEqual(payload["hrm_description"], "AS 방문이 필요합니다.")

    def test_policy_blocks_hrm_without_identifier(self):
        decision = validate_tool_call("execute_hrm_check", {}, {}, {})
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.status, ToolStatus.MISSING_IDENTIFIER.value)

    def test_policy_blocks_as_dispatch_without_required_fields(self):
        decision = validate_tool_call(
            "request_as_dispatch",
            {"address": "서울", "available_time": "내일"},
            {},
            {},
        )
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.status, ToolStatus.MISSING_FIELDS.value)

    def test_manual_registry_returns_not_available_for_unknown_product(self):
        payload = json.loads(search_manual.invoke({"query": "사용법", "product_type": "세탁기"}))
        self.assertEqual(payload["status"], ToolStatus.MANUAL_NOT_AVAILABLE.value)

    def test_as_dispatch_tool_reports_missing_fields(self):
        payload = json.loads(
            request_as_dispatch.invoke(
                {"address": "", "available_time": "내일", "phone_number": ""}
            )
        )
        self.assertEqual(payload["status"], ToolStatus.MISSING_FIELDS.value)


if __name__ == "__main__":
    unittest.main()
