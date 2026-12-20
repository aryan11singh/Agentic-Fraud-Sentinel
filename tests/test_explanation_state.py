import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from src.agents.state import FraudDetectionState


class ExplanationStateTest(unittest.TestCase):
    def test_shap_features_survive_graph_state_and_report(self):
        feature = {"feature": "amount", "shap_value": 0.25, "actual_value": 42}
        adapter = ModuleType("src.explainibility.shap_explainer")
        adapter.explain_single_prediction = lambda *args, **kwargs: {
            "top_features": [feature]
        }
        model = SimpleNamespace(
            get_booster=lambda: SimpleNamespace(feature_names=["amount"])
        )
        model_bundle = {"model": model, "threshold": 0.5}
        nodes_path = Path(__file__).resolve().parents[1] / "src/agents/nodes.py"
        spec = importlib.util.spec_from_file_location("nodes_under_test", nodes_path)
        nodes = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {adapter.__name__: adapter}), patch(
            "joblib.load", side_effect=[model_bundle, object()]
        ):
            spec.loader.exec_module(nodes)

        state = {
            "transaction_id": "test",
            "transaction_data": {"amount": 42},
            "fraud_probability": 0.8,
            "risk_level": "high",
            "decision": "deny",
            "requires_human": True,
            "policy_reasoning": "test",
            "explanation_text": None,
        }
        update = nodes.explainer_node(state)
        # LangGraph stores only fields declared in the shared state schema.
        state.update(
            {key: value for key, value in update.items()
             if key in FraudDetectionState.__annotations__}
        )
        report = nodes.report_node(state)["final_report"]
        self.assertEqual(report["shap_top_features"], [feature])


if __name__ == "__main__":
    unittest.main()
