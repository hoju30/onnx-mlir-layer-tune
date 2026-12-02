import copy
import unittest

from agentic_mpq.graph import GraphError, annotate_stats, build_graph


def residual_model():
    return {
        "model_id": "residual-test", "inputs": [{"name": "x", "shape": [1, 4], "dtype": "FLOAT"}],
        "initializers": [{"name": "w", "shape": [4, 4]}, {"name": "bias", "shape": [4]}],
        "nodes": [
            {"name": "linear", "op_type": "MatMul", "input": ["x", "w"], "output": ["h"]},
            {"name": "bias-add", "op_type": "Add", "input": ["h", "bias"], "output": ["b"]},
            {"name": "activation", "op_type": "Relu", "input": ["b"], "output": ["a"]},
            {"name": "residual", "op_type": "Add", "input": ["a", "x"], "output": ["y"]},
        ],
        "value_info": [{"name": n, "shape": [1, 4]} for n in ["h", "b", "a"]],
        "outputs": [{"name": "y", "shape": [1, 4]}],
    }


def swiglu_model():
    return {
        "inputs": [{"name": "x", "shape": [1, 4]}],
        "initializers": [{"name": name, "shape": [4, 4]} for name in ["wg", "wu", "wd"]],
        "nodes": [
            {"op_type": "MatMul", "input": ["x", "wg"], "output": ["g"]},
            {"op_type": "MatMul", "input": ["x", "wu"], "output": ["u"]},
            {"op_type": "Sigmoid", "input": ["g"], "output": ["sig"]},
            {"op_type": "Mul", "input": ["sig", "g"], "output": ["silu"]},
            {"op_type": "Mul", "input": ["u", "silu"], "output": ["m"]},
            {"op_type": "MatMul", "input": ["m", "wd"], "output": ["y"]},
        ],
        "value_info": [{"name": n, "shape": [1, 4]} for n in ["g", "u", "sig", "silu", "m"]],
        "outputs": [{"name": "y", "shape": [1, 4]}],
    }


class GraphTests(unittest.TestCase):
    def test_residual_detects_skip_without_misclassifying_bias(self):
        graph = build_graph(residual_model())
        patterns = graph["pattern_report"]["patterns"]
        self.assertEqual(len(patterns), 1)
        self.assertEqual(patterns[0]["pattern_type"], "RESIDUAL")
        self.assertEqual(patterns[0]["match_status"], "VERIFIED")
        self.assertIn("op:main:y", patterns[0]["member_op_ids"])
        self.assertEqual(set(patterns[0]["member_op_ids"]),
                         {"op:main:h", "op:main:b", "op:main:a", "op:main:y"})
        self.assertEqual(patterns[0]["entry_tensors"], ["tensor:main:x"])
        self.assertEqual(patterns[0]["exit_tensors"], ["tensor:main:y"])
        self.assertEqual(graph["interaction_candidates"][0]["status"], "CANDIDATE")
        self.assertNotIn("interaction_value", graph["interaction_candidates"][0])
        weight = next(n for n in graph["nodes"] if n.get("value_name") == "w")
        self.assertEqual(weight["kind"], "INITIALIZER")
        self.assertEqual(weight["tensor_role"], "WEIGHT")

    def test_swiglu_matches_dataflow_and_assigns_projection_roles(self):
        graph = build_graph(swiglu_model())
        blocks = graph["pattern_report"]["patterns"]
        self.assertEqual(len(blocks), 1)
        block = blocks[0]
        self.assertEqual(block["pattern_type"], "SWIGLU")
        self.assertEqual(block["match_status"], "VERIFIED")
        self.assertEqual(block["roles"]["op:main:g"], "gate")
        self.assertEqual(block["roles"]["op:main:u"], "up")
        self.assertEqual(block["roles"]["op:main:y"], "down")
        broken = swiglu_model()
        broken["nodes"][3]["input"] = ["sig", "u"]
        self.assertEqual(build_graph(broken)["pattern_report"]["patterns"], [])

    def test_optional_input_keeps_original_operand_index(self):
        model = {"inputs": ["x", "scale"], "nodes": [{"op_type": "Resize", "input": ["x", "", "scale"], "output": ["y"]}], "outputs": ["y"]}
        graph = build_graph(model)
        scale = next(e for e in graph["edges"] if e["type"] == "CONSUMES" and e["from"] == "tensor:main:scale")
        self.assertEqual(scale["input_index"], 2)

    def test_dangling_reference_is_rejected(self):
        model = residual_model()
        model["nodes"][0]["input"][0] = "not_defined"
        with self.assertRaisesRegex(GraphError, "DANGLING_REFERENCE"):
            build_graph(model)

    def test_duplicate_producer_including_graph_input_is_rejected(self):
        for output in ["x", "h"]:
            with self.subTest(output=output):
                model = residual_model()
                model["nodes"][-1]["output"] = [output]
                with self.assertRaisesRegex(GraphError, "DUPLICATE_PRODUCER"):
                    build_graph(model)

    def test_cycle_is_rejected(self):
        model = {"nodes": [
            {"op_type": "Identity", "input": ["b"], "output": ["a"]},
            {"op_type": "Identity", "input": ["a"], "output": ["b"]}], "outputs": ["b"]}
        with self.assertRaisesRegex(GraphError, "CYCLIC_GRAPH"):
            build_graph(model)

    def test_stable_ids_survive_node_order_and_duplicate_names(self):
        model = swiglu_model()
        for node in model["nodes"]:
            node["name"] = "duplicate-name"
        graph = build_graph(model)
        shuffled = copy.deepcopy(model)
        shuffled["nodes"] = list(reversed(shuffled["nodes"]))
        rebuilt = build_graph(shuffled)
        self.assertEqual({n["id"] for n in graph["nodes"]}, {n["id"] for n in rebuilt["nodes"]})
        self.assertFalse(rebuilt["validation"]["source_topological_order"])
        self.assertEqual(graph["validation"]["topological_op_ids"], rebuilt["validation"]["topological_op_ids"])

    def test_unknown_shapes_do_not_become_verified_or_synthetic_dimensions(self):
        model = residual_model()
        model["inputs"] = ["x"]
        graph = build_graph(model)
        self.assertEqual(graph["pattern_report"]["patterns"][0]["match_status"], "PARTIAL")
        x = next(n for n in graph["nodes"] if n.get("value_name") == "x")
        self.assertIsNone(x["shape"])

    def test_control_flow_and_custom_semantics_are_explicitly_unsupported(self):
        model = {"inputs": ["x"], "nodes": [{"op_type": "If", "input": ["x"], "output": ["y"]},
                  {"domain": "custom", "op_type": "MatMul", "input": ["y", "x"], "output": ["z"]}], "outputs": ["z"]}
        unsupported = build_graph(model)["pattern_report"]["unsupported"]
        self.assertEqual({r["reason"] for r in unsupported}, {"NESTED_CONTROL_FLOW_NOT_EXTRACTED", "CUSTOM_OPERATOR_SEMANTICS_UNKNOWN"})

    def test_annotations_validate_target_axis_and_version(self):
        graph = build_graph(residual_model())
        record = {"target_id": "site:main:x", "axis": 1, "sample_set_id": "calib-v1",
                  "transform_version": "none", "stats_version": "stats-v1", "mean": 0.2}
        annotated = annotate_stats(graph, [record])
        self.assertNotIn("statistics", graph["annotations"])
        self.assertEqual(annotated["annotations"]["statistics"][0]["mean"], 0.2)
        for change, code in [({"target_id": "site:main:missing"}, "INVALID_TARGET"),
                             ({"axis": 3}, "INVALID_AXIS"),
                             ({"graph_version": "stale"}, "STALE_ARTIFACT")]:
            with self.subTest(code=code):
                with self.assertRaisesRegex(GraphError, code):
                    annotate_stats(graph, [{**record, **change}])


if __name__ == "__main__":
    unittest.main()
