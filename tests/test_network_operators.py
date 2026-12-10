from model_analysis.network_count_utils import _network_model_result
from model_analysis.network_operators import operator_for_api


def test_conventional_pytorch_boundaries_keep_linear_and_dtype_conversion_separate():
    assert operator_for_api("torch.nn.Linear") == operator_for_api("torch.nn.functional.linear") == "Linear"
    assert operator_for_api("torch.bmm") == "BatchMatMul"
    assert operator_for_api("torch.nn.functional.scaled_dot_product_attention") == "Attention"
    assert operator_for_api("torch.ao.nn.quantized.dynamic.Linear") == "QLinear"
    assert operator_for_api("torch.nn.functional.conv2d") == "Conv2D"
    assert operator_for_api("torch.nn.functional.softmax") == "Softmax"
    assert operator_for_api("torch.Tensor.to", explicit_dtype=True) == "Convert"
    assert operator_for_api("torch.Tensor.to") is None
    assert operator_for_api("torch.add") is None
    assert operator_for_api("torch.Tensor.sub_") is None
    assert operator_for_api("some_package.linear") is None


def test_only_positive_expanded_network_evidence_can_enter_the_count_table():
    linear = {"raw_op": "torch.nn.Linear", "operator": "Linear", "scope": "network_forward_definition_subset",
              "component": "text_encoder", "count": 24, "basis": "network_forward"}
    rows = [linear, dict(linear), {**linear, "basis": "source_site", "count": 9},
            {**linear, "scope": "reference", "count": 100}, {**linear, "scope": "graph", "count": 200},
            {**linear, "raw_op": "custom.linear", "count": 22}]
    result = _network_model_result({"model_id": "org/model"}, [{}], {"counts": rows}, [])
    assert result["has_issues"] is True
    assert [row[:6] for row in result["rows"]] == [
        ("text_encoder", "forward", "resolved_component_subset", "torch.nn.Linear", "Linear", 24)]


def test_count_normalization_drops_output_evidence_without_changing_valid_values():
    evidence = [{"url": "https://example.test/source.py", "source": {"text": "unused output data" * 100}}]
    row = {"raw_op": "torch.nn.Linear", "operator": "Linear", "component": "vision", "count": 3,
           "basis": "network_forward", "entry_class": "Vision", "entry_method": "forward",
           "evidence": evidence, "notes": ["output-only annotation"]}
    value = _network_model_result({"model_id": "org/model"}, [], {"counts": [row]}, [])
    assert value == {"has_issues": False, "rows": [("vision", "Vision.forward", "resolved_component_subset",
                                                  "torch.nn.Linear", "Linear", 3, None, None)]}
    assert evidence[0]["source"]["text"]  # Input evidence is not mutated.
