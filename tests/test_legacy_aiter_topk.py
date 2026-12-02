"""Legacy AITER routing must preserve padding and shared IDs across replay."""
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.hip, reason="ROCm GPU required"
)


def test_qwen_topk_padding_and_graph_replay(monkeypatch):
    from atom.model_ops import topK

    torch.manual_seed(7)
    rows, experts, k = 16, 512, 10
    logits = torch.randn(rows, experts + 1, device="cuda", dtype=torch.float32)
    weights = torch.empty(rows, k + 1, device="cuda", dtype=torch.float32)
    ids = torch.full((rows, k + 1), experts, device="cuda", dtype=torch.int32)
    valid = torch.tensor([5], device="cuda", dtype=torch.int32)
    monkeypatch.setattr(topK, "topk_meta_rows", lambda n: (weights[:n], ids[:n]))
    monkeypatch.setattr(topK, "_aiter_topk_has_valid_rows", lambda: False)
    monkeypatch.setattr(topK, "triton_topk_softmax_rows", lambda *args: None)

    def route():
        return topK.rocm_aiter_topk_softmax_impl(
            logits, k, True, 1, experts, "sigmoid", valid
        )

    # Compile and allocate workspaces before graph capture.
    route()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        route()

    ref_values, ref_ids = torch.topk(logits[:, :experts], k, dim=-1)
    ref_weights = ref_values.softmax(dim=-1)
    for count in (5, rows, 3, rows):
        valid.fill_(count)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(ids[:count, :k], ref_ids[:count].int())
        torch.testing.assert_close(weights[:count, :k], ref_weights[:count], atol=1e-6, rtol=1e-5)
        assert torch.all(ids[count:, :k] == -1)
        assert torch.all(weights[count:, :k] == 0)
        assert torch.all(ids[:, k] == experts)
        torch.testing.assert_close(weights[:, k], logits[:, experts].sigmoid(), atol=1e-6, rtol=1e-5)
