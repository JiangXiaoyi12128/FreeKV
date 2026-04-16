#include <torch/extension.h>

torch::Tensor unified_forward(
    torch::Tensor xq,
    torch::Tensor xk,
    torch::Tensor xv,
    torch::Tensor cache_k,
    torch::Tensor cache_v,
    torch::Tensor cache_q_prev,
    torch::Tensor cache_score_prev,
    torch::Tensor ws_O,
    int start_pos,
    float perfect_threshold,
    float sm_scale,
    c10::optional<torch::Tensor> mask
);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Score-Cache Attention optimized CUDA engine";
    m.def(
        "unified_forward",
        &unified_forward,
        "KV write + routing + GQA decode + score cache update",
        py::arg("xq"), py::arg("xk"), py::arg("xv"),
        py::arg("cache_k"), py::arg("cache_v"),
        py::arg("cache_q_prev"), py::arg("cache_score_prev"),
        py::arg("ws_O"),
        py::arg("start_pos"),
        py::arg("perfect_threshold"),
        py::arg("sm_scale"),
        py::arg("mask") = py::none());
}
