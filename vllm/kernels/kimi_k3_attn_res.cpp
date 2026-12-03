// Registers the image's build of Kimi K3's native AttnRes kernel as
// tinfoil.kimi_k3_attn_res, with the schema of the op in vllm._C.
//
// The kernel is upstream's csrc/kimi_k3/attn_res_kernel.cu with patch 0064,
// compiled with its entry point renamed (see the Dockerfile) so that this
// library and upstream's extension share no symbol.
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>

#include <cstdint>
#include <optional>

void tinfoil_kimi_k3_attn_res(torch::stable::Tensor& prefix,
                              std::optional<torch::stable::Tensor> delta,
                              torch::stable::Tensor& blocks,
                              torch::stable::Tensor const& norm_weight,
                              torch::stable::Tensor const& qk_weight,
                              std::optional<torch::stable::Tensor> output_norm_weight,
                              torch::stable::Tensor& output, int64_t num_blocks,
                              int64_t block_write_idx, double eps,
                              double output_norm_eps);

STABLE_TORCH_LIBRARY_FRAGMENT(tinfoil, ops) {
  ops.def(
      "kimi_k3_attn_res("
      "Tensor! prefix, Tensor? delta, Tensor! blocks, Tensor norm_weight, "
      "Tensor qk_weight, Tensor? output_norm_weight, Tensor! output, "
      "int num_blocks, "
      "int block_write_idx, float eps, "
      "float output_norm_eps) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(tinfoil, CUDA, ops) {
  ops.impl("kimi_k3_attn_res", TORCH_BOX(&tinfoil_kimi_k3_attn_res));
}
