#pragma once

// Composition of the Qwen4-35B-A3B forward pass: embedding, 40 decoder layers
// (PLE at layer 1, attention GR, GDN or QSA mixer, MLP GR, GPU-resident NVFP4 MoE),
// final mixer + lm_head, and the MTP draft layer. Every launch goes to the caller's stream;
// nothing allocates or synchronizes, so decode/verify bodies are CUDA-graph capturable.
#include "kernels/linear/linear.h"
#include "kernels/moe/moe.h"
#include "model/state.h"
#include "model/weights.h"
#include "model/workspace.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace qwengine::model {

enum class Pass : uint8_t { Prefill, Decode, Verify };

struct StepIo {
    int32_t T                = 0;
    const int32_t* tokens    = nullptr;  // device [T]
    const int32_t* positions = nullptr;  // device [T], consecutive
    Pass pass                = Pass::Prefill;
    // Prefill only: host copy of positions[T-1] (sizes the indexer score grid).
    int32_t last_position    = 0;
};

struct ForwardContext {
    const ModelWeights* weights          = nullptr;
    ModelState* state                    = nullptr;
    Workspace* ws                        = nullptr;
    const uint8_t* ple_rows              = nullptr;  // device-visible staged FP8 n-gram rows
    float ple_weight_scale               = 1.0f;
    bool dense_bf16                      = false;
    kernels::Fp8LinearPath fp8_path      = kernels::Fp8LinearPath::Auto;
    kernels::CublasLtContext* cublas     = nullptr;
    // Background stream for GDN/PLE verify folds overlapped with MTP drafting.
    cudaStream_t bg_stream               = nullptr;
    // Auxiliary stream for short parallel branches inside a layer (GDN ab+gating, QSA indexer,
    // MoE shared expert).
    cudaStream_t aux_stream              = nullptr;
};

class Forward {
public:
    explicit Forward(const ForwardContext& ctx);
    ~Forward();
    Forward(const Forward&)            = delete;
    Forward& operator=(const Forward&) = delete;

    void set_workspace(Workspace& workspace) noexcept { ctx_.ws = &workspace; }

    void embed(const StepIo& io, cudaStream_t s);
    void layer(int32_t l, const StepIo& io, cudaStream_t s);
    void final_mixer(const MixerWeights& w, const float* X, int32_t rows, __nv_bfloat16* mix_out,
                     cudaStream_t s);
    void lm_head(const __nv_bfloat16* mix, int32_t rows, float* logits, cudaStream_t s);
    void draft_head(const __nv_bfloat16* mix, int32_t rows, float* logits, cudaStream_t s);
    void mtp_layer(const float* x_src, const StepIo& io, cudaStream_t s);

    // Background branch (verify GDN/PLE folds overlapped with MTP drafts).
    cudaStream_t fork_background(cudaStream_t s);
    void join_background(cudaStream_t s);

    [[nodiscard]] const ForwardContext& context() const noexcept { return ctx_; }

private:
    void dense(const __nv_bfloat16* x, int32_t T, const Fp8Weight& w,
               const kernels::LinearEpilogueParams& ep, cudaStream_t s);
    void dense(const __nv_bfloat16* x, int32_t T, const Bf16Weight& w,
               const kernels::LinearEpilogueParams& ep, cudaStream_t s);
    void gr_front(const float* X, int32_t T, const float* hc_norm, const __nv_bfloat16* inject,
                  const Fp8Weight& down, cudaStream_t s);
    void gr_read(const GrWeights& w, const float* X, int32_t T, cudaStream_t s);
    void ple(const StepIo& io, cudaStream_t s);
    void gdn(int32_t l, const StepIo& io, cudaStream_t s);
    void qsa(const QsaWeights& w, int32_t cache, float* X, const StepIo& io, cudaStream_t s);
    void moe(const MoeWeights& w, int32_t l, float* X, const StepIo& io, cudaStream_t s);

    cudaStream_t fork_aux(const StepIo& io, cudaStream_t s);
    void join_aux(cudaStream_t s);

    ForwardContext ctx_;
    cudaEvent_t bg_fork_  = nullptr;
    cudaEvent_t bg_join_  = nullptr;
    bool bg_pending_      = false;
    cudaEvent_t aux_fork_ = nullptr;
    cudaEvent_t aux_join_ = nullptr;
};

}  // namespace qwengine::model
