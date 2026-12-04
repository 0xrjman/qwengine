#include "model/step_kernels.h"

#include "core/device.h"
#include "core/model_dims.h"

#include <stdexcept>

namespace qwengine::model {
namespace {

__global__ void copy16_kernel(int4* dst, const int4* src, int n) {
  for (int i = int(threadIdx.x); i < n; i += int(blockDim.x)) dst[i] = src[i];
}

__global__ void finish_single_kernel(const StepInDev* in, StepOutDev* out) {
  if (threadIdx.x != 0) return;
  out->licensed_count = 1;
  out->accepted = 0;
  out->anchor = out->licensed[0];
  out->length = in->length + 1;
}

__global__ void set_commit_kernel(const StepOutDev* out, kernels::GdnStepControl* control) {
  if (threadIdx.x == 0) control->commit = out->accepted + 1;
}

__global__ void logit_gaps_kernel(const float* logits, StepOutDev* out) {
  __shared__ float first[256], second[256];
  const int lane = threadIdx.x;
  const float* row = logits + std::size_t(blockIdx.x) * dims::kVocab;
  float a = -INFINITY, b = -INFINITY;
  for (int i = lane; i < dims::kVocab; i += blockDim.x) {
    const float v = row[i];
    if (v >= a) { b = a; a = v; }
    else b = fmaxf(b, v);
  }
  first[lane] = a;
  second[lane] = b;
  __syncthreads();
  for (int stride = 128; stride; stride >>= 1) {
    if (lane < stride) {
      second[lane] = fmaxf(fminf(first[lane], first[lane + stride]),
                           fmaxf(second[lane], second[lane + stride]));
      first[lane] = fmaxf(first[lane], first[lane + stride]);
    }
    __syncthreads();
  }
  if (lane == 0) out->target_gap[blockIdx.x] = first[0] - second[0];
}

__global__ void mtp_transition_kernel(const StepInDev* in, const StepOutDev* out, int32_t T,
                                      StepScratch* scratch) {
  const int32_t A = out->accepted;
  const int j = threadIdx.x;
  if (j < T) scratch->alignment_ids[j] = j < A ? in->tokens[j + 1] : out->anchor;
  if (j < 4) scratch->ar_positions[j] = in->positions[0] + A + 1 + j;
}

__global__ void select_accepted_kernel(const float* src, StepOutDev* out, float* dst,
                                       StepScratch* scratch, StepDraftDists* dists) {
  const int32_t A = out->accepted;
  const float4* s = reinterpret_cast<const float4*>(src + std::size_t(A) * dims::kStreamHidden);
  float4* d = reinterpret_cast<float4*>(dst);
  for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < dims::kStreamHidden / 4;
       i += blockDim.x * gridDim.x)
    d[i] = s[i];
  if (blockIdx.x != 0) return;
  constexpr int kWords = int(sizeof(kernels::DraftDistribution) / sizeof(int32_t));
  if (int(threadIdx.x) < kWords)
    reinterpret_cast<int32_t*>(&dists->next[0])[threadIdx.x] =
        reinterpret_cast<const int32_t*>(&dists->bridge[A])[threadIdx.x];
  if (threadIdx.x == 0) {
    const int32_t tok = scratch->mtp_token[A];
    out->mtp_drafts[0] = tok;
    scratch->ar_token[0] = tok;
  }
}

__global__ void ar_advance_kernel(const float* src, float* dst, StepOutDev* out,
                                  StepScratch* scratch, int32_t i) {
  const float4* s = reinterpret_cast<const float4*>(src);
  float4* d = reinterpret_cast<float4*>(dst);
  for (int t = threadIdx.x + blockIdx.x * blockDim.x; t < dims::kStreamHidden / 4;
       t += blockDim.x * gridDim.x)
    d[t] = s[t];
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    const int32_t tok = scratch->mtp_token[0];
    out->mtp_drafts[i + 1] = tok;
    scratch->ar_token[i + 1] = tok;
  }
}

__global__ void gather_rows_kernel(const uint8_t* src_codes, const __nv_bfloat16* src_scales,
                                   const int32_t* vocab, int32_t k, uint8_t* dst_codes,
                                   __nv_bfloat16* dst_scales) {
  const int32_t row = blockIdx.x;
  const int32_t src = vocab[row];
  const auto* s = reinterpret_cast<const uint4*>(src_codes + std::size_t(src) * k);
  auto* d = reinterpret_cast<uint4*>(dst_codes + std::size_t(row) * k);
  for (int i = threadIdx.x; i < k / 16; i += blockDim.x) d[i] = s[i];
  if (threadIdx.x == 0) dst_scales[row] = src_scales[src];
}

__global__ void ablate_delta_add_kernel(float* __restrict__ X, const float* __restrict__ delta,
                                        const float* __restrict__ dir1,
                                        const float* __restrict__ weight1_ptr,
                                        const float* __restrict__ dir2,
                                        const float* __restrict__ weight2_ptr) {
  const int idx = blockIdx.x;  // t * 4 + s
  const int tid = threadIdx.x;
  const float w1 = *weight1_ptr;
  const float w2 = (dir2 && weight2_ptr) ? *weight2_ptr : 0.0f;
  const std::size_t base = std::size_t(idx) * dims::kHidden;
  float* xrow = X + base;
  const float* drow = delta + base;
  if (w1 == 0.0f && w2 == 0.0f) {
    for (int d = tid; d < dims::kHidden; d += blockDim.x) xrow[d] += drow[d];
    return;
  }
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  for (int d = tid; d < dims::kHidden; d += blockDim.x) {
    const float v = drow[d];
    if (w1 != 0.0f) acc1 += dir1[d] * v;
    if (w2 != 0.0f) acc2 += dir2[d] * v;
  }
  __shared__ float smem1[256];
  __shared__ float smem2[256];
  smem1[tid] = acc1;
  smem2[tid] = acc2;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      smem1[tid] += smem1[tid + stride];
      smem2[tid] += smem2[tid + stride];
    }
    __syncthreads();
  }
  const float s1 = w1 * smem1[0];
  const float s2 = w2 * smem2[0];
  for (int d = tid; d < dims::kHidden; d += blockDim.x) {
    float out = drow[d];
    if (w1 != 0.0f) out -= s1 * dir1[d];
    if (w2 != 0.0f) out -= s2 * dir2[d];
    xrow[d] += out;
  }
}

__global__ void log_softmax_topk_kernel(const float* __restrict__ logits, int32_t vocab, int32_t K,
                                        float* __restrict__ out_vals,
                                        int32_t* __restrict__ out_ids) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const float* x = logits + std::size_t(row) * vocab;
  __shared__ float sval[256];
  __shared__ int32_t sidx[256];

  float local_max = -INFINITY;
  for (int i = tid; i < vocab; i += 256) local_max = fmaxf(local_max, x[i]);
  sval[tid] = local_max;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) sval[tid] = fmaxf(sval[tid], sval[tid + s]);
    __syncthreads();
  }
  const float rmax = sval[0];

  float local_sum = 0.0f;
  for (int i = tid; i < vocab; i += 256) local_sum += expf(x[i] - rmax);
  sval[tid] = local_sum;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) sval[tid] += sval[tid + s];
    __syncthreads();
  }
  const float lse = rmax + logf(sval[0]);

  float prev_val = INFINITY;
  int32_t prev_id = -1;
  for (int k = 0; k < K; ++k) {
    float bv = -INFINITY;
    int32_t bi = vocab;
    for (int i = tid; i < vocab; i += 256) {
      const float v = x[i];
      if ((v < prev_val || (v == prev_val && i > prev_id)) &&
          (v > bv || (v == bv && i < bi))) {
        bv = v;
        bi = i;
      }
    }
    sval[tid] = bv;
    sidx[tid] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
      if (tid < s) {
        const float ov = sval[tid + s];
        const int32_t oi = sidx[tid + s];
        if (ov > sval[tid] || (ov == sval[tid] && oi < sidx[tid])) {
          sval[tid] = ov;
          sidx[tid] = oi;
        }
      }
      __syncthreads();
    }
    prev_val = sval[0];
    prev_id = sidx[0];
    if (tid == 0) {
      out_vals[std::size_t(row) * K + k] = prev_val - lse;
      out_ids[std::size_t(row) * K + k] = prev_id;
    }
    __syncthreads();
  }
}

__global__ void log_softmax_gather_kernel(const float* __restrict__ logits, int32_t vocab,
                                          const int32_t* __restrict__ ref_ids, int32_t K,
                                          float* __restrict__ out_lp,
                                          int32_t* __restrict__ out_argmax) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const float* x = logits + std::size_t(row) * vocab;
  __shared__ float sval[256];
  __shared__ int32_t sidx[256];

  float bv = -INFINITY;
  int32_t bi = vocab;
  for (int i = tid; i < vocab; i += 256) {
    const float v = x[i];
    if (v > bv || (v == bv && i < bi)) {
      bv = v;
      bi = i;
    }
  }
  sval[tid] = bv;
  sidx[tid] = bi;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      const float ov = sval[tid + s];
      const int32_t oi = sidx[tid + s];
      if (ov > sval[tid] || (ov == sval[tid] && oi < sidx[tid])) {
        sval[tid] = ov;
        sidx[tid] = oi;
      }
    }
    __syncthreads();
  }
  const float rmax = sval[0];
  if (tid == 0 && out_argmax != nullptr) out_argmax[row] = sidx[0];

  float local_sum = 0.0f;
  for (int i = tid; i < vocab; i += 256) local_sum += expf(x[i] - rmax);
  sval[tid] = local_sum;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) sval[tid] += sval[tid + s];
    __syncthreads();
  }
  const float lse = rmax + logf(sval[0]);
  const int32_t* ids = ref_ids + std::size_t(row) * K;
  float* dst = out_lp + std::size_t(row) * K;
  for (int k = tid; k < K; k += 256) dst[k] = x[ids[k]] - lse;
}

}  // namespace

void step_copy(void* dst, const void* src, std::size_t bytes, cudaStream_t s) {
  if (bytes % 16 != 0) throw std::invalid_argument("step_copy: size must be a multiple of 16");
  copy16_kernel<<<1, 32, 0, s>>>(static_cast<int4*>(dst), static_cast<const int4*>(src), int(bytes / 16));
  CUDA_CHECK(cudaGetLastError());
}

void step_finish_single(const StepInDev* in, StepOutDev* out, cudaStream_t s) {
  finish_single_kernel<<<1, 32, 0, s>>>(in, out);
  CUDA_CHECK(cudaGetLastError());
}

void step_logit_gaps(const float* logits, int32_t rows, StepOutDev* out, cudaStream_t s) {
  logit_gaps_kernel<<<rows, 256, 0, s>>>(logits, out);
  CUDA_CHECK(cudaGetLastError());
}

void step_set_gdn_commit(const StepOutDev* out, kernels::GdnStepControl* control, cudaStream_t s) {
  set_commit_kernel<<<1, 32, 0, s>>>(out, control);
  CUDA_CHECK(cudaGetLastError());
}

void step_mtp_transition(const StepInDev* in, const StepOutDev* out, int32_t T,
                         StepScratch* scratch, cudaStream_t s) {
  mtp_transition_kernel<<<1, 32, 0, s>>>(in, out, T, scratch);
  CUDA_CHECK(cudaGetLastError());
}

void step_select_accepted(const float* src, StepOutDev* out, float* dst, StepScratch* scratch,
                          StepDraftDists* dists, cudaStream_t s) {
  select_accepted_kernel<<<dims::kStreamHidden / (4 * 256), 256, 0, s>>>(src, out, dst, scratch, dists);
  CUDA_CHECK(cudaGetLastError());
}

void step_ar_advance(const float* src, float* dst, StepOutDev* out, StepScratch* scratch,
                     int32_t i, cudaStream_t s) {
  ar_advance_kernel<<<dims::kStreamHidden / (4 * 256), 256, 0, s>>>(src, dst, out, scratch, i);
  CUDA_CHECK(cudaGetLastError());
}

void gather_fp8_rows(const uint8_t* src_codes, const __nv_bfloat16* src_scales, const int32_t* vocab,
                     int32_t rows, int32_t k, uint8_t* dst_codes, __nv_bfloat16* dst_scales,
                     cudaStream_t s) {
  if (k % 16 != 0) throw std::invalid_argument("gather_fp8_rows: k must be a multiple of 16");
  gather_rows_kernel<<<rows, 128, 0, s>>>(src_codes, src_scales, vocab, k, dst_codes, dst_scales);
  CUDA_CHECK(cudaGetLastError());
}

void step_ablate_delta_add(float* X, const float* delta, const float* dir, const float* weight,
                           int32_t T, cudaStream_t s, const float* dir2, const float* weight2) {
  ablate_delta_add_kernel<<<T * dims::kStreams, 256, 0, s>>>(X, delta, dir, weight, dir2, weight2);
  CUDA_CHECK(cudaGetLastError());
}

void step_log_softmax_topk(const float* logits, int32_t rows, int32_t vocab, int32_t K,
                           float* out_vals, int32_t* out_ids, cudaStream_t s) {
  log_softmax_topk_kernel<<<rows, 256, 0, s>>>(logits, vocab, K, out_vals, out_ids);
  CUDA_CHECK(cudaGetLastError());
}

void step_log_softmax_gather(const float* logits, int32_t rows, int32_t vocab,
                             const int32_t* ref_ids, int32_t K, float* out_logprobs,
                             int32_t* out_argmax, cudaStream_t s) {
  log_softmax_gather_kernel<<<rows, 256, 0, s>>>(logits, vocab, ref_ids, K, out_logprobs,
                                                 out_argmax);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwengine::model
