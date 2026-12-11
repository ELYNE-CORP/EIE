#pragma once

#include "speculative.h"
#include <algorithm>

namespace eie {

// For one text sequence. The target retains ownership of its context and weights.
class MtpDecoder {
    llama_context* target_;
    llama_context_ptr draft_;
    common_speculative_ptr spec_;
    common_batch batch_;
    int depth_;
    bool shares_memory_ = false;

    bool decode() {
        return llama_process(target_, LLAMA_PROCESS_TYPE_DECODE, batch_.get()) == 0 &&
               common_speculative_process(spec_.get(), batch_);
    }

public:
    MtpDecoder(llama_model* model, llama_context* target, llama_context_params cp, int depth)
        : target_(target), batch_(target), depth_(depth) {
        auto rollback = common_context_can_seq_rm(target_);
        if (rollback != COMMON_CONTEXT_SEQ_RM_TYPE_PART &&
            !(rollback == COMMON_CONTEXT_SEQ_RM_TYPE_RS && llama_n_rs_seq(target_) >= (unsigned)depth)) {
            return;
        }
        cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        cp.ctx_other = target_;
        cp.n_ctx = llama_n_ctx(target_);
        cp.n_rs_seq = 0;
        cp.n_outputs_max = cp.n_outputs_max_per_seq = 1;
        cp.type_k = cp.type_v = GGML_TYPE_F16;
        draft_.reset(llama_init_from_model(model, cp));
        if (!draft_) return;
        shares_memory_ = llama_get_ctx_other(draft_.get()) == target_;
        if (!shares_memory_ &&
            common_context_can_seq_rm(draft_.get()) != COMMON_CONTEXT_SEQ_RM_TYPE_PART) {
            draft_.reset();
        }
    }

    bool valid() const { return bool(draft_); }

    bool reset() {
        // The drafter also holds a hidden row across batches. Recreate that state
        // at request boundaries while retaining both allocated llama contexts.
        spec_.reset();
        llama_memory_clear(llama_get_memory(target_), false);
        if (!shares_memory_) {
            llama_memory_clear(llama_get_memory(draft_.get()), false);
        }
        common_params_speculative params;
        params.types = {COMMON_SPECULATIVE_TYPE_DRAFT_MTP};
        params.draft.ctx_tgt = target_;
        params.draft.ctx_dft = draft_.get();
        params.draft.n_max = depth_;
        params.draft.backend_sampling = false;
        spec_.reset(common_speculative_init(params, 1));
        return bool(spec_);
    }

    bool prefill(const llama_tokens& tokens, size_t first, size_t end) {
        batch_.clear();
        for (size_t i = first; i < end; ++i) {
            batch_.add(tokens[i], (llama_pos)i, 0, i == tokens.size() - 1);
        }
        return decode();
    }

    template <class Sample, class Emit, class Cancel>
    bool generate(llama_tokens& committed, int limit, Sample sample, Emit emit, Cancel cancelled,
                  int& proposed, int& accepted) {
        common_speculative_begin(spec_.get(), 0, committed);
        int remaining = std::min(limit, (int)llama_n_ctx(target_) - (int)committed.size());
        if (remaining <= 0 || cancelled()) return true;

        llama_token pending = sample(-1);
        --remaining;
        if (!emit(pending)) return true;
        llama_tokens draft;
        while (remaining > 0 && !cancelled()) {
            const auto pos = (llama_pos)committed.size();
            draft.clear();
            const int budget = std::min(depth_, remaining - 1);
            if (budget > 0) {
                auto& params = common_speculative_get_draft_params(spec_.get(), 0);
                params = {};
                params.drafting = true;
                params.n_max = budget;
                params.pos0 = pos;
                params.id_last = pending;
                params.prompt = &committed;
                params.result = &draft;
                common_speculative_draft(spec_.get());
                if (!shares_memory_ &&
                    !llama_memory_seq_rm(llama_get_memory(draft_.get()), 0, pos, -1)) return false;
            }

            batch_.clear();
            batch_.add(pending, pos, 0, true);
            for (size_t i = 0; i < draft.size(); ++i) {
                batch_.add(draft[i], pos + (llama_pos)i + 1, 0, true);
            }
            if (!decode()) return false;
            committed.push_back(pending);
            proposed += (int)draft.size();

            // Sample from the target at every position with EIE's normal
            // sampler. A mismatching sample becomes the next pending token.
            size_t matched = 0;
            for (; matched <= draft.size(); ++matched) {
                if (cancelled()) return true;
                pending = sample((int32_t)matched);
                const bool match = matched < draft.size() && pending == draft[matched];
                if (match) {
                    committed.push_back(pending);
                    ++accepted;
                }
                --remaining;
                if (!emit(pending)) return true;
                if (!match) break;
            }

            if (!draft.empty()) {
                common_speculative_accept(spec_.get(), 0, (uint16_t)matched);
                if (matched < draft.size()) {
                    const auto end = (llama_pos)committed.size();
                    if (!llama_memory_seq_rm(llama_get_memory(target_), 0, end, -1) ||
                        (!shares_memory_ &&
                         !llama_memory_seq_rm(llama_get_memory(draft_.get()), 0, end, -1))) return false;
                }
            }
        }
        return true;
    }
};

} // namespace eie
