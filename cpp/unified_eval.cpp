// unified_eval.cpp — Single Unified In-Process libllama.so Benchmark Engine
// Eliminates ALL cross-engine (Ollama vs llama.cpp) and HTTP vs in-process confounders.
//
// Supported modes (identical GPU context, identical timing clock, identical fa/ctx settings):
//   - "inspect"  : Verify model-native special tokens, digit IDs, and prompt tokenization.
//   - "generate" : GBNF-constrained greedy serial generation (A1 Orig_Full6 & A2 E3a_Selective).
//                  Also captures exact pre-sampling raw digit logits at every ": " value slot
//                  so A4 (E3a + L2) is evaluated directly from the exact same forward pass!
//   - "inject"   : Deterministic Template Batch Injection / True Jump-Forward (A3/A5/A6/A7/A8).
//                  Captures exact pre-sampling raw digit logits at every selected category slot.

#include "llama.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static void quiet_log_cb(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    if (level >= GGML_LOG_LEVEL_ERROR) {
        std::fprintf(stderr, "%s", text);
    }
}

static std::vector<llama_token> tokenize_str(
    const llama_vocab * vocab,
    const std::string & text,
    bool add_special,
    bool parse_special
) {
    int32_t n = llama_tokenize(vocab, text.c_str(), (int32_t)text.size(), nullptr, 0, add_special, parse_special);
    if (n < 0) n = -n;
    std::vector<llama_token> toks(n);
    int32_t got = llama_tokenize(vocab, text.c_str(), (int32_t)text.size(), toks.data(), n, add_special, parse_special);
    if (got < 0) got = 0;
    toks.resize(got);
    return toks;
}

static std::string token_to_str(const llama_vocab * vocab, llama_token tok, bool special = false) {
    char buf[256];
    int32_t n = llama_token_to_piece(vocab, tok, buf, sizeof(buf) - 1, 0, special);
    if (n < 0) return "";
    buf[n] = '\0';
    return std::string(buf, n);
}

static int decode_chunked_seq0(
    llama_context * ctx,
    const std::vector<llama_token> & toks,
    llama_pos start_pos,
    int32_t ubatch,
    bool want_last_logits,
    int32_t & out_last_logit_idx
) {
    out_last_logit_idx = -1;
    if (toks.empty()) return 0;

    const int32_t total = (int32_t)toks.size();
    for (int32_t off = 0; off < total; off += ubatch) {
        int32_t chunk = std::min(ubatch, total - off);
        bool is_final_chunk = (off + chunk == total);
        llama_batch batch = llama_batch_init(chunk, 0, 1);
        batch.n_tokens = chunk;
        for (int32_t i = 0; i < chunk; ++i) {
            batch.token[i] = toks[off + i];
            batch.pos[i] = start_pos + off + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = (want_last_logits && is_final_chunk && i == chunk - 1) ? 1 : 0;
        }
        int rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        if (rc != 0) return rc;
        if (want_last_logits && is_final_chunk) {
            out_last_logit_idx = chunk - 1;
        }
    }
    return 0;
}

struct LogitProbeResult {
    int greedy_digit = 0;
    std::vector<float> digit_logits;
    std::string top1_piece;
    float digit_mass_prob = 0.0f;
    std::vector<std::string> top5_pieces;
    std::vector<float> top5_probs;
};

static LogitProbeResult extract_digit_logits(
    const float * logits,
    int32_t n_vocab,
    const llama_vocab * vocab,
    const std::vector<llama_token> & digit_toks,
    int max_digit
) {
    LogitProbeResult res;
    res.digit_logits.resize(10, -1e9f);

    float max_all = -1e30f;
    int top1_id = 0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        if (logits[v] > max_all) {
            max_all = logits[v];
            top1_id = v;
        }
    }
    double sum_exp_all = 0.0;
    std::vector<std::pair<float, int32_t>> topk;
    topk.reserve(16);
    for (int32_t v = 0; v < n_vocab; ++v) {
        sum_exp_all += std::exp((double)(logits[v] - max_all));
        if (topk.size() < 5 || logits[v] > topk.back().first) {
            topk.push_back({logits[v], v});
            std::sort(topk.begin(), topk.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
            if (topk.size() > 5) topk.pop_back();
        }
    }

    res.top1_piece = token_to_str(vocab, top1_id, true);
    for (const auto & kv : topk) {
        res.top5_pieces.push_back(token_to_str(vocab, kv.second, true));
        res.top5_probs.push_back((float)(std::exp((double)(kv.first - max_all)) / std::max(1e-12, sum_exp_all)));
    }

    double sum_exp_digits = 0.0;
    int best_d = 0;
    float best_l = -1e30f;
    for (int d = 0; d < 10; ++d) {
        llama_token tid = digit_toks[d];
        float l = (tid >= 0 && tid < n_vocab) ? logits[tid] : -1e9f;
        res.digit_logits[d] = l;
        if (d <= max_digit) {
            sum_exp_digits += std::exp((double)(l - max_all));
            if (l > best_l) {
                best_l = l;
                best_d = d;
            }
        }
    }
    res.greedy_digit = best_d;
    res.digit_mass_prob = (float)(sum_exp_digits / std::max(1e-12, sum_exp_all));
    return res;
}

static bool ends_with(const std::string & s, const std::string & suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string input_path = "-";
    std::string output_path = "-";
    std::string mode = "inject"; // inspect | generate | inject
    std::string fa_mode = "off"; // off (default unified Volta protocol) | on | auto
    int32_t n_ctx = 4096;
    int32_t n_ubatch = 512;
    int32_t n_threads = 8;
    int max_digit = 5;
    bool prefix_cache = false;
    bool quiet = true;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (arg == "--input" && i + 1 < argc) input_path = argv[++i];
        else if (arg == "--output" && i + 1 < argc) output_path = argv[++i];
        else if (arg == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (arg == "--fa" && i + 1 < argc) fa_mode = argv[++i];
        else if (arg == "--ctx" && i + 1 < argc) n_ctx = std::stoi(argv[++i]);
        else if (arg == "--ubatch" && i + 1 < argc) n_ubatch = std::stoi(argv[++i]);
        else if (arg == "--threads" && i + 1 < argc) n_threads = std::stoi(argv[++i]);
        else if (arg == "--max-digit" && i + 1 < argc) max_digit = std::stoi(argv[++i]);
        else if (arg == "--prefix-cache") prefix_cache = true;
        else if (arg == "--verbose") quiet = false;
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: unified_eval --model <gguf> --mode <inspect|generate|inject> [--input f] [--output f] [--fa off|on] [--prefix-cache]\n");
        return 1;
    }
    if (quiet) llama_log_set(quiet_log_cb, nullptr);

    llama_backend_init();
    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = -1;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "ERROR: failed to load model %s\n", model_path.c_str());
        return 2;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> digit_toks(10, -1);
    for (int d = 0; d < 10; ++d) {
        auto t = tokenize_str(vocab, std::to_string(d), false, false);
        if (t.size() == 1) digit_toks[d] = t[0];
    }

    if (mode == "inspect") {
        json info;
        info["n_vocab"] = n_vocab;
        info["digits"] = json::object();
        for (int d = 0; d < 10; ++d) {
            info["digits"][std::to_string(d)] = {
                {"bare", tokenize_str(vocab, std::to_string(d), false, false)},
                {"space_prefixed", tokenize_str(vocab, " " + std::to_string(d), false, false)}
            };
        }
        std::vector<std::string> probes = {
            "{\"fp\": ",
            ", \"om\": ",
            "{\"fp\":",
            "<|turn>system\nHi<turn|>\n<|turn>user\nTest<turn|>\n<|turn>model\n",
            "[SYSTEM_PROMPT]Hi[/SYSTEM_PROMPT][INST]Test[/INST]"
        };
        json pmap = json::object();
        for (const auto & p : probes) {
            bool sp = (p.find("<|turn>") != std::string::npos || p.find("[INST]") != std::string::npos);
            auto toks = tokenize_str(vocab, p, sp, sp);
            json arr = json::array();
            for (auto tk : toks) arr.push_back({tk, token_to_str(vocab, tk, true)});
            pmap[p] = arr;
        }
        info["probes"] = pmap;
        std::cout << info.dump(2) << std::endl;
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }

    auto cparams = llama_context_default_params();
    cparams.n_ctx = n_ctx;
    cparams.n_batch = std::max(2048, n_ubatch);
    cparams.n_ubatch = n_ubatch;
    cparams.n_seq_max = 2;
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;
    cparams.offload_kqv = true;
    cparams.swa_full = true;
    cparams.kv_unified = true;
    cparams.no_perf = true;
    if (fa_mode == "on") cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    else if (fa_mode == "off") cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    else cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "ERROR: failed to create llama_context\n");
        llama_model_free(model);
        return 3;
    }
    llama_memory_t mem = llama_get_memory(ctx);

    std::ifstream fin;
    std::istream * in_stream = &std::cin;
    if (input_path != "-") {
        fin.open(input_path);
        if (!fin) return 4;
        in_stream = &fin;
    }
    std::ofstream fout;
    std::ostream * out_stream = &std::cout;
    if (output_path != "-") {
        fout.open(output_path);
        if (!fout) return 5;
        out_stream = &fout;
    }

    std::string cached_prefix_str;
    int32_t cached_prefix_len = 0;

    std::string line;
    while (std::getline(*in_stream, line)) {
        if (line.empty()) continue;
        json req = json::parse(line);
        std::string sid = req.value("sample_id", "");
        std::string static_prefix = req.value("static_prefix", "");
        std::string user_prompt = req.value("user_prompt", "");
        std::vector<std::string> keys = req.value("keys", std::vector<std::string>{});

        if (keys.empty() && req.value("skip_if_empty", true)) {
            json out = {
                {"sample_id", sid}, {"mode", mode}, {"keys", keys},
                {"content", ""}, {"greedy_digits", json::array()}, {"digit_logits", json::array()},
                {"digit_mass_probs", json::array()}, {"top1_pieces", json::array()},
                {"wall_ms", 0.0}, {"prefill_ms", 0.0}, {"decode_ms", 0.0},
                {"prompt_tokens", 0}, {"cached_prefix_tokens", 0}, {"eval_tokens", 0},
                {"ok", true}
            };
            (*out_stream) << out.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) << "\n";
            out_stream->flush();
            continue;
        }

        auto t_start = Clock::now();
        int32_t base_pos = 0;
        int32_t cached_tok_count = 0;
        bool ok = true;
        std::string err_msg;

        if (prefix_cache && !static_prefix.empty()) {
            if (static_prefix != cached_prefix_str) {
                llama_memory_seq_rm(mem, -1, -1, -1);
                auto ptoks = tokenize_str(vocab, static_prefix, true, true);
                int32_t dummy = -1;
                int rc = decode_chunked_seq0(ctx, ptoks, 0, n_ubatch, false, dummy);
                if (rc != 0) { ok = false; err_msg = "prefix_fail"; }
                else { cached_prefix_str = static_prefix; cached_prefix_len = (int32_t)ptoks.size(); }
            }
            base_pos = cached_prefix_len;
            cached_tok_count = cached_prefix_len;
        } else {
            llama_memory_seq_rm(mem, -1, -1, -1);
            cached_prefix_str.clear();
            cached_prefix_len = 0;
            base_pos = 0;
        }

        std::vector<llama_token> utoks = (prefix_cache && !static_prefix.empty())
            ? tokenize_str(vocab, user_prompt, false, true)
            : tokenize_str(vocab, static_prefix + user_prompt, true, true);
        int32_t prompt_tok_count = (int32_t)utoks.size();

        if (ok && base_pos + prompt_tok_count + 300 >= n_ctx) {
            // Safely truncate middle if ever needed, though radiology reports are ~400-1200 tok
            ok = false;
            err_msg = "prompt_exceeds_ctx";
        }

        if (ok && mode == "generate") {
            std::string grammar_str = req.value("grammar", "");
            std::string stop_seq = req.value("stop_seq", "");
            int32_t max_tokens = req.value("max_tokens", 200);
            bool capture_digits = req.value("capture_digits", false);

            int32_t logit_idx = -1;
            int rc = decode_chunked_seq0(ctx, utoks, base_pos, n_ubatch, true, logit_idx);
            double prefill_ms = ms_since(t_start);

            std::string gen_text;
            std::vector<int> cap_digits;
            std::vector<std::vector<float>> cap_logits;
            std::vector<float> cap_masses;
            std::vector<std::string> cap_top1;
            int32_t eval_tokens = 0;
            double decode_ms = 0.0;

            if (rc != 0) {
                ok = false;
                err_msg = "gen_prefill_fail_" + std::to_string(rc);
            } else {
                auto t_dec0 = Clock::now();
                auto sparams = llama_sampler_chain_default_params();
                llama_sampler * smpl = llama_sampler_chain_init(sparams);
                if (!grammar_str.empty()) {
                    llama_sampler * grm = llama_sampler_init_grammar(vocab, grammar_str.c_str(), "root");
                    if (grm) llama_sampler_chain_add(smpl, grm);
                }
                llama_sampler_chain_add(smpl, llama_sampler_init_greedy());

                llama_pos cur_pos = base_pos + prompt_tok_count;
                int32_t cur_logit_idx = logit_idx;
                llama_batch single = llama_batch_init(1, 0, 1);

                for (int32_t step = 0; step < max_tokens; ++step) {
                    // Capture raw pre-sampling digit logits right at ": " value slots before sampling
                    bool at_digit_slot = capture_digits && (cap_digits.size() < keys.size()) &&
                                         (ends_with(gen_text, "\": ") || ends_with(gen_text, "\":"));
                    LogitProbeResult pr;
                    if (at_digit_slot) {
                        const float * raw_lg = llama_get_logits_ith(ctx, cur_logit_idx);
                        pr = extract_digit_logits(raw_lg, n_vocab, vocab, digit_toks, max_digit);
                    }

                    llama_token tok = llama_sampler_sample(smpl, ctx, cur_logit_idx);
                    if (llama_vocab_is_eog(vocab, tok)) break;

                    std::string piece = token_to_str(vocab, tok, false);
                    gen_text += piece;
                    eval_tokens++;

                    if (at_digit_slot) {
                        cap_digits.push_back(pr.greedy_digit);
                        cap_logits.push_back(pr.digit_logits);
                        cap_masses.push_back(pr.digit_mass_prob);
                        cap_top1.push_back(pr.top1_piece);
                    }

                    if (!stop_seq.empty() && gen_text.find(stop_seq) != std::string::npos) {
                        break;
                    }

                    single.n_tokens = 1;
                    single.token[0] = tok;
                    single.pos[0] = cur_pos++;
                    single.n_seq_id[0] = 1;
                    single.seq_id[0][0] = 0;
                    single.logits[0] = 1;
                    rc = llama_decode(ctx, single);
                    if (rc != 0) { ok = false; err_msg = "gen_step_fail_" + std::to_string(rc); break; }
                    cur_logit_idx = 0;
                }
                llama_batch_free(single);
                llama_sampler_free(smpl);
                decode_ms = ms_since(t_dec0);
            }
            llama_memory_seq_rm(mem, 0, cached_prefix_len, -1);
            double wall_ms = ms_since(t_start);

            json out = {
                {"sample_id", sid}, {"mode", mode}, {"keys", keys},
                {"content", gen_text}, {"greedy_digits", cap_digits}, {"digit_logits", cap_logits},
                {"digit_mass_probs", cap_masses}, {"top1_pieces", cap_top1},
                {"wall_ms", wall_ms}, {"prefill_ms", prefill_ms}, {"decode_ms", decode_ms},
                {"prompt_tokens", prompt_tok_count}, {"cached_prefix_tokens", cached_tok_count},
                {"eval_tokens", eval_tokens}, {"ok", ok}
            };
            if (!ok) out["error"] = err_msg;
            (*out_stream) << out.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) << "\n";
            out_stream->flush();

        } else if (ok && (mode == "inject" || mode == "inject_serial")) {
            bool serial_force = (mode == "inject_serial");
            std::vector<std::string> inject_prefixes = req.value("inject_prefixes", std::vector<std::string>{});
            int k = (int)keys.size();
            std::vector<int> greedy_digits(k, 0);
            std::vector<std::vector<float>> all_digit_logits(k);
            std::vector<float> digit_mass_probs(k, 0.0f);
            std::vector<std::string> top1_pieces(k);
            std::vector<std::vector<std::string>> top5_pieces_all(k);
            std::vector<std::vector<float>> top5_probs_all(k);
            int32_t probe_tokens = 0;

            auto seg0 = tokenize_str(vocab, inject_prefixes[0], false, false);
            double prefill_ms = 0.0;
            double decode_ms = 0.0;
            int rc = 0;
            llama_pos cur_pos = base_pos;

            if (!serial_force) {
                std::vector<llama_token> prefill_toks = utoks;
                prefill_toks.insert(prefill_toks.end(), seg0.begin(), seg0.end());
                probe_tokens += (int32_t)seg0.size();

                int32_t logit_idx = -1;
                rc = decode_chunked_seq0(ctx, prefill_toks, base_pos, n_ubatch, true, logit_idx);
                prefill_ms = ms_since(t_start);

                if (rc != 0) {
                    ok = false;
                    err_msg = "inject_prefill_fail_" + std::to_string(rc);
                } else {
                    auto t_dec0 = Clock::now();
                    cur_pos = base_pos + (llama_pos)prefill_toks.size();
                    const float * lg = llama_get_logits_ith(ctx, logit_idx);
                    auto pr = extract_digit_logits(lg, n_vocab, vocab, digit_toks, max_digit);
                    greedy_digits[0] = pr.greedy_digit;
                    all_digit_logits[0] = pr.digit_logits;
                    digit_mass_probs[0] = pr.digit_mass_prob;
                    top1_pieces[0] = pr.top1_piece;
                    top5_pieces_all[0] = pr.top5_pieces;
                    top5_probs_all[0] = pr.top5_probs;

                    for (int c = 1; c < k; ++c) {
                        auto next_seg = tokenize_str(vocab, inject_prefixes[c], false, false);
                        std::vector<llama_token> step_toks;
                        step_toks.reserve(1 + next_seg.size());
                        step_toks.push_back(digit_toks[greedy_digits[c - 1]]);
                        step_toks.insert(step_toks.end(), next_seg.begin(), next_seg.end());
                        probe_tokens += (int32_t)step_toks.size();

                        int32_t step_n = (int32_t)step_toks.size();
                        llama_batch batch = llama_batch_init(step_n, 0, 1);
                        batch.n_tokens = step_n;
                        for (int32_t i = 0; i < step_n; ++i) {
                            batch.token[i] = step_toks[i];
                            batch.pos[i] = cur_pos + i;
                            batch.n_seq_id[i] = 1;
                            batch.seq_id[i][0] = 0;
                            batch.logits[i] = (i == step_n - 1) ? 1 : 0;
                        }
                        rc = llama_decode(ctx, batch);
                        llama_batch_free(batch);
                        if (rc != 0) { ok = false; err_msg = "inject_step_fail_" + std::to_string(rc); break; }
                        cur_pos += step_n;
                        const float * lg_c = llama_get_logits_ith(ctx, step_n - 1);
                        auto pr_c = extract_digit_logits(lg_c, n_vocab, vocab, digit_toks, max_digit);
                        greedy_digits[c] = pr_c.greedy_digit;
                        all_digit_logits[c] = pr_c.digit_logits;
                        digit_mass_probs[c] = pr_c.digit_mass_prob;
                        top1_pieces[c] = pr_c.top1_piece;
                        top5_pieces_all[c] = pr_c.top5_pieces;
                        top5_probs_all[c] = pr_c.top5_probs;
                    }
                    decode_ms = ms_since(t_dec0);
                }
            } else {
                // C3: Exact same token IDs as L3, decoded strictly 1 token at a time (forced token-by-token serial decode)
                int32_t logit_idx = -1;
                rc = decode_chunked_seq0(ctx, utoks, base_pos, n_ubatch, false, logit_idx);
                prefill_ms = ms_since(t_start);
                if (rc != 0) {
                    ok = false;
                    err_msg = "inject_serial_prefill_fail_" + std::to_string(rc);
                } else {
                    auto t_dec0 = Clock::now();
                    cur_pos = base_pos + (llama_pos)utoks.size();
                    llama_batch single = llama_batch_init(1, 0, 1);
                    single.n_tokens = 1;
                    single.n_seq_id[0] = 1;
                    single.seq_id[0][0] = 0;
                    auto feed_serial = [&](const std::vector<llama_token> & toks) -> int {
                        for (size_t i = 0; i < toks.size(); ++i) {
                            single.token[0] = toks[i];
                            single.pos[0] = cur_pos;
                            single.logits[0] = (i + 1 == toks.size()) ? 1 : 0;
                            int r_s = llama_decode(ctx, single);
                            if (r_s != 0) return r_s;
                            cur_pos += 1;
                            probe_tokens += 1;
                        }
                        return 0;
                    };
                    rc = feed_serial(seg0);
                    if (rc != 0) {
                        ok = false; err_msg = "inject_serial_seg0_fail_" + std::to_string(rc);
                    } else {
                        const float * lg = llama_get_logits_ith(ctx, 0);
                        auto pr = extract_digit_logits(lg, n_vocab, vocab, digit_toks, max_digit);
                        greedy_digits[0] = pr.greedy_digit;
                        all_digit_logits[0] = pr.digit_logits;
                        digit_mass_probs[0] = pr.digit_mass_prob;
                        top1_pieces[0] = pr.top1_piece;
                        top5_pieces_all[0] = pr.top5_pieces;
                        top5_probs_all[0] = pr.top5_probs;
                        for (int c = 1; c < k; ++c) {
                            auto next_seg = tokenize_str(vocab, inject_prefixes[c], false, false);
                            std::vector<llama_token> step_toks;
                            step_toks.reserve(1 + next_seg.size());
                            step_toks.push_back(digit_toks[greedy_digits[c - 1]]);
                            step_toks.insert(step_toks.end(), next_seg.begin(), next_seg.end());
                            rc = feed_serial(step_toks);
                            if (rc != 0) { ok = false; err_msg = "inject_serial_step_fail_" + std::to_string(rc); break; }
                            const float * lg_c = llama_get_logits_ith(ctx, 0);
                            auto pr_c = extract_digit_logits(lg_c, n_vocab, vocab, digit_toks, max_digit);
                            greedy_digits[c] = pr_c.greedy_digit;
                            all_digit_logits[c] = pr_c.digit_logits;
                            digit_mass_probs[c] = pr_c.digit_mass_prob;
                            top1_pieces[c] = pr_c.top1_piece;
                            top5_pieces_all[c] = pr_c.top5_pieces;
                            top5_probs_all[c] = pr_c.top5_probs;
                        }
                    }
                    llama_batch_free(single);
                    decode_ms = ms_since(t_dec0);
                }
            }
            llama_memory_seq_rm(mem, 0, cached_prefix_len, -1);
            double wall_ms = ms_since(t_start);

            json out = {
                {"sample_id", sid}, {"mode", mode}, {"keys", keys},
                {"content", ""}, {"greedy_digits", greedy_digits}, {"digit_logits", all_digit_logits},
                {"digit_mass_probs", digit_mass_probs}, {"top1_pieces", top1_pieces},
                {"top5_pieces", top5_pieces_all}, {"top5_probs", top5_probs_all},
                {"wall_ms", wall_ms}, {"prefill_ms", prefill_ms}, {"decode_ms", decode_ms},
                {"prompt_tokens", prompt_tok_count}, {"cached_prefix_tokens", cached_tok_count},
                {"eval_tokens", probe_tokens}, {"ok", ok}
            };
            if (!ok) out["error"] = err_msg;
            (*out_stream) << out.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) << "\n";
            out_stream->flush();
        }
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
