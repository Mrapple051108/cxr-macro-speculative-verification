// e3a_probe.cpp — Native libllama.so C++ Engine for:
//   - L3 (Mode "inject"):   Deterministic Template Batch Injection (True Jump-Forward)
//   - L4 (Mode "parallel"): Shared-KV Parallel Category Probing (Zero Serial Decode)
//   - L2 (Built-in):        Exact Pre-Sampling Raw Logits ("0".."9") Extraction
//
// Zero modifications to llama.cpp; links directly against libllama.so + libggml.so.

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
#include <sstream>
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

static std::string token_to_str(const llama_vocab * vocab, llama_token tok) {
    char buf[256];
    int32_t n = llama_token_to_piece(vocab, tok, buf, sizeof(buf) - 1, 0, true);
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
    std::vector<float> digit_logits; // size 10 for "0".."9"
    int top1_token = -1;
    std::string top1_piece;
    float top1_logit = -1e30f;
    float digit_mass_prob = 0.0f; // softmax mass of digits 0..max_digit over full vocab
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

    // Find global max logit and top-1 token for numerical stability & mass audit
    float max_all = -1e30f;
    int top1_id = 0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        if (logits[v] > max_all) {
            max_all = logits[v];
            top1_id = v;
        }
    }
    double sum_exp_all = 0.0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        sum_exp_all += std::exp((double)(logits[v] - max_all));
    }

    res.top1_token = top1_id;
    res.top1_piece = token_to_str(vocab, top1_id);
    res.top1_logit = max_all;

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

int main(int argc, char ** argv) {
    std::string model_path;
    std::string input_path = "-";
    std::string output_path = "-";
    std::string mode = "inject"; // inject | parallel | inspect
    std::string fa_mode = "auto"; // auto | on | off
    int32_t n_ctx = 4096;
    int32_t n_ubatch = 512;
    int32_t n_seq_max = 8;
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
        else if (arg == "--n-seq-max" && i + 1 < argc) n_seq_max = std::stoi(argv[++i]);
        else if (arg == "--threads" && i + 1 < argc) n_threads = std::stoi(argv[++i]);
        else if (arg == "--max-digit" && i + 1 < argc) max_digit = std::stoi(argv[++i]);
        else if (arg == "--prefix-cache") prefix_cache = true;
        else if (arg == "--verbose") quiet = false;
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: e3a_probe --model <gguf> --mode <inject|parallel|inspect> [--input file] [--output file] [--prefix-cache] [--fa auto|on|off]\n");
        return 1;
    }

    if (quiet) {
        llama_log_set(quiet_log_cb, nullptr);
    }

    llama_backend_init();

    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = -1; // all layers on GPU
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "ERROR: failed to load model %s\n", model_path.c_str());
        return 2;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    // Resolve single-token digit IDs for "0".."9"
    std::vector<llama_token> digit_toks(10, -1);
    for (int d = 0; d < 10; ++d) {
        std::string s = std::to_string(d);
        auto t = tokenize_str(vocab, s, false, false);
        if (t.size() == 1) digit_toks[d] = t[0];
    }

    if (mode == "inspect") {
        json info;
        info["n_vocab"] = n_vocab;
        json dmap = json::object();
        for (int d = 0; d < 10; ++d) {
            auto t1 = tokenize_str(vocab, std::to_string(d), false, false);
            auto t2 = tokenize_str(vocab, " " + std::to_string(d), false, false);
            dmap[std::to_string(d)] = {
                {"bare", t1},
                {"space_prefixed", t2}
            };
        }
        info["digits"] = dmap;
        std::vector<std::string> probes = {
            "{\"fp\":",
            "{\"fp\": ",
            "{\"fp\":0",
            ",\"om\":",
            ",\"om\": ",
            "{\"false_prediction\":",
            "{\"false_prediction\": ",
            "fp=",
            ",om=",
            "[SYSTEM_PROMPT]Hello[/SYSTEM_PROMPT][INST]Hi[/INST]"
        };
        json pmap = json::object();
        for (const auto & p : probes) {
            bool ps = (p.find("[INST]") != std::string::npos);
            auto toks = tokenize_str(vocab, p, ps, ps);
            json pieces = json::array();
            for (auto tk : toks) pieces.push_back({tk, token_to_str(vocab, tk)});
            pmap[p] = pieces;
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
    cparams.n_seq_max = (mode == "parallel") ? std::max(8, n_seq_max) : 2;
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
        if (!fin) {
            std::fprintf(stderr, "ERROR: cannot open input %s\n", input_path.c_str());
            return 4;
        }
        in_stream = &fin;
    }

    std::ofstream fout;
    std::ostream * out_stream = &std::cout;
    if (output_path != "-") {
        fout.open(output_path);
        if (!fout) {
            std::fprintf(stderr, "ERROR: cannot open output %s\n", output_path.c_str());
            return 5;
        }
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
        std::vector<std::string> inject_prefixes = req.value("inject_prefixes", std::vector<std::string>{});
        std::vector<std::string> parallel_suffixes = req.value("parallel_suffixes", std::vector<std::string>{});

        if (keys.empty()) {
            json out = {
                {"sample_id", sid},
                {"mode", mode},
                {"keys", keys},
                {"greedy_digits", json::array()},
                {"digit_logits", json::array()},
                {"digit_mass_probs", json::array()},
                {"top1_pieces", json::array()},
                {"wall_ms", 0.0},
                {"prefill_ms", 0.0},
                {"probe_ms", 0.0},
                {"prompt_tokens", 0},
                {"cached_prefix_tokens", 0},
                {"probe_tokens", 0},
                {"decode_calls", 0},
                {"ok", true}
            };
            (*out_stream) << out.dump() << "\n";
            out_stream->flush();
            continue;
        }

        auto t_start = Clock::now();
        int32_t base_pos = 0;
        int32_t prompt_tok_count = 0;
        int32_t cached_tok_count = 0;
        int32_t decode_calls = 0;
        bool ok = true;
        std::string err_msg;

        if (prefix_cache && !static_prefix.empty()) {
            if (static_prefix != cached_prefix_str) {
                llama_memory_seq_rm(mem, -1, -1, -1);
                auto ptoks = tokenize_str(vocab, static_prefix, true, true);
                int32_t dummy_idx = -1;
                int rc = decode_chunked_seq0(ctx, ptoks, 0, n_ubatch, false, dummy_idx);
                if (rc != 0) {
                    ok = false;
                    err_msg = "prefix_decode_failed_" + std::to_string(rc);
                } else {
                    cached_prefix_str = static_prefix;
                    cached_prefix_len = (int32_t)ptoks.size();
                }
            }
            base_pos = cached_prefix_len;
            cached_tok_count = cached_prefix_len;
        } else {
            llama_memory_seq_rm(mem, -1, -1, -1);
            cached_prefix_str.clear();
            cached_prefix_len = 0;
            base_pos = 0;
        }

        // Tokenize dynamic prompt
        std::vector<llama_token> utoks;
        if (prefix_cache && !static_prefix.empty()) {
            utoks = tokenize_str(vocab, user_prompt, false, true);
        } else {
            utoks = tokenize_str(vocab, static_prefix + user_prompt, true, true);
        }
        prompt_tok_count = (int32_t)utoks.size();

        int k = (int)keys.size();
        std::vector<int> greedy_digits(k, 0);
        std::vector<std::vector<float>> all_digit_logits(k);
        std::vector<float> digit_mass_probs(k, 0.0f);
        std::vector<std::string> top1_pieces(k);
        int32_t probe_tokens = 0;
        double prefill_ms = 0.0;
        double probe_ms = 0.0;

        if (ok && base_pos + prompt_tok_count + 128 >= n_ctx) {
            ok = false;
            err_msg = "prompt_exceeds_ctx";
        }

        if (ok && mode == "inject") {
            // Append first deterministic key prefix directly into the prefill batch!
            auto seg0 = tokenize_str(vocab, inject_prefixes[0], false, false);
            std::vector<llama_token> prefill_toks = utoks;
            prefill_toks.insert(prefill_toks.end(), seg0.begin(), seg0.end());
            probe_tokens += (int32_t)seg0.size();

            int32_t logit_idx = -1;
            int rc = decode_chunked_seq0(ctx, prefill_toks, base_pos, n_ubatch, true, logit_idx);
            decode_calls += 1;
            prefill_ms = ms_since(t_start);

            if (rc != 0) {
                ok = false;
                err_msg = "inject_prefill_failed_" + std::to_string(rc);
            } else {
                auto t_probe0 = Clock::now();
                llama_pos cur_pos = base_pos + (llama_pos)prefill_toks.size();

                // Read key 0 logits
                const float * lg = llama_get_logits_ith(ctx, logit_idx);
                auto pr = extract_digit_logits(lg, n_vocab, vocab, digit_toks, max_digit);
                greedy_digits[0] = pr.greedy_digit;
                all_digit_logits[0] = pr.digit_logits;
                digit_mass_probs[0] = pr.digit_mass_prob;
                top1_pieces[0] = pr.top1_piece;

                // Batch-inject [chosen_digit, next_deterministic_key_tokens...] for keys 1..k-1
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
                    decode_calls += 1;
                    if (rc != 0) {
                        ok = false;
                        err_msg = "inject_step_failed_" + std::to_string(rc);
                        break;
                    }
                    cur_pos += step_n;
                    const float * lg_c = llama_get_logits_ith(ctx, step_n - 1);
                    auto pr_c = extract_digit_logits(lg_c, n_vocab, vocab, digit_toks, max_digit);
                    greedy_digits[c] = pr_c.greedy_digit;
                    all_digit_logits[c] = pr_c.digit_logits;
                    digit_mass_probs[c] = pr_c.digit_mass_prob;
                    top1_pieces[c] = pr_c.top1_piece;
                }
                probe_ms = ms_since(t_probe0);
            }
            // Clean sample KV while preserving cached static prefix
            llama_memory_seq_rm(mem, 0, cached_prefix_len, -1);

        } else if (ok && mode == "parallel") {
            // Step 1: Prefill shared context into seq_id=0 (no logits needed)
            int32_t dummy_idx = -1;
            int rc = decode_chunked_seq0(ctx, utoks, base_pos, n_ubatch, false, dummy_idx);
            decode_calls += 1;
            prefill_ms = ms_since(t_start);

            if (rc != 0) {
                ok = false;
                err_msg = "parallel_prefill_failed_" + std::to_string(rc);
            } else {
                auto t_probe0 = Clock::now();
                llama_pos shared_end = base_pos + (llama_pos)utoks.size();

                // Step 2: Zero-copy KV fork seq 0 -> seq 1..k
                std::vector<std::vector<llama_token>> suf_toks(k);
                int32_t total_suf = 0;
                for (int c = 0; c < k; ++c) {
                    llama_memory_seq_cp(mem, 0, (llama_seq_id)(c + 1), 0, -1);
                    suf_toks[c] = tokenize_str(vocab, parallel_suffixes[c], false, false);
                    total_suf += (int32_t)suf_toks[c].size();
                }
                probe_tokens = total_suf;

                // Step 3: Single batched llama_decode across all k forked branches (0 serial decode!)
                llama_batch batch = llama_batch_init(total_suf, 0, 1);
                batch.n_tokens = total_suf;
                std::vector<int32_t> logit_idx_per_cat(k, -1);
                int32_t bi = 0;
                for (int c = 0; c < k; ++c) {
                    int32_t m = (int32_t)suf_toks[c].size();
                    for (int32_t t = 0; t < m; ++t) {
                        batch.token[bi] = suf_toks[c][t];
                        batch.pos[bi] = shared_end + t;
                        batch.n_seq_id[bi] = 1;
                        batch.seq_id[bi][0] = (llama_seq_id)(c + 1);
                        bool is_last = (t == m - 1);
                        batch.logits[bi] = is_last ? 1 : 0;
                        if (is_last) logit_idx_per_cat[c] = bi;
                        bi++;
                    }
                }

                rc = llama_decode(ctx, batch);
                llama_batch_free(batch);
                decode_calls += 1;

                if (rc != 0) {
                    ok = false;
                    err_msg = "parallel_batch_failed_" + std::to_string(rc);
                } else {
                    for (int c = 0; c < k; ++c) {
                        const float * lg_c = llama_get_logits_ith(ctx, logit_idx_per_cat[c]);
                        auto pr_c = extract_digit_logits(lg_c, n_vocab, vocab, digit_toks, max_digit);
                        greedy_digits[c] = pr_c.greedy_digit;
                        all_digit_logits[c] = pr_c.digit_logits;
                        digit_mass_probs[c] = pr_c.digit_mass_prob;
                        top1_pieces[c] = pr_c.top1_piece;
                    }
                }
                probe_ms = ms_since(t_probe0);

                // Clean forked seqs 1..k completely
                for (int c = 0; c < k; ++c) {
                    llama_memory_seq_rm(mem, (llama_seq_id)(c + 1), -1, -1);
                }
            }
            // Clean sample portion of seq 0 (preserve static prefix if cached)
            llama_memory_seq_rm(mem, 0, cached_prefix_len, -1);
        }

        double wall_ms = ms_since(t_start);

        json out = {
            {"sample_id", sid},
            {"mode", mode},
            {"keys", keys},
            {"greedy_digits", greedy_digits},
            {"digit_logits", all_digit_logits},
            {"digit_mass_probs", digit_mass_probs},
            {"top1_pieces", top1_pieces},
            {"wall_ms", wall_ms},
            {"prefill_ms", prefill_ms},
            {"probe_ms", probe_ms},
            {"prompt_tokens", prompt_tok_count},
            {"cached_prefix_tokens", cached_tok_count},
            {"probe_tokens", probe_tokens},
            {"decode_calls", decode_calls},
            {"ok", ok}
        };
        if (!ok) out["error"] = err_msg;
        (*out_stream) << out.dump() << "\n";
        out_stream->flush();
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
