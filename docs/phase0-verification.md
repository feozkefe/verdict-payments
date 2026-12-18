# Phase 0: checks of the plan's external claims

Checked 2026-12-17 and 2026-12-18. "Not checked" means the source was unreachable from the
Phase 0 environment, not that the claim is wrong.

| Claim in plan | Result | Source / note |
|---|---|---|
| `ort` 2.x still release candidate | Confirmed: `2.0.0-rc.15` | crates.io |
| Latest crates | axum 0.8.9, tokio 1.54.2, tower 0.5.3, sqlx 0.9.1, fastembed 8.0.0, reqwest 0.13.5, opentelemetry 0.33.1 | `cargo info` |
| JevAlt: Apache-2.0, Deem-4B / Karar-4B / Wähler-4B, ~3 GB RAM, `POST /v1/systemone` | Confirmed. Q4_K_M build is 2.71 GB; HF repo spells it "Wahler-4B" | github.com/mertkayacs/jevalt |
| Von archived, recommends d1-omni-600M | Confirmed (archived 2026-10-19) | github.com/wfzyx/von |
| Von "15 ms GPU, ~480 ms CPU" | **Different.** README: "Sub-15ms" tagline; benchmark p50 0.023 s on A10G, 0.096 s on 4-vCPU Xeon with OpenVINO; table lists 0.34 s on CPU | github.com/wfzyx/von |
| Sparkov generator licence | MIT | github.com/namebrandon/Sparkov_Data_Generation |
| Sparkov Kaggle dataset licence | Confirmed: CC0 Public Domain. 2019-01-01 to 2020-12-31, 1,000 customers, 800 merchants, ~502 MB | Kaggle API, kartik2112/fraud-detection |
| Sparkov ~1.85M rows, "fraud_" merchant prefix | Not checked: needs the data itself (Kaggle login). Phase 1 checks it in the shortcut audit | |
| arXiv 2506.11635 supports the "fraud" merchant-name claim | **Different:** the paper is "FAA Framework: A Large Language Model-Based Approach for Credit Card Fraud Investigations". It uses Sparkov, but its text never mentions "fraud_" or merchant-name leakage. Do not cite it for that claim | arxiv.org/abs/2506.11635, PDF text search |
| TabICLv2 exists | Confirmed (ICML 2026, checkpoint `tabicl-classifier-v2-20260212.ckpt`) | github.com/soda-inria/tabicl |
| TabICL BSD-3 | Confirmed: "BSD 3-Clause License, Copyright (c) 2025, Soda team @ Inria" | LICENSE |
| TabICLv2 paper | Confirmed: "TabICLv2: A better, faster, scalable, and open tabular foundation model" | arxiv.org/abs/2602.11139 |
| d1-omni-600M ONNX: exists, 0.24 GB q4, LFM Open License | Confirmed: `onnx/model_q4.onnx_data` 244 MB; licence `lfm1.0`; text languages include en, de, tr | huggingface.co/onnx-community/d1-omni-600M-ONNX |
| LFM licence: commercial use only under $10M annual revenue | Confirmed: "Threshold" = annual revenue of $10,000,000 or more; commercial use above it not licensed | LICENSE in the same repo |
| d1-omni q4 is the right choice for the demo | **Open:** repo parity table shows max prob error 0.091 for q4 vs 0.036 for q8 | same README |
| Jev price $0.042 / 1M input tokens | Confirmed. Also an introductory $0.021 rate through 2026-12-31 (UTC) | docs.typesafe.ai/models |
| Railway Hobby: $5/month incl. $5 usage | Confirmed | Railway docs (via Railway MCP search) |
| Railway RAM $10/GB-month, CPU $20/vCPU-month | Confirmed | Railway docs |
| Minimum hard limit $10 | Confirmed: "0 or a whole-dollar value from $10" | Railway docs, `railway usage` |
| Railway Postgres has pgvector | Confirmed: official image ships pgvector | Railway docs |
| Railway free option | **Changed vs plan wording:** there is now a Free plan, $5 usage each month, no card; container services sleep after 5–10 min without outbound traffic. Trial: 1 GB RAM, 5 services/project. Static websites are free on all plans | Railway docs |
| Claude Code subagent fields `name, description, tools, model` | Confirmed; `model` accepts `sonnet`, `opus`, `haiku`, `fable`, full id or `inherit` | code.claude.com/docs/en/sub-agents |
| `.worktreeinclude`, `.claude/worktrees/`, `claude --worktree` | Confirmed | code.claude.com/docs/en/worktrees |
