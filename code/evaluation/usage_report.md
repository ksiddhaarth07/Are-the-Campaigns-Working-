# Token Usage and Cost Analysis

- **Run Scope:** marketing_requests.csv (500/500 requests) (`500` marketing requests)
- **Total Model Calls:** `2,113`
- **Total Input Tokens:** `16,574,101` (avg `33,148.20` / request)
- **Total Output Tokens:** `642,188` (avg `1,284.38` / request)
- **Total Tokens:** `17,216,289` (avg `34,432.58` / request)
- **Estimated Total Cost (USD):** `$1.7796`
- **Estimated Cost per Request (USD):** `$0.003559`

## Per-Model Breakdown

| Provider | Model Name | Model Calls | Input Tokens | Output Tokens | Total Tokens | Avg Tokens / Request | Est. Total Cost (USD) | Est. Cost / Request (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Google Gemini API | `gemini-3.1-flash-lite` | 430 | 5,375,000 | 163,400 | 5,538,400 | 11,076.80 | $0.4521 | $0.000904 |
| Google Gemini API | `gemini-3.5-flash-lite` | 50 | 625,000 | 19,000 | 644,000 | 1,288.00 | $0.0701 | $0.000140 |
| NVIDIA NIM (OpenAI-Compatible) | `nvidia/nemotron-3.5-lightning-30b-a3b` | 1,596 | 10,314,449 | 442,933 | 10,757,382 | 21,514.76 | $1.1643 | $0.002329 |
| NVIDIA NIM (OpenAI-Compatible) | `nvidia/nemotron-3.5-super-vl-120b-a12b` | 37 | 259,652 | 16,855 | 276,507 | 553.01 | $0.0931 | $0.000186 |
| **Overall Total** | **All Models** | **2,113** | **16,574,101** | **642,188** | **17,216,289** | **34,432.58** | **$1.7796** | **$0.003559** |

## Call Purpose Breakdown (Token Efficiency & Caching)

| Component / Stage | Calls | Input Tokens | Output Tokens | Total Tokens |
| --- | ---: | ---: | ---: | ---: |
| `campaign_agent` | 1,633 | 10,574,101 | 459,788 | 11,033,889 |
| `campaign_agent_resumed_gemini` | 480 | 6,000,000 | 182,400 | 6,182,400 |
| `vlm_creative` | 179 | 674,043 | 99,987 | 774,030 |

## Pricing Assumptions & Efficiency Notes

- Multimodal creative inspection caches structured VLM scene/timestamp/visual analyses keyed by SHA-256 hash across the 88 shared media files (`60 .jpg` images and `28 .mp4` videos), preventing redundant vision token consumption across the 500 scored requests while counting all VLM indexing and targeted inspection calls used to produce `output.csv`.
- Standard reference rates per 1M tokens applied for cost estimation (`gemini-3.1-flash-lite`: $0.07 input / $0.30 output; `gemini-3.5-flash-lite`: $0.10 input / $0.40 output; `nvidia/nemotron-3.5-lightning-30b-a3b`: $0.10 input / $0.30 output; `nvidia/nemotron-3.5-super-vl-120b-a12b`: $0.30 input / $0.90 output). Actual execution used Google Gemini Free Tier and NVIDIA NIM developer credits.
