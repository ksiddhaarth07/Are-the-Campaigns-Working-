# Token Usage and Cost Analysis

- **Run Scope:** sample_marketing_requests.csv (37 requests) (`37` marketing requests)
- **Total Model Calls:** `207`
- **Total Input Tokens:** `2,298,549` (avg `62,122.95` / request)
- **Total Output Tokens:** `70,900` (avg `1,916.22` / request)
- **Total Tokens:** `2,369,449` (avg `64,039.16` / request)
- **Estimated Total Cost (USD):** `$0.2582`
- **Estimated Cost per Request (USD):** `$0.006979`

## Per-Model Breakdown

| Provider | Model Name | Model Calls | Input Tokens | Output Tokens | Total Tokens | Avg Tokens / Request | Est. Total Cost (USD) | Est. Cost / Request (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Google Gemini API | `gemini-3.5-flash-lite` | 207 | 2,298,549 | 70,900 | 2,369,449 | 64,039.16 | $0.2582 | $0.006979 |
| **Overall Total** | **All Models** | **207** | **2,298,549** | **70,900** | **2,369,449** | **64,039.16** | **$0.2582** | **$0.006979** |

## Call Purpose Breakdown (Token Efficiency & Caching)

| Component / Stage | Calls | Input Tokens | Output Tokens | Total Tokens |
| --- | ---: | ---: | ---: | ---: |
| `campaign_agent` | 116 | 1,817,019 | 28,352 | 1,845,371 |
| `verifier_repair` | 5 | 7,669 | 1,884 | 9,553 |
| `vlm_creative` | 86 | 473,861 | 40,664 | 514,525 |

## Pricing Assumptions & Efficiency Notes

- Multimodal creative inspection caches structured VLM scene/timestamp/visual analyses keyed by SHA-256 hash across the 88 shared media files (`60 .jpg` images and `28 .mp4` videos), preventing redundant vision token consumption across the 500 scored requests while counting all VLM indexing and targeted inspection calls used to produce `output.csv`.
- Standard published list rates per 1M tokens are applied (`gemini-4-hydrogen`: $0.30 input / $1.20 output; `gemini-4-argon`: $1.25 input / $5.00 output; `gemini-4-carbon`: $2.50 input / $10.00 output; `gemini-3.5-flash-lite`: $0.10 input / $0.40 output).
