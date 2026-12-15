# Final round (id 4), 2026-12-15: text vs voice

Andrii's system (`andrii/text`), RTX 3090 on vast.ai. Text: ensemble qwen3.5:9b:v2 + ministral-3:14b:v3 + gemma4:12b:v3. Voice: qwen3.5:9b:v2 + gemma4:12b:v3, Whisper large-v3-turbo (beam 5). Both with --escalate, threshold 0 (always answer). Team score 615 -> 931.

Runs: `ensemble_rag_escalation/data/runs/20261215-145121_live_3ff283` (text), `ensemble_rag_escalation/data/runs/20261215-145808_live_69a240` (voice).

## Results

| Category | Text correct | Text acc. | Text points | Voice correct | Voice acc. | Voice points |
|---|---:|---:|---:|---:|---:|---:|
| high_school_science | 10/10 | 1.000 | +18 | 10/10 | 1.000 | +18 |
| university_knowledge | 10/10 | 1.000 | +42 | 7/10 | 0.700 | +22 |
| science_nature | 10/10 | 1.000 | +34 | 9/10 | 0.900 | +26 |
| ancient_history | 9/10 | 0.900 | +28 | 7/10 | 0.700 | +18 |
| entertainment | 9/10 | 0.900 | +28 | 6/10 | 0.600 | +22 |
| philosophy_psychology | 10/10 | 1.000 | +34 | 9/10 | 0.900 | +26 |
| **All** | **58/60** | **0.967** | **+184** | **48/60** | **0.800** | **+132** |

## Timing (seconds)

Answer time = server-measured `elapsedMs` (question served to answer received; limit 30 s text, 60 s voice). Solve = model time only. ASR = download + Whisper for the 5 clips.

| Category | Text p50 | Text p95 | Text max | Text min margin | Voice p50 | Voice p95 | Voice max | Voice min margin | Voice ASR p50 | Voice solve p50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| high_school_science | 4.6 | 5.2 | 5.3 | 24.7 | 6.0 | 7.3 | 7.7 | 52.3 | 2.2 | 3.6 |
| university_knowledge | 7.9 | 13.2 | 14.7 | 15.3 | 14.7 | 25.2 | 26.2 | 33.8 | 2.6 | 12.4 |
| science_nature | 4.9 | 5.5 | 5.7 | 24.3 | 6.2 | 7.1 | 7.4 | 52.6 | 2.2 | 3.9 |
| ancient_history | 4.9 | 7.3 | 7.4 | 22.6 | 5.9 | 9.4 | 9.6 | 50.4 | 2.0 | 3.9 |
| entertainment | 4.5 | 7.1 | 7.3 | 22.7 | 6.1 | 8.2 | 8.5 | 51.5 | 2.1 | 4.0 |
| philosophy_psychology | 4.6 | 7.5 | 7.7 | 22.3 | 5.9 | 6.6 | 6.7 | 53.3 | 2.1 | 3.7 |
| **All** | **4.9** | **9.5** | **14.7** | **15.3** | **6.1** | **21.7** | **26.2** | **33.8** | **2.2** | **3.9** |

No late answers, abstentions or errors in either run. Margin = time left before the deadline.
