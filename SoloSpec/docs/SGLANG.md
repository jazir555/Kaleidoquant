# SGLang tuning

Start with one request on an idle server. Collect a greedy trace from ordinary autoregressive decoding and the speculative worker on the same prefix. Check greedy tokens and stop behavior before timing the worker. [Reference fixtures](BEST_PRACTICES.md)

## Check the tree delivered to verification

Join scheduler and worker events by request ID and round. For each verifier call, compare the scorer’s parents with the active rows, positions and mask the verifier consumed. Confirm that the accepted path was committed. Include a branched tree and a forced rejection.

Test each sampling control on a prompt where it changes ordinary AR output. Try a strong token bias, a repetition penalty and a grammar with a single valid answer. Check that unsupported settings return an error before streaming starts and that a valid request still works afterward. [Request-control examples](../serving/README.md#request-controls)

Place a stop token inside an accepted block and compare the raw output IDs and finish reason for limits before, at and after the stop. Use the native endpoint when a streaming proxy coalesces blocks. [Worked serving checks](../serving/sglang_qwen38/README.md#serve-qwen38-27b)

## Profile draft, verify and commit

| Trace symptom | Experiment | Check after the change |
| --- | --- | --- |
| GPU idle between draft and verify | Trace scoring, parent selection and dispatch separately. Look for host scalar reads and per-round allocations. Preallocate scratch buffers. | Send two different trees of the same shape. Check each tree’s parents and mask in eager execution and graph replay. |
| Verification slows with context length | Hold tree width fixed. Measure prefix and branch attention time and KV traffic separately. | Compare each branch with an independent causal path, including the oldest visible key in sliding-window layers. |
| A faster draft kernel yields little throughput gain | Sweep one control at a time, such as tree width or draft expert count. Record committed tokens and milliseconds per call. | Recheck the verifier logits after rejection and the output length distribution on the same prompts. |

Keep speculative state separate until commit. If the target uses recurrent or convolution layers, restore their state on rejection along with KV. Test a ragged request after a full captured block to catch stale rows. Compare end-to-end tokens/s against tuned AR at the intended concurrency. [Chain and tree example](../serving/diffusiongemma/README.md#sglang)
