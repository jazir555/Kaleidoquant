# vLLM tuning

Follow a single request from the scheduler through draft, verify and commit. Start in eager mode with a short block. Record the committed prefix length, reserved speculative slots, remaining token budget and a stable request ID. [Reference fixtures](BEST_PRACTICES.md)

## Verify the worker’s state

| Worker stage | Test |
| --- | --- |
| Draft | Run the same prefix with and without the draft adapter. Check that draft-only projections and expert routing leave the frozen verifier’s logits and committed state intact. |
| Tree verification | Join the scorer and worker traces by request ID. Compare proposed parents with the active verifier rows. Confirm a branch by finding two verified children of one parent. Check sibling isolation with independent causal passes. |
| Commit and rollback | Force a mid-block rejection. Compare next-token logits with a fresh prefill of the accepted prefix. For a hybrid model, also compare recurrent and convolution state. Repeat with EOS inside a block and a one-token budget. |
| Batching and capture | Swap the order of two requests with different prefix lengths and trees. Repeat in eager and captured modes. For ports that support concurrent requests, cancel or preempt one and verify the other request’s output and cache ownership. |

## Measure one optimization at a time

Profile draft projections, expert routing, verify attention and state commit separately. When fusing a kernel or sharing experts, check greedy parity, accepted tokens per verifier call and time per call. For tensor-parallel execution, check state on each shard. Test the attention backend actually selected for the deployed GPU and include any skipped tests in the results.

Compare throughput with ordinary AR at the same target precision, context lengths and concurrency. Record the adapter, head and engine revisions, GPU, time to first token and post-prefill throughput. Collect diagnostic traces in a separate run because synchronization can affect timing. [Worked worker trace](../serving/vllm/nemotron-lightning/README.md#trace-a-learned-tree-for-one-request) · [Lightning tuning and upstream tests](../serving/vllm/nemotron-lightning/README.md#worker-tuning)
