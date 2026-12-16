# Best practices

Start with a tuned autoregressive (AR) baseline using the same target weights, tokenizer and precision. Record the adapter and head revisions, draft block width, carry inputs and sampling settings. Use a short prompt whose tokens you can inspect.

## Check one draft and verify cycle

1. Run a greedy request and compare the emitted IDs, including EOS, with ordinary AR. Force rejection at the first and middle positions, then full acceptance. After each case, re-prefill the committed prefix and compare its next logits with the running verifier. On hybrid targets, also compare recurrent and convolution state.
2. Place a stop token inside an accepted block. Set the output limit one below, at and one above that position. Check raw IDs, the number of returned tokens and the finish reason. Count a verifier bonus token once.
3. Exercise each advertised sampling control. Give a low-probability token a strong bias and place a stop token before a minimum length. Check for the requested behavior or an explicit client error. Compare filtered probabilities with AR on fixed logits, including combined top-k and top-p. Repeat a seeded request after unrelated traffic and test unseeded requests for accidental seed reuse.
4. At the first greedy mismatch, save the common prefix and top two target logits. Replay the prefix with fresh prefill, single-token decode and block verification. A tie there warrants a closer look at numerical precision.

## Replay a branch before optimizing it

Give a pending root A two children, B and C. Attach D to B and E to C. Verify D against an independent causal pass on `prefix + A B D`, and E against `prefix + A C E`. Change B and check that E’s logits stay within the reference tolerance. Force the verifier to choose C, commit that branch, and check the next logits against a fresh prefill. Repeat with a second tree of the same shape and different parents to exercise graph replay.

For each round, record the request ID, proposed IDs, scorer’s parent indices, parents consumed by verification, committed IDs, stop reason and backend. Use a synthetic or openly shareable prompt for published traces. Token IDs can be decoded. Identify weights and code by revision or digest and use repository-relative filenames.

## Measure the deployment configuration

Warm both servers and run the same prompts, output limits, concurrency and sampling settings on the same device. Measure prefill and decode separately. Report committed tokens per verifier call, milliseconds per call, decode tokens/s and end-to-end tokens/s. State how bonus tokens and clipped terminal blocks are counted. Compare against the tuned AR baseline, and check output lengths and EOS rates when interpreting a speedup.

[PyTorch reference](PYTORCH.md) · [SGLang tuning](SGLANG.md) · [vLLM tuning](VLLM.md)
