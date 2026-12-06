# Minimal Inference Engine for Qwen 2.5

November 2026.

## Introduction

Large Language Models (LLMs) are served as part of a larger system that manages user requests and model responses. Such a system requires coordination between various modules such as tokenizing requests, fetching cached keys and values, obtaining model logits, sampling next tokens and streaming tokens to the user. Here we implement these modules in a minimal way with the objective of understanding how each stage coordinates with the others.

Concretely, we focus on three important aspects of the inference pipeline - 
* KV Cache - How key and value projections are cached in an efficient manner.
* Scheduler - How user requests are scheduled and processed in order.
* Engine Loop - How the engine manages each request in a loop.

The full pipeline is available [here](https://github.com/karush17/inference-engines/tree/main/minimal_inference).

## Inference Engine

Our system has various components which we list below - 
* Config - This is model configuration consisting of hyperparameters and generation parameters.
* Model - This is our model architecture implemented in torch. We use the Qwen 2.5 model which is a standard decoder-only transformer model.
* KV Cache - The cache contains key and value projections obtained during the prefill stage. In the decode stage, the cache is updated to store keys and values for each step. This is compute efficient as it prevents recomputing all keys and values at each step.
* Sampling - We utilize a batched top-k nucleus sampler with a repetition penalty.
* Detokenizer - The detokenizer utilizes the tokenizer to map token ids to raw text.
* Scheduler - The scheduler acts as a coordinator for each decode step. It primarily acts as a manager for the KV cache accepting, processing and terminating decode steps based on available memory.
* Engine - The engine is the main entry point for the inference pipeline. It coordinates across all stages, accepts user requests and returns processed responses.
* Runner - The runner constructs an async app around the engine. It accepts user inputs and returns responses by communicating with the engine via queues.

We now focus on each stage and discuss the cache, scheduler and engine loop in detail.

### Configuration

Model configuration acts as the common object for the workflow. The config is loaded once at initialization and passed around to all stages of the pipeline. Config stores both model hyperparameters and generation parameters. Note that we require the config to match the `huggingface` config for Qwen 2.5 for a compatible model load. The model is placed in `models\qwen2.5-0.5b-instruct`. This consists of model weights, `config.json` and tokenizer configs. At initialization, model and config are loaded from the saved directory.

### Model

While loading pretrained models from `huggingface` is trivial, this omits most issues one might face when working with a raw model implementation. Thus, we implement the Qwen 2.5 model from scratch in torch. The architecture is implemented in `model.py`. Being a decoder-only transformer model, the architecture consists of the embedding layer, RoPE positional embeddings, transformer layers, Grouped Query Attention (GQA), causal masking, projection MLP and the LM head. The main challenge in modeling arises in matching the architecture with model specifications at load time. Model weights, when loaded from the saved directory, conflict in two cases - (1) pretrained weights do not contain any bias parameters so we disable bias in our implementation, and (2) parameters must not require grads so we switch to inference mode during the load.

Once the model is loaded and each parameter is assigned to its architecture module, we can proceed to the prefill stage.

### KV Cache

Caching key and value projections of tokens is a common strategy to make inference computationally efficient. Instead of recomputing keys and values at each step, we can cache hem for all previous steps and only compute keys and values for the current step tokens. This breaks the generation process into two stages - 
* Prefill - We pass the context prompt through the model, acquire keys and values for each token in the prompt and cache them in our KV Cache.
* Decode - At each step, we use the past keys and values to compute attention weights, compute logits, and update our cache with the keys and values from the current step.

Various optimization strategies exist for making the cache efficient. A common approach is _Paged Attention_, which uses physical addresses in memory to save keys and values. This provides two benefits. (1) Firstly, reads and writes are instant as we only access relevant blocks for a given query. (2) Secondly, storing adjacent tokens in nearby block offsets better organizes our memory usage in virtual memory.

We implement Paged Attention by making use of a block allocator. The block allocator allocates table blocks to each key and value projection. Once a block becomes available, assignment is instant. In case blocks are full, requests must wait before the allocator frees memory space. The paged attention backend assigns slots for each token within a block. This leads to a `BxT` block table wherein token slots are stored in row major mapping in the physical memory space. When keys and values, for past tokens, are required, the block table is indexed and reformed. New keys and values have memory spaces reserved in the block table. Such an approach prevents memory leaks by restricting the block table from growing.

### Sampling

Once we have conducted attention and acquired model logits, we would like to sample token ids from our logits. Standard greedy sampling is efficient but it restricts model quality and response diversity. At the same time, beam search picks the top-k likely candidates but it may include probabilistically unreliable candidates for longer sequences. We thus use a combination of top-k and top-p nucleus sampling which first samples the top-k tokens and then picks the smallest set of tokens whose probabilities add up to p.

For each user query, we acquire logits and select the top-k entries. Remaining entries are masked and the top-k token distribution is converted to a valid probability distribution via softmax. We then compute the cumulative sum and drop entries outside the smallest set whose cumulative probability reaches p. Discarded entries are again masked and the cumulative sum is recomputed. Finally, we sample a random number and identify its corresponding cumulative probability bin using `searchsorted`. This gives us an integer index which points to the corresponding token index of the vocabulary. The token index is our sampled next token.

### Detokenizer

Once we have the token id processed, we detokenize it using our model tokenizer. Similar to tokenization, this is a standard step in the pipeline. We keep in mind that `<EOS>` and terminating tokens are decoded separately by using a stop string filter. The filter waits and checks for the last few emitted tokens. In case any of the tokens falls in the list of `STOP` tokens, then we terminate the sequence. In any other case, the filter releases the tokens for streaming.

### Scheduler

We now arrive at the driving aspect of the pipeline. The scheduler acts as a controller for Paged Attention and block allocator. It manages ongoing requests via a custom Sequence object. The sequence of steps is add request $\rightarrow$ schedule $\rightarrow$ finish/preempt.

In the add step, the request is sent to a waiting queue. In case the KV block capacity for the request is available, then the request is moved from the waiting queue to the running queue. In the running queue, the sequence first in line is popped and checked for block availability. In case blocks are free, the sequence moves to the scheduled step for prefill/decoding.

In the schedule step, the sequence undergoes prefill and decoding, a forward pass for logits, sampling, and token id collection. Once generation completes, the sequence is marked as `finished` by the engine call and the scheduler clears it from the queue. In case generation is aborted, then the partially completed sequence is also cleared from the queue.

We note an edge case in scheduler processing. In case block capacity is not fulfilled for a sequence, this would require waiting for the previous sequences to be finished. Since this can be expensive for longer contexts, the block pool will consist of a few blocks left idle. In order to maximize usage, we adopt the LIFO approach and try to match capacity with the next available request. In case block capacity is not met, the most recently admitted sequence is paused and sent back to the waiting queue while the other sequence matching the capacity may be admitted. Prefill and generation then resume for the paused sequence once it re-enters the pool.

### Engine

The engine is the main entry point and the coordinator of the pipeline. It communicates with the running app thread via queues.

The engine consists of 5 key operations; (1) loading the pretrained model, (2) adding requests, (3) stepping the decode operation at each step, (4) generating the next token via the model forward pass and sampling, and (5) post-processing the generated tokens as request output. We have already covered loading of the model, generation and post-processing of tokens. We look at request addition and stepping in detail.

Each step of the engine consists of accepting incoming requests and passing them to the scheduler. In the same step, the engine also aborts generation of requests which are marked for abortion. Finished requests are checked and moved to the post-processing stage. These steps are managed via a threading lock which is held by the engine. Since the engine runs in its own separate thread, it holds the lock in order to protect queue access as the main runner app controls async queues and operations. Once the lock is freed and all requests are staged, the engine processes scheduled requests by passing them through the model, sampling tokens and updating their corresponding sequence objects.

The `_has_unfinished` function is accessed by the main thread to keep the app event loop running for submitted requests. When the function returns False and all other requests have finished and exited the queue, the app shuts down.

### Runner

Finally, we discuss the controller of the inference engine. The runner is an async wrapper around our main engine. It is constructed via FastAPI and served via a minimal uvicorn server. The runner submits requests to the engine by adding them to the queue and checks if past requests have finished. It also steps the engine to prefill and decode tokens. These tokens are collected via their respective async queues and streamed to the user. Once the sequence is finished, the runner removes it from the async queue.


Our runner architecture is similar to OpenAI's chat completions API. Each user is handed a request ID and an async queue. The runner controls all async queues while the engine runs in its own thread. Tokens are passed and fetched via these async queues. These are then chunked into serialized JSONs for streaming.


### Future Steps

While our minimal pipeline aims to best replicate modern inference engines, there are design decisions which can further strengthen the implementation.

* A fault-tolerant design will check the prefill, decode and post-processing stages with retries and timeouts. This will prevent request drops and the user will be aware of where the error occurred in the pipeline.
* A future setup could implement rate limiting and request waiting via semaphore blocks in async queues. This would allow traffic to be moderated and in better memory management.










