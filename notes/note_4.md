# LMSYS SFT Chat Pipeline

December 2026.

## Introduction

Data pipelines of today have a predefined schema. This arises due to the format of chat completions which are used in acquiring responses from Large Language Models (LLMs). We build such a pipeline which supports and works with a fixed chat completion schema. The pipeline carries out individual processing steps while maintaining the same data structure for each conversation. During model training and loading time, the schema is converted to tensors while maintaining shard IDs. Using these IDs, one can trace back the tokenized conversation all the way back to the source of the data.

Before we start, we formalize our data and model setup. We use the LMSYS-chat-1M dataset which consists of 1M turn-based conversations in different languages. Each conversation takes place between a user and a model (as assistant). Conversations vary in length and number of turns. Thus, each conversation is structured in the fixed chat completion schema wherein the `role` key denotes the role of the interactor (either user or assistant) and the `content` key contains the text response. We consider Qwen-2.5 7B instruct model for our setup. While we do not need the model, we use the pretrained tokenizer for tokenizing processed sequences and generating loss masks.

The full pipeline can be accessed [here](https://github.com/karush17/data-pipelines/tree/main/sft_pipeline).

## Pipeline Stages

We design the pipeline across three main operations. As a sanity check, one can conduct ingestion against a template schema to assess whether the data takes the desired structure.

* (Step 0) Ingestion - Check conversation samples against a template schema.
* (Step 1) Preprocessing - Filter chat completions for english language, complete assistant turns and correct order. Cleaning is followed by redaction of Personally Identifiable Information (PII).
* (Step 2) Judge Ratings - Rate each conversation for helpfulness and harmlessness using a fixed judge.
* (Step 3) Format and Split - Tokenize, pad and stack sequences. Generate loss masks for assistant tokens and split shards into training and test sets.

### (Step 0) Ingestion

Validating the shape and structure of our data is an important sanity check for our pipeline. We validate the structure of samples by creating a dummy ingestion process. Ingestion loads conversation samples from `parquet` data files into template dataclasses. This allows us to check for the presence of all desired fields as well as field types for each column. We support the ingestion process with a manifest file. This allows resumption from the last-validated sample index.

Upon running the ingestion process, we observe that samples of all 6 parquet shards contain the required `conversation_id`, `model`, `language`, `conversation` and `turns` columns. While there are other columns and metadata, we omit validation for these as our pipeline primarily requires conversation text and ids. 

### (Step 1) Preprocessing

Once the data schema is validated, we can begin preprocessing samples. The preprocessing stage consists of 4 operations:

* Language Filtering - We select samples where the language is English and discard other languages.
* Assistant Completions - We select samples where the assistant turns are complete. Incomplete text (due to token limits or partial responses) is omitted.
* Correct Turn Orders - We select samples where the order of turns is correct, i.e.- user $\rightarrow$ assistant $\rightarrow$ user $\rightarrow \dots$. Other turn orders are discarded.
* PII Scrubbing - We scrub per-conversation turn text for PIIs. These are redacted with placeholders such as `<NAME>`, `<IP_ADDRESS>`, `<EMAIL>` and `<PHONE>`. 

These operations require iterating over all samples, all turns of each sample, and all text strings of each turn. We thus distribute this process across shards wherein a shard represents a parquet file. Further, we utilize an iterative functional design wherein individual steps are packed in a sequence of operations and performed one after another. Each process reads batched rows from a shard and filters for English over the language column. This account for the bulk of discarded samples as LMSYS contains frequent multilingual conversations. Following filtering, samples with incorrect order are dropped by checking for alternating turns ending with the assistant turn. Then samples with incomplete assistant turns are dropped. Finally, we redact per-turn text in leftover samples. We reserve this step for last as this requires iterating over all text strings. Thus, following filtering, redaction is performed on a reduced number of samples per shard. Cleaned samples are stored as parquets in `data/clean/<SHARD_NAME>` by maintaining a dedicated manifest in `data/manifest`.

### (Step 2) Judge Ratings

SFT trains LLMs on selective high-quality datasets. Determining the quality of samples is an important step in this process. This step is carried out by rating conversations for a given set of criteria. LLMs are utilized as judges for rating conversations and flagging low-quality samples, if necessary. We implement this rating stage for all filtered samples.

Judging a single sample requires passing the complete conversation to the judge along with a rating prompt. The prompt fixes the rating scale (1-5) and defines the rating criteria. We ask the judge to rate conversations for helpfulness and harmlessness. These two criteria determine the utility of LLMs as safe interaction tools and helpful assistants for human use. Based on these criteria, we construct a schema which is the desired structure of the judge response. Thus, rating a single sample includes passing the rating prompt, conversation and schema to the judge, acquiring the response, validating the score range, and saving scores to a manifest cache. We maintain a cache for each conversation as this minimizes repetitive rating and OpenRouter API credit usage. The cache takes the structure `{"conversation_id": id, "helpfulness": helpfulness, "harmlessness": harmlessness}`. Each sample is identified with its conversation ID. In the event of a failure, the worker process iterates over to the last processed row group of the parquet shard, checks for all conversation IDs against the cache, and only sends rating requests for the unprocessed ones. Once all conversations have been rated, a separate thread pool loads the cache and appends the two ratings as columns into parquets for each shard. The second worker starts writing only once the first worker has finished rating and exited its pool. The manifest cache is stored in `data/manifest/<SHARD_NAME>` with rated conversations in `data/rated/<SHARD_NAME>`.

Due to the large number of conversations, a larger number of rating requests are made to the API. Further, some requests may take a longer time to process due to longer lengths. We circumvent these computational bottlenecks by using concurrency with a limited request budget per step. Our implementation uses `asyncio` with semaphore locks to constrain requests to 32 batches. Each request batch is processed concurrently via `gather` which returns ratings for the entire batch. While this induces minimal latency (in caching ratings once all requests are processed), rating requests are processed in separate threads resulting in overall efficiency gains.

We additionally note that not all models on OpenRouter support an output schema structure. In such a case the request is not processed and this may lead to a silent bug. We catch these as exceptions via HTTP 404 and HTTP 429 request errors. Since this happens frequently for free models, we instead use the schema as a tool call request. This trick allows us to pass the schema into our request and obtain a structured response. The judge interprets the task as a tool function and executes the function with the required ratings as return arguments. Ratings are then extracted from the tool call result of the response as the main result is empty in such a case.

### (Step 3) Format and Split

Cleaned and rated conversations can now be tokenized for SFT training. We utilize a pretrained tokenizer from Huggin Face and tokenize each parquet by loading it in batches. Each worker process in the pool processes one shard by loading a parquet, tokenizing conversations, padding and/or truncating the batch to `MAX_SEQ_LEN` and finally generating the loss mask. Tokenized batches and loss masks are stored as a `.pt` state dictionary mapping.

The main step in postprocessing is the creation of loss mask. The mask marks 1 for assistant tokens and 0 for all other tokens (including user tokens and special tokens). Naively, this can be implemented by looping over the sequence, checking for start of turn and assistant token, and masking all tokens within that turn up till the end of turn token. However, looping over all tokenized sequences is expensive. Instead, the process can be vectorized by tensor operations. This vectorized operation was generated by Claude Opus 5.5.

```python
def assistant_loss_mask(input_ids, im_start_id, im_end_id, assistant_id):
    B, S = input_ids.shape
    is_start = input_ids == im_start_id
    is_end   = input_ids == im_end_id

    # <|im_start|> immediately followed by the assistant role token opens a span
    next_is_asst = torch.zeros_like(is_start)
    next_is_asst[:, :-1] = input_ids[:, 1:] == assistant_id
    opens = is_start & next_is_asst

    # Any im_start/im_end sets the state; everything else inherits it
    is_event = is_start | is_end

    # Index of the most recent event at or before each position (-1 if none)
    pos  = torch.arange(S, device=input_ids.device).expand(B, S)
    last = torch.where(is_event, pos, torch.full_like(pos, -1)).cummax(dim=1).values

    # Inside an assistant span if the most recent event was an opener
    inside = opens.gather(1, last.clamp(min=0)) & (last >= 0)

    # The im_start / im_end tokens themselves are never trained on
    return inside & ~is_event
```

Given tokenized ids, start-of-turn id, end-of-turn id, and assistant id, we create boolean masks for the start and end of a turn. These masks mark switch events wherein the turn switches from one party to another. We then identify all positions where the next token is the assistant id. We will now use the event mask and the next token assistant mask to create the final loss mask. First we create position indices for each sequence. We keep those positions where an event occurred (i.e.- start or end of a turn) and all other positions are marked by -1. A cumulative maximum over these positions retains the index of the latest event. That is, for a gathered array of `[-1, 1, -1, -1, 4, -1, -1]`, the operation returns `[-1, 1, 1, 1, 4, 4, 4]` where 1 and 4 are the indices where the turns switched. Based on these last event markers, we check whether we are inside an assistant's turn or not. That is, suppose the start id is true, and next assistant token id is true, we gather and retain the index of this event up till the next switch. The `inside = opens.gather(1, last.clamp(min=0)) & (last >= 0)` implements this by gathering booleans of such indices up till the next turn switch. We return this as our loss mask after marking start and end token ids themselves to false.


## Future Steps


The data pipeline is scalable up to a few TBs of shard sizes. Beyond this, further improvements are required. We list a few of them below.

* Distributed processes operate per shard but process individual parquet files sequentially. One can make this scalable by initializing and operating pools across parquet files. Workers can then coordinate after processing a file and saving it in separate threads.
* Judge ratings use a lightweight free model which is rate-limited via the OpenRouter API. A more comprehensive approach could spend API credits for high-quality judge ratings.
* Our current concurrency setup is limited by the processing of all requests in a batched async job. A more optimized approach would initialize rating as a separate task and continuously send requests via the task. Ratings can then be fetched from an async queue. This prevents batch-wise blocking but may introduce backpressure on the queue.
* Our tokenization and padding operations use a maximum sequence length of 2048. However, a few LMSYS conversations are more than 5000 tokens. This leads to lower token retention at the cost of a lightweight scalable pipeline. Future steps can implement chunked processing of sequences following tokenization.

