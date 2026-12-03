
# A Web-Scale Pretraining Corpus Pipeline

November 2026.


## Introduction

Modern pretraining requires clean, deduplicated data pipelines wherein records do not overlap. Building such pipelines is nontrivial due to the scale of training data. Web-scale data pipelines must accommodate stage-wise processing as this prevents loss of processed samples. Further, these stages must be independent of each other and execute in parallel over chunks of data. This enables the workflow to be non-blocking for each data shard and pipeline stage.

We utilize these design decisions to construct a small web-scale pretraining pipeline. The pipeline prepares a training corpus as tokens which can be consumed by a Large Language Model (LLM). The setup reads Common Crawl WET records, parses textual columns from each record, cleans the text, then tokenizes and packs it as sequences. Our main focus is on three aspects of the pipeline - 

* Parallelism - Since Common Crawl records are large in number, we parallelize data loading, cleaning and processing by allocating each record to a worker. Each record is treated as a data shard which is processed and stored independently.
* Crash Tolerance - Parallel worker processes may crash or stall when processing data. This may lead to lost progress. In order to preserve past processed records at each stage, we use a dedicated manifest strategy that logs progress when each worker completes processing.
* Configurable scale - Finally, we design the pipeline as a customizable module which can be scaled up or down depending on the number of records. Worker pool sizes can be increased or reduced and each stage is isolated from the previous stage allowing for storing intermediate processed records.

The full pipeline is available [here](https://github.com/karush17/data-pipelines/tree/main/web_scale).

```python
def hello():
    print("Hello World.")
```


## Pipeline Design

### WET Downloads

The first stage consists of downloading WET records from Common Crawl. We fix a `crawl_id` from which we download 10 records. The path for each of the 10 records is stored in the raw `wet.paths.gz`. These 10 paths, when extracted, each correspond to a `warc.wet` file which consists of textual records. Since WET records are large in size and can amount to thousands for a given crawl ID, the download stage is designed to be fault-tolerant. Each download is retried for a number of attempts and HTTP server errors allow for restarting the download after a backoff delay. 

While it is tempting to write two separate downloaders for the WET files and WARC record, we can reuse the same downloader for both cases. In the case of WARC records, the only additional step we implement is reading the records and iterating over entries to extract text. We discuss this in the ingestion stage.

### Ingestion

The ingestion stage consists of reading text entries from downloaded WARC records and storing them in dedicated parquet files. Each record is treated as a shard and allocated to a worker process which iterates over the record entries, extracts metadata and text, and writes the parsed data to a parquet. We interleave the downloading and ingestion process by assigning two separate worker pools to each of the tasks that run in parallel. Note that in order to parse a shard, it has to finish downloading first. This would require the ingestion executor to wait until the download worker has completed its work for that shard. We get around this waiting time by starting the ingestion worker only when the download worker finishes. This prevents stalled and waiting processes in the ingestion stage. The manifest is updated after completion of each worker.

Concretely, below are the steps for overlapping downloading and ingestion with two pools of parallel workers - 
* Initialize download and ingestion pools of workers
* Start download workers for each shard
* Once shard $i$ is downloaded, update the manifest and start ingestion worker $i$
* Once shard $i$ is ingested, update the manifest and flush and close the parquet

Downloaded paths are saved in the `data/raw` directory and ingested parquets are saved in `data/ingest` directory. The manifest is saved in `data/manifest` directory.


### Deduplication

We have now reached the cleaning and preprocessing steps of the pipeline. Cleaning starts with deduplication, wherein we remove similar records from parquets. Deduplication is carried out in two ways - (1) Exact deduplication and (2) Min Hash deduplication. In exact deduplication, we check for exact matches between records and remove the ones which match. This strictly preserves unique records in the corpus. In Min Hash deduplication, we find similar records to a given record based on a similarity measure (such as the Jaccard similarity). Formally, this includes normalizing the text, creating shingles (overlapping n-grams) of the document text, computing Min Hash signatures (such as SHA 256) and estimating similarity. Each step is conducted serially as we have to iterate over all records and all documents in a record. Signatures are created and updated separately for each document in the record, and similarity is computed with respect to a fixed record. Samples that fall below a similarity threshold are accepted, while others are rejected.

As before, we parallelize this process using a worker pool over record data shards. Note that similarity computation and filtering candidates has to be done globally, i.e.- we can only filter duplicates once all documents have been curated. This limits worker parallelism up to the Min Hash signature stage. Thus, each worker reads documents from its parquet shard, normalizes the text, creates shingles and provides SHA 256 signatures. Processed text and signatures are then pooled globally and deduplication takes place using Jaccard similarity. Once candidates are grouped into their respective clusters based on Jaccard similarity, we only keep the first sample from each cluster. This provides a richer and morediverse set of samples for the training corpus. As before, the manifest is updated after each worker computes signatures and deduplication is completed.

Since parallel workers primarily compute the signatures, we cache and manifest these signatures following worker completion in `data\dedup_sig`. The deduplication process does not write unique records to disk, instead we return pointers to unique rows of each record shard.


### PII Scrubbing and Redaction

Following deduplication, we scrub Personally Identifiable Information (PII) such as emails, phone numbers and IP addresses. This requires matching strings with their corresponding formats for each document, i.e- we again have to iterate over all unique records and documents. Thankfully, this is straightforward and does not require any global operations in the main thread. Thus, we distribute scrubbing across workers wherein each worker iterates over all documents in a record shard, identifies matching string formats and redacts them in case of a match. Emails are redacted as `<EMAIL>`, phone numbers are redacted as `<PHONE>` and IP addresses redacted as `<IPV4>`. Since this stage is optimized using string matching via regular expressions and the number of unique records is handful, we do not manifest progress across workers.

Redacted records are stored in `data/pii`.

### Tokenization and Packing

Finally, we tokenize and pack redacted records into token sequences. These token sequences can then be ingested into an LLM for training or finetuning. Tokenization and packing can again be offloaded to parallel workers which read each document in a shard, pass it through a pretrained tokenizer (such as in `huggingface`), and save token IDs as arrays.

Packing token IDs into sequences requires fixed-length arrays for each shard. Since documents in a given shard have variable lengths, we instead pack at the shard-level. That is, we extract token IDs for each document in a shard, stack these IDs into a single long stream of token IDs, and then pack them into sequences of length `max_seq_len`. This yields an array of `[num_seqs, max_seq_len]` where each sequence is unpadded and remaining tokens are dropped.

Packed token IDs can now be ingested by a model for training. These can be found in `data\tokens`.

## Future Steps

While our pipeline is robust to server faults and worker crashes, it can still be improved in various ways. Below we list further improvements which would reflect a production-level implementation.

* Manifest at each stage - Our scrubbing and tokenization stages do not maintain a manifest. A more refined approach would log scrubbed shards and redacted entries along with tokenizer progress. This would provide additional robustness in cases wherein the dataset size reaches TBs.
* Deduplication with a lower cutoff similarity threshold - Our Jaccard similarity cutoff threshold is set to 0.8. While this is reflective of a minimal pipeline, real-world web-scale pipelines might consider a larger threshold as data volume grows. This would allow preserving more documents for training.
* Isolated workflow - Each stage of our pipeline runs separately. This is inefficient in a production setting wherein data requirements might be more urgent. Preprocessing stages may be overlapped by using distributed worker pools and initializing workers once previous stage workers finish their tasks, similar to the overlapped download and ingestion stages.




