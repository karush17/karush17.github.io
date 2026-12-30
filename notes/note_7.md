# Midtraining Plan for a 70B Model

December 2026.

## Introduction

Pretraining requires planning runs to better utilize GPUs over a cluster. This process consists of constructing a plan, refining it and finalizing it so that the final training setup is compute-bound, i.e.- GPU utilization is at its empirical maximum. A communication-bound plan, on the other hand, wasted GPU hours, minimized goodput, and may result in frequent infrastructure failures such as straggler GPUs or crashed nodes. Here, we construct a compute-bound training plan for a 70B model. The process of this exercise is to cover and optimize for aspects seen in frontier-level training pipelines. We specifically focus on the midtraining stage, where the model has already been pretrained on a corpus and awaits continual training on newly accumulated data.

## Cluster Hardware, Model and Data Setup

We begin by fixing our hardware and model setup and making a few assumptions about our cluster setting. We select H100 GPUs as our accelerators as these are widely available and serve as the modern standard for efficient training. A single H100 GPU has the following specifications - 
* Peak BF16 compute FLOPs - 990 TFLOP/s (amount of floating point operations conducted per second)
* HBM Bandwidth - 3.30 TB/s (amount of memory read/written per second)
* HBM Capacity - 80 GB (memory capacity)
* Ridge Point - 295 FLOP/byte (Peak Arithmetic Intensity, point beyond which device becomes compute bound)

These numbers are important as they determine the ceiling of the training pipeline. Theoretically, it is possible to operate the H100 at its peak. Practically, we will assume that our device operates at 40% utilization for a given model (also called Model FLOPs Utilization (MFU)). We assume a cluster of 1024 GPUs wherein each node consists of 8 GPUs. GPUs within a node communicate via NVLink/NVSwitch that offers high-throughput data transfer ($W_{node}$) at 900 GB/s bandwidth. Communication between nodes takes place via InfiniBand cards that provide a ($W_{cluster}$) 400 GB/s bandwidth. We assume our training proceeds in BF16 data type and master weights and optimizer states are stored in FP32. This allows us to train in low precision with expanded while saving weights and conducting inference in high-precision.

Our model is 70B open-source model. We select the Llama 3 70B due to its wide availability and epxloration in prior studies. Below is a high-level architecture of the model along with the notation that will be used in our plan.
* Number of Parameters (N) - 70.6B
* Layers (L) - 80
* Hidden size (D) - 8192
* Sequence length (s) - 8192
* FeedForward Dimension (F) - 28,672
* Attention Heads ($n\_q$) - 64
* Key/Value Heads ($n_kv$) - 8
* Vocabulary Size (V) - 128,256

We further set the following parameters for our plan.
* Batch Size (B) - 48,000
* Number of GPUs/Chips (C) - 1024

Our dataset consists of 10T tokens across 1B documents, including the old data we replay. Replaying old data samples is essential as it allows us to preserve base model behavior and prevents degradation of model performance. The dataset is accumulated from diverse sources. Below is a realistic breakdown of the mixture.

|Source Type|Data Source|Percentage|
|:---------:|:---------:|:--------:|
|General|Common-Crawl WARC dumps, webpage crawls|50%|
|Code|Stack v3, Software Heritage, Github repository crawls|25%|
|Math|LaTeX docs, academic papers, open-sourced preprints, tutorials|10%|
|Academic|Public journals, periodicals, lecture series|5%|
|Low-resource Languages|preserved scripts, historical docs|~3%|
|Symbolic Text|Manual human interactions, conversation logs|~2%|

## Plan Ingredients

We now construct our midtraining plan. Our objective is to scale the plan to a stage where compute is the dominating aspect and communication is overlapped with GPU-heavy matmul operations. The plan consists of three aspects.
* 1. Training Data Mix - The data preprocessing and filtration pipeline.
* 2. Compute - Calculating the total training time and throughput over the cluster, while accounting for failures.
* 3. Parallelization Strategy - Determining the optimal distributed layout over GPUs to minimize communication and keep training compute-bound.

### 1. Training Data Mix

We first plan our training data setup. Here, we calculate the total number of tokens required to be processed in training, the total time it takes to preprocess ingested data, and how replaying data effects preprocessing efficiency. Below is the preprocessing data pipeline for constructing the training mix.

```text
Object Sotrage (S3, Azure, GCP) -> Language Filtering -> Exact Deduplication -> Global Fuzzy Deduplication (MinHash + LSH) -> PII scrubbing -> Tokenization
```

**Total Number of Tokens:** Given 10T across 1 B documents (10000 tokens/document), we first filter for selected languages which are low in number in the pretraining mix. Assume this allows us to retain 700 M documents. Exact deduplication further omits records which have an exact match in the pretraining set. Suppose we retain 600 M documents (since CC dumps have limited overlap with prior dump archives). The global deduplication stage conducts MinHash+LSH deduplication across the pretraining index. This step restricts similar documents during midtraining and diversifies the corpus. Deduplication at the global corpus level may leave us with 400 M documents assuming a 0.8 Jaccard similarity threshold. Finally, we scrub PIIs by redacting information instead of dropping records. Thus, our total documents are 400 M. At 10000 tokens/documents, we are left with $400 * 10^{6} * 10000 = 4T$ tokens.

**Total Preprocessing Time:** Preprocessing time is the sum of time taken per stage in the preprocessing pipeline. Suppose language filtering takes 2 seconds / document. For 1B documents, this takes $2 * 10^{9} / 60 * 60 = 5555555.556$ hours. Suppose exact deduplication per document takes 5 seconds. For 700 M documents this takes $972222.2222$ hours. Similarly, at 20 seconds per document, fuzzy deduplication, for 600 M documents, takes $3333333.333$ hours. And at 2 seconds / document, PII scrubbing, for 400 M documents, takes $222222.2222$ hours. Thus, the total preprocessing time on a single machine is $5555555.556 + 972222.2222 + 3333333.333 + 222222.2222 = 10083333.33$ hours. Assuming preprocessing is distributed over 8192 CPU workers, the time reduces to $1230.87$ hours or 51.28 days.

**Replaying Data:** We note that our above computation includes replay data extracted from the pretraining mix. These samples can be scaled up or down depending upon the type or domain of data utilized in midtraining. Suppose we scale down replay samples by 20% of the mix, this effectively reduces the corpus size and number of documents by 20%. Now assuming all other stages of the pipeline remain unaffected, this brings the total number of documents to $0.8 * 400 = 320$ M documents with 3.2T tokens. The total preprocessing time reduces to 984.69 hours. Similarly, suppose we scale replay up by 20% of the total mix, we get $1.2 * 400 = 480$ M documents with 4.8T tokens. This takes $1477.04$ hours to process. We thus observe a tradeoff between total processing time and replay data, increasing replay data allows us to retain model quality at the cost of added compute. On the other hand, decreasing replay data allows us to reduce compute at the cost of drifting model behaviors.

### 2. Compute

Once our data is preprocessed, we train the model. Training proceeds on 4T tokens on our 1024 H100 GPU cluster. We are interested in computing FLOPs per token, total number of FLOPs, total training time, model memory, and total memory of the train state. In the case of fault-tolerant training, we are also interested in calculating the frequency of checkpointing and the number of hot spares to reserve in case of a failure.

**FLOPs per token:** Total FLOPs per token are given by $6 \times # params$. At long context, we must also include the attention FLOPs. This gives the additional term of $6 \times L \times D \times s$. For 70.6B parameters, this is $6 \times 70.6 \times 10^{9} + 6 \times 80 \times 8192 \times 8192 = 423.6 + 32.21 \times 10^{9} = 455.81 \times 10^{9}$ FLOPs, or 455.81 GFLOPs, or 0.455 TFLOPs.

**Total FLOPs:** Total training FLOPs are given by $\text{FLOPs per token} \times # tokens$. For 70.6B parameters and 4T tokens, this $455.81 \times 10^{9} \times 4 \times 10^{12} = 1823.24 \times 10^{21}$ FLOPs, $1823.24 \times 10^{9}$ TFLOPs.

**Total Training Time:** We now calculate how much time it will take to train the model. For a single H100 GPU at 40% utilization, we can conduct the following operations per second.

$$
\text{MFU FLOPs/s} = \frac{40}{100} \times 990 \times 10^{12} = 396 \times 10^{12} \text{FLOPS/s}
$$

So the total time it will take is the number of FLOPs divided by the MFU FLOPs per second.

$$
\text{Training Time} = \frac{1823.24 \times 10^{21}}{396 \times 10^{12}} = 4.60 \times 10^{9} \text{s} = 1277.78k \text{hours}
$$

This is the total training time on a single GPU. Distributing this across 1024 GPUs gives $1247.83$ hours or 52 days. Note that these times exclude cluster faults, GPU failures, restarts and debugging. Considering these reduces the effective utilization. Meta reports 1.3M GPU hours which is achieved at 17% utilization.

Our training throughput comes to be $0.4 \times 990 \times 10^{12} / 455.81 \times 10^{9} = 2171.95 \text{tokens/s}$.

**Model Memory:** We now calculate memory requirements for model training. At BF16, each parameter utilizes 2 bytes in memory. For 70.6B parameters, this is $70.6 \times 2 = 141.2$ GB. Thus, the model needs to be sharded across devices. We select a suitable sharding strategy in the next section.

**Total Memory:** We now calculate the total memory requirement for the model state. The combined state includes BF16 weights, BF16 grads, FP32 master weights, and FP32 Adam moments m and v. This adds up to 

|Item |Bytes/Param|Total|
|:---:|:---------:|:---:|
|BF16 weights|2 bytes|141.2 GB|
|BF16 grads|2 bytes|141.2 GB|
|FP32 master weights|4 bytes|282.4 GB|
|FP32 Adam m, v|8 bytes|564.8 GB|
|Total|16 bytes|1.13 TB|

This further calls for a parallelization strategy sharding weights, grads and Adam moments.

**Checkpoint Frequency:** In order to implement fault tolerance, we need to estimate the _Mean Time Between Failures_ (MTBF). For a given node and cluster with M nodes, MTBF is given as follows.

$$
\text{MTBF (for a node)} = \frac{\text{Total Operation Time}}{\text{Number of Failures}}
$$

$$
\text{MTBF (for a cluster)} = \frac{\text{MTBF per node}}{\text{M (number of nodes)}}
$$

Given that each node operates for 1247.83 hours, suppose we observe 20 failures over this span. This gives a per node MTBF of $1247.83 / 20 = 62.39$ hours. That is, the node fails every 62 hours. Given that we have $\text{M} = 1024 / 8 = 128$ nodes, this gives a cluster MTBF of $0.48$ hours. That is, the cluster observes a failure every 28 minutes.

The Young-Daly formula tells us how frequenly should one checkpoint for a given MTBF. Given MTBF and $C$ as the time taken to write the checkpoint, checkpoint frequency W is given as follows.

$$
W = \sqrt{2 \times \text{MTBF} \times C}
$$

For our MTBF = 0.48 hours, assume an asynchronous checkpointer takes 60 seconds to write the model state in a separate worker process. This gives $\text{W} = \sqrt{2 \times 0.48 \times 0.0167} = 0.13$ hours. That is, we must store a checkpoint every 7.8 minutes. Note that this number can be increased by reducing the number of failures (and hence increasing MTBF). Suppose we reduce the number of failures to 5, we get an MTBF of 1.94 hours. This gives W = 0.25 hours, or 15 minutes.

**Hot Spares:** We can calculate the number of hot spares required by using Little's Law. Little's Law states that in a given system, the number of items in the system ($\mathcal{L}$) is given by the average arrival rate ($\lambda$) times the average time an item spends in the system ($T$).

$$
\mathcal{L} = \lambda \times T
$$

In the case of cluster failures, $\lambda$ represents the average failure rate of a node, $T$ represents the time it takes to repair the node, and $\mathcal{L}$ denotes the number of nodes in repair. Suppose a failure occurs every day, then $\lambda = 1$ failure/day. Suppose it takes 4 hours to repair a node, $T$ = 4 hours. Then, the number of nodes that are in repair $\mathcal{L}$ is $2 \times 4 / 24 = 0.33$ nodes, or $0.33 \times 8 = 2.64$ GPUs. This requires us to reserve 3-5 GPUs as hot spares everyday.

### 3. Parallelization Strategy

Distributing computation is essential for making training compute-bound. We first look at the parallelization strategies available and select the one that best fits our plan. Our decisions and calculations follow the recommendations of the [Scaling book](https://jax-ml.github.io/scaling-book/).

* Distributed Data Parallel (DDP) - Data is sharded along the batch dimension $X$, parameters are replicated across chips. Communication occurs during the backward pass. DDP is compute-bound when the per-device batch size exceeeds the node operational intensity.

$$
\frac{B}{X} > \frac{\text{Peak bf16 FLOPs}}{W_{node}}
$$

* Fully-Sharded Data Parallel (FSDP) - Data is sharded along the batch dimension $X$, parameters are sharded along the same axis. AllGather takes place just-in-time before use in forward pass. FSDP is compute-bound when the per-device batch size exceeeds the node operational intensity.

$$
\frac{B}{X} > \frac{\text{Peak BF16 FLOPs}}{W_{node}}
$$

* Tensor Parallelism (TP) - Data is sharded along the batch dimension $X$, parameters are sharded along the $Y$ dimension. AllGather and ReduceScatter take place before and after each block. TP is compute-bound when the per-device feedforward dimension exceeds the node operational intensity.

$$
\frac{B}{X} > \frac{\text{Peak BF16 FLOPs}}{W_{node}}
$$

Upon combining FSDP with TP along the batch dimension $X$, we become compute-bound when both the conditions are satisfied. This results in a new criterion which determines the number of GPUs along each dimension. Since the total number of GPUs $C = X \times Y$ (assuming two axes), we can determine the optimal number of GPUs as follows.

$$
X_{opt} = \sqrt{2 \times \frac{B}{F} \times C}\quad; Y_{opt} = \frac{C}{X_{opt}}
$$

FSDP+TP is compute-bound when the per-device batch size when the following criterion is met.

$$
\frac{B}{C} > \frac{left( \frac{Peak BF16 FLOPs}{W_{node}}\right)^{2} }{2F}
$$

* Pipeline Parallel (PP) - Parameters sharded along the $Z$ dimension, data sharded and rolled along the $Z$ dimension. Communication between stages is minimal. Due to the possibility of pipeline bubbles and our minimal setup, we ignore PP as a choice. 

For $B = 48,000$ and node operational intensity of $990 * 10^{12} / 900 * 10^{9} = 1100$ FLOPs/byte, we only require $X = 43.63 \approx 32$ to make DDP and FSDP compute-bound. However, this would require model states to be replicated on each device. Since the state is 1.13 TB, this sharding is not feasible. We thus have to conduct FSDP+TP and shard the model state as well. Computing $X_{opt}$ for $F = 28,672$ gives $X_{opt} = 58.55 \approx 64$ and $Y_{opt} = 1024 / 64 = 16$. We can validate that the setup stays compute-bound as $48,000 / 1024 = 46.875 > 1100^{2} / 2 \times 28,672 = 21.10$. Thus, a larger batch size combined with TP allows us to stay compute-bound.

## Future Steps

While our plan is comprehensive and makes realistic assumptions, several areas exist for refinement.
* We assume a simple cluster size of 1024 GPUs with minimal communication lapses. Production-level clusters scale to different data center and geographic locations which adds to the communication overhead. The [Scaling book](https://jax-ml.github.io/scaling-book/) recommends scaling communication operations by their respective bandwidths when calculating communication-bound overhead.
* Our setup assumes a decoder-only transformer model. Most frontier-models mix Mixtures of Experts (MoEs) which require additional All-To-All communication primitives and per-expert memory. This laters the total FLOPs and memory calculation. Further, during inference, only a subset of parameters are active which leads to a shift in numbers for KV cache computation and latency math.
* Lastly, our preprocessing data pipeline runs a global deduplication operation agains the whole pretraining corpus. This operation can be limited to scan only replay samples by increasing the jaccard similarity threshold. This will allow a reduction in compute with minimal loss of similar samples from our training mix.


