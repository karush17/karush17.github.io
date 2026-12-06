# Back of the Envelope Training

December 2026.

## Introduction

Large scale training requires infrastructure planning. One must optimize the training pipeline so that hardware is utilized at its best and processes overlap in order to maximize the number of goodput hours. Designing such pipelines requires computing and achieving throughput targets for a given model size and token/FLOPs budget. In the case of inference, the problem shifts to addressing a compute-memory tradeoff arising from the KV Cache in attention. We study this process of computing and optimizing the training and inference design by obtaining back-of-the-envelope estimates. We study the example of a small 8B model. We analyze the pretraining and inference stages. Through this process, we obtain design choices which support optimal training and serving of these models.

## H100 Specifications

Before we start, we fix our choice of hardware. We select H100 GPUs as our accelerators as these serve as the modern standard for efficient training. A single H100 GPU has the following specifications - 
* Peak bf16 compute FLOPs - 990 TFLOP/s (amount of floating point operations conducted per second)
* HBM Bandwidth - 3.30 TB/s (amount of memory read/written per second)
* HBM Capacity - 80 GB (memory capacity)
* Ridge Point - 295 FLOP/byte (Peak Arithmetic Intensity, point beyond which device becomes compute bound)

These numbers are important as they determine the ceiling of the training pipeline. Theoretically, it is possible to operate the H100 at its peak. Practically, we will assume that our device operates at 40% utilization for a given model (also called Model FLOPs Utilization (MFU)).

## Training an 8B Model

We start by considering the Llama 3 8B model. Being a small model, this fits on a single H100 GPU. Thus, our focus is on optimizing compute targets for the training process. We begin by defining the training setup and calculating the exact parameter count.

The 8B variant has 32 layers, 4096 model dimension, 32 Q heads, GQA factor of 8, head dimension 128 and FFN dimension 14336. The total vocab size is 128256 with a pretraining context of 8k. Total pretraining tokens are 15T.

### Pretraining

We now compute the number of parameters per layer.

|Setting|Value|
|:-----:|:---:|
|Attention/Layer|41,943,040|
|MLP/Layer|176,160,768|
|RMSNorms/Layer|8192|

This gives 218,112,000 params per layer. Across 32 layers, we have 218,112,000 $\times$ 32 = 6,979,584,000. In addition, we have the input embedding $V \cdot d$ as 525,336,576. Similarly, we have the LM head with 525,336,576 parameters. Thus, the total number of parameters are $6,979,584,000 + 525,336,576 + 525,336,576 = 8,030,261,248 = 8.03$B.

This is what we expected for the 8B model. We are now ready to calculate compute metrics for designing our training system. Firstly, we calculate the number of FLOPs we must do for one token.

$$
\text{FLOPs / token} = 6 \times \text{# params} = 6 \times 8.03 \times 10^{9} = 48.18 \text{ GFLOPs}
$$

Note that here we sometimes ignore attention FLOPs since these only dominate at long context. Including these in our calculation gives an additional term of $6 \times \text{ layers} \times \text{model dim} \times \text{sequence length}$. Adding this term for 8k context length gives the below number.

$$
\text{FLOPs / token (including attention)} = 48.18 \text{ GFLOPs} + 6.29 \text{ GFLOPs} = 54.57 \text{ GFLOPs}
$$

We now use this number to calculate the total training FLOPs for all 15T tokens.

$$
\text{Total FLOPs} = 54.57 \times 10^{9} \times 15 \times 10^{12} = 8.18 \times 10^{23} \text{ FLOPs}
$$

Okay, so we now have an estimate of how much computation our setup will perform. At 20 tokens per parameter following Chinchilla-optimality, we would expect our model to be trained on $8.03 \times 20 = 160.6$B tokens. So we are way past the optimal threshold and prioritizing a smaller model for inference.

We now calculate how much time it will take to train the model. For a single H100 GPU at 40% utilization, we can conduct the following operations per second.

$$
\text{MFU FLOPs/s} = \frac{40}{100} \times 990 \times 10^{12} = 396 \times 10^{12} \text{ FLOPs/s}
$$

So the total time it will take is the number of FLOPs divided by the MFU FLOPs per second.

$$
\text{Training Time} = \frac{8.18 \times 10^{23}}{396 \times 10^{12}} = 2.06 \times 10^{9} \text{ s} = 573.79k \text{ GPU hours}
$$

On a single H100 GPU, this will take 65.5 years. On 1024 GPUs with DDP, this will take 23.34 days. Note that these times exclude cluster faults, GPU failures, restarts and debugging. Considering these reduces the effective utilization. Meta reports 1.3M GPU hours which is achieved at 17% utilization.

Our training throughput comes out to be $0.4 \times 990 \times 10^{12} / 54.57 \times 10^{9} = 7256$ tokens/s.

We now calculate memory requirements for model training. While the model itself fits on a single 80GB GPU, the combined state does not.

|Item|Bytes/param|Total|
|:--:|:---------:|:---:|
|BF16 weights|2|16.1 GB|
|BF16 grads|2|16.1 GB|
|FP32 master weights|4|32.1 GB|
|FP32 Adam m, v|8|64.2 GB|
|Total|16|128.5 GB|

Thus, we now have a tradeoff between memory and communication. We can either conduct DDP, keep model replicas on each device and communicate master weights and Adam moments via the host device. Or we can switch our sharding strategy to FSDP/ZeRO-3 sharding and shard weights, grads and optimizer states. Since the latter requires low bandwidth utilization, we select this across an 8 GPU node which brings the memory to $128.5 / 8 = 16.1$ GB per GPU.


### Inference

Once we have trained our model, we serve it via a similar node setup. In order to efficiently serve the model, we again need to address compute-memory tradeoffs. These tradeoffs primarily arise from the KV Cache storing and updating projections for all tokens in the request.

Given that our model is 16.1 GB in BF16, we are interested in the size of the KV Cache. During the prefill stage, the cache occupies $128$ KB per token.

$$
\text{KV Cache / token} = 2 \times \text{layers} \times \text{kv heads} \times \text{head dim} \times \text{2 B} = 2 \times 32 \times 8 \times 128 \times 2 = 128 \text{ KB / token}
$$

This is 1 GB per 8k sequence and 16 GB per 128k sequence. If we were to remove GQA, the number of KV heads would grow $8\times$, bringing the size to 8 GB per 8k sequence.

#### Prefill

Prefill is compute bound as it primarily relies on batched matmul operations to compute KVs for context sequence. Since we only conduct the forward pass, we are interested in the Time To First Token (TTFT) metric.

We first compute the number of FLOPs for an 8k sequence.

$$
\text{Total FLOPs} = 2 \times \text{params} \times \text{sequence length} = 2 \times 8.03 \times 10^{9} \times 8192 = 131.56 \times 10^{12} \text{ FLOPs}
$$

Again, we have omitted attention here. If we include attention, we would have an additional $2 \times \text{layers} \times \text{model dim} \times \text{sequence length}^{2} = 2 \times 32 \times 4096 \times 8192^{2} = 17.59 \times 10^{12}$ FLOPs. At 40% MFU, we obtain the below TTFT.

$$
\text{TTFT} = \frac{(131.56 + 17.59) \times 10^{12}}{396 \times 10^{12}} = 0.377 \text{ s}
$$

#### Decode

We move to decode. Decoding each token is memory-bound as we read all the weights, KV Cache and then compute attention. Further, KV Cache is updated at each step with the new token's keys and values.

Thus, we focus on memory-based metrics to compute Inter-Token Latency (ITL). At each step, we use $\text{weight bytes} + \text{KV Cache bytes}$ amount of memory per sequence. For 8 sequences, we have,

$$
\text{Total Memory Utilization} = (7.505 \text{ GB } \times 2 \text{B}) + 1 \text{GB} \times 8 \text{(sequences)} = 23.01 \text{ GB}
$$

Our H100 GPU, at 40% utilization, provides a bandwidth of $0.40 \times 3.3 \times 10^{12}$ = 1.32 TB/s. Thus, each step of decode has the below ITL.

$$
\text{ITL} = \frac{\text{Memory Utilization}}{0.40 \times \text{Peak Bandwidth}} = \frac{23.01 \times 10^{9}}{0.40 \times 3.3 \times 10^{12}} = 17.43 \text{ ms}
$$

Note that this time grows with the number of batched sequences. Shifting from 8 to 64 sequences, we end up with 79.01 GB of memory utilization yielding a 59.86 ms ITL. That is, we observe a tradeoff between batch size and decode step time. A larger batch size makes prefill compute bound but may hurt latency in the decoding step. Decode only becomes compute bound when matmul arithmetic intensity $\approx$ batch size, i.e., once batch size $\geq$ ridge point.

## Things To Keep in Mind

There are a few things to be kept in mind when calculating numbers.

* Parallelism effectively reduces pretraining/prefill time by a large margin. However, this comes at the cost of frequent failures and fault-prone setups. Looking at MTBF, if one node fails every $M$ hours, a job of n nodes fails every $M / n$ hours. That is, we end up facing a tradeoff between maximizing goodput and minimizing faults. This calls for fault-tolerant pipelines.
* Getting away with a smaller model size for more tokens is a cheap way to minimize inference load. This works well for selective vocabularies and fewer trainable tokens. At larger token budgets, trading off parameter counts hurts model quality.
* Ideally, we would like accelerators to operate closer to peak utilization. However, this is seldom the case. One must expect a modest 40-50% utilization in a cluster setup.
* In case of larger model sizes and prefill setups, sequence-level parallelism with continuous batching serves as an efficient recipe. Sequences are processed independently over a single device and prefill overlaps decode once caches are available. More generally, common organization-wide caches may be used in order to prevent prefilling sequences altogether for common prefixes.

