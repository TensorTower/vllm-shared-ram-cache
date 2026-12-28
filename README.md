# Shared RAM cache for several vLLM instances

*[Deutsche Fassung](README.de.md)*

Several vLLM instances on one server can share what they have already read. A long prompt that one instance has processed comes back from RAM, on every instance and even after a restart, instead of being computed again.

vLLM brings everything needed to store and load the data, no patch required. Two things were missing: something that keeps the store from filling up, and a way to choose the sizes. This recipe adds both.

We measured everything here on one server, with one model and one vLLM build ([commit 22b4575](https://github.com/vllm-project/vllm/commit/22b45754ab824e0c46dd482731087a3fb8adef4f), 25 December 2026). Test it yourself before you rely on it with another version.

## What it brings

| Prompt | Prompts tested | Read from scratch | Loaded from RAM |
|---|---|---|---|
| 32,000 tokens | 13 | 4,280 tokens/s | 56,400 tokens/s |
| 128,000 tokens | 6 | 3,140 tokens/s | 93,500 tokens/s |
| 249,000 tokens | 1 | 2,410 tokens/s | 125,300 tokens/s |
| 430,000 tokens | 1 | 1,780 tokens/s | 76,800 tokens/s |

The speed is the prompt length divided by the time to the first token. One instance read the prompts, then a second, freshly started one got them from RAM. While the longest prompt was loading, that instance was also answering other requests.

- **The answers are just as good.** After loading from RAM, 226 of 226 lookup questions about the prompts and 20 of 20 questions about images were answered correctly.
- **Nothing became noticeably slower.** New prompts were read at 99 to 100 % of the usual speed, a decode step took no longer, and the first token after a short follow-up question came 4 ms later.
- **The everyday gain is small.** Most conversations are still in GPU memory when the next question arrives. In a replay of our own everyday traffic, the store saved about 1.4 % of all prompt reading, and about 6 % around restarts. It helps most after a restart, when a conversation moves to another instance, and when a long prompt returns after the GPU has dropped it.

## How it works

```text
GPU 1 ──► stage, 16 GB ──┐
GPU 2 ──► stage, 16 GB ──┼──► shared RAM drive, 52 GB ◄── cleaner
GPU 3 ──► stage, 16 GB ──┘
```

While an instance reads a prompt, vLLM copies every finished block into a *stage* in RAM and from there into a file on a shared RAM drive (`tmpfs`). The file name is a hash of the text up to that point, so every instance finds the same block under the same name. If a prompt starts with something the GPU no longer holds, vLLM loads those files instead of computing them.

vLLM never deletes old files in this tier, and it has no size limit for it. `kv_store_cleaner.py` takes care of that: it deletes the files that have gone unused the longest, and gives memory back when the server runs low.

vLLM's own documentation: [KV offloading guide](https://docs.vllm.ai/en/latest/features/kv_offloading_usage.html).

## Setting it up

You need Linux 6.4 or newer, systemd, Docker, Python 3 and a vLLM version with `OffloadingConnector` and its `fs` tier. All instances that share a store must use the same vLLM build, the same weights and the same settings.

The commands are the ones we use ourselves, with neutral names and paths. We also pin the cleaner to certain CPU cores and write its log to a file.

### 1. Choose the sizes

The total is the number of instances times the stage, plus the shared part. Ours: 3 × 16 GB + 52 GB = 100 GB.

- **Stage:** It has to hold all conversations that one instance answers in turn. If it is too small, follow-up questions get slower (see below).
- **Shared part:** The larger it is, the further back it reaches. Our 52 GB reach back about an hour, and about 20 minutes when it is busy.
- **Room for everything else:** We only create the drive when at least 40 GB of memory are free on top of its size.

How much space a conversation needs depends on the model. Start with the sizes above, send one long prompt and see how much the store grows: `sudo du -sh /run/vllm-kv-store`. With our model, 128,000 tokens take 1.9 GB, so about eight such conversations fit into a stage of 16 GB.

### 2. Create the RAM drive

```bash
sudo mkdir -p /run/vllm-kv-store
sudo mount -t tmpfs -o size=52g,mode=0700,noexec,nosuid,nodev,noswap,strictatime,mpol=interleave vllm-kv-store /run/vllm-kv-store
```

- `strictatime` records every read. The cleaner needs this to know what is still in use.
- `noswap` keeps the store from being swapped out to disk. This option needs Linux 6.4.
- `mode=0700` lets only root look inside, because the files contain the state of conversations. The vLLM container therefore has to run as root, which is the default of the official image.
- `mpol=interleave` spreads the store over the memory of both CPUs. Leave it out if the server has only one.

Check with `findmnt /run/vllm-kv-store` that the drive is really there. Without it, vLLM would fill up `/run`, and the cleaner deletes nothing in an ordinary folder.

### 3. Start the cleaner

```bash
sudo install -D -m 644 kv_store_cleaner.py /opt/vllm-kv-store/kv_store_cleaner.py
sudo systemd-run --unit=vllm-kv-store-cleaner \
  -p Restart=always -p RestartSec=2 -p StartLimitIntervalSec=0 -p Nice=5 \
  -p PrivateNetwork=yes -p NoNewPrivileges=yes -p MemoryMax=1G \
  /usr/bin/python3 -I /opt/vllm-kv-store/kv_store_cleaner.py --dir /run/vllm-kv-store
```

When the store is more than 93 % full, the cleaner makes room down to 88 %. When the server has less than 16 GB of memory left, it frees memory until there are 20 GB again. `journalctl -u vllm-kv-store-cleaner` shows what it did.

It looks every 2 seconds. The free 7 % (3.6 GB of 52 GB) must hold everything the instances write in that time. With a smaller store or much faster GPUs, choose a lower `--high` or a shorter `--interval`.

Give the cleaner a drive of its own, never `/dev/shm` or `/run`. When it makes room, it deletes `.bin` and `.tmp` files there, no matter who they belong to.

The drive and the cleaner are gone after a reboot. Repeat steps 2 and 3 before you start vLLM.

### 4. Start every instance with the store

Add this to `docker run`:

```bash
  --shm-size 32g \
  --mount type=bind,source=/run/vllm-kv-store,target=/kv-store \
  -e VLLM_KV_CACHE_LAYOUT=LBNHC \
```

And this to the vLLM options:

```bash
  --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --kv-transfer-config '{
    "kv_connector": "OffloadingConnector",
    "kv_role": "kv_both",
    "kv_load_failure_policy": "recompute",
    "kv_connector_extra_config": {
      "spec_name": "TieringOffloadingSpec",
      "cpu_bytes_to_use": 17179869184,
      "secondary_tiers": [{"type": "fs", "root_dir": "/kv-store/my-model-8bit-v1"}]
    }
  }'
```

- `cpu_bytes_to_use` is the size of the stage in bytes, here 16 GiB.
- `--shm-size` must be larger than the stage. vLLM keeps the stage in `/dev/shm`, and Docker allows only 64 MB there unless you say otherwise. If vLLM stops with an error about `/dev/shm`, this is the reason.
- `kv_load_failure_policy` must be `recompute`. If a file is missing, vLLM then reads that part again. The default, `fail`, lets the whole request fail.
- `root_dir` needs its own folder for each version of the weights. vLLM does not look at the weights themselves. If they are always mounted as `/model`, it cannot tell two versions of a model apart.
- `VLLM_KV_CACHE_LAYOUT` is optional. The connector otherwise arranges the GPU memory differently (`LBHNC`). We kept the layout we had measured before and did not compare the two.
- Use `--mount`, not `-v`. If the folder is missing, `--mount` stops with an error, while `-v` creates an ordinary folder that then fills up `/run`.

### 5. Check that it works

Send a long prompt to one instance and then the same prompt to another. In the second answer, `usage.prompt_tokens_details.cached_tokens` should be almost as high as the prompt length. The counter `vllm:external_prefix_cache_hits_total` under `/metrics` shows how many tokens came from the store.

## What to watch out for

- **A stage that is too small slows down follow-up questions.** With every question, vLLM offers the whole conversation to the store again. Whatever is no longer in the stage is copied from the GPU once more, even if its file exists, and the first token waits for that. When six conversations of 128,000 tokens took turns, the first token came 321 ms later with a stage of 8 GB, but only 33 ms later with 16 GB.
- **The stage is taken for good.** It stays reserved as long as the instance runs. The cleaner can only give back the shared part.
- **Do not mix versions.** Empty the store or use a new `root_dir` when you change the vLLM build or the KV settings. The folder name does not record everything: release v0.36.0, for example, leaves out the memory layout.
- **Older vLLM versions** only share files if `PYTHONHASHSEED` has the same value on every instance. The guide for v0.28 still asks for it.
- **Share only among people who trust each other.** The response time can reveal that somebody has sent the same text before. Whoever can write to the store can also change answers, because vLLM only checks the length of a file and not its content.
- **Models with image input** also accept precomputed image embeddings from outside as soon as this connector is configured (`enable_mm_embeds`). vLLM's documentation recommends that only for trusted users, because a wrong shape can crash the engine.
- **"block I/O failed" in the vLLM log** is usually harmless. A file was already gone or the drive was full for a moment. vLLM then reads the text again.

## How we tested it

We fixed the rules and limits before we measured.

- **Found again:** All 21 long prompts came from the store to at least 99.4 %, and a conversation over five rounds up to the end of its last question.
- **No wrong hits:** In prompts with one changed number in the middle, the model never gave the old number.
- **Damage:** We truncated files, deleted files, filled the drive completely and let the cleaner delete files while they were being loaded. Every answer was still correct.
- **Endless thinking:** At temperature 0, the model sometimes did not stop thinking: in 4 of 20 prompts with the store and in 3 of 20 without it. None of these 40 answers used data from the store.
- **First attempt failed:** With a stage of 8 GB, the test with six conversations missed our limit. All results with the store shown here are from the second run with 16 GB, except where 8 GB is mentioned.

The model was Muse Glimmer 1.5 30B with our own 8-bit weights, a small draft model and FlashInfer attention in 13 of the 52 layers, one GPU with 64 GB per instance, on a server with two CPUs and 256 GB of RAM. The image was `vllm/vllm-openai:nightly-22b45754ab824e0c46dd482731087a3fb8adef4f`. Your numbers will differ.

**Not run in exactly this form:** On our server, the same setup runs under our own names and paths. The cleaner here is that program with only names and messages translated. We have not run this version with vLLM from start to finish.

**Not tested:** other models, other vLLM versions, several GPUs per instance, several servers, and an SSD instead of RAM. vLLM also has a disk store with a size limit (`SimpleCPUOffloadConnector`). We did not use it because it belongs to a single process and does not survive a restart.

## Removing it

Restart the instances without the options from step 4, then:

```bash
sudo systemctl stop vllm-kv-store-cleaner
sudo umount /run/vllm-kv-store
sudo rmdir /run/vllm-kv-store
sudo rm -r /opt/vllm-kv-store
```

## Files

| File | Purpose |
|---|---|
| `kv_store_cleaner.py` | keeps the store from filling up, standard library only |
| `test_kv_store_cleaner.py` | tests for it, need neither vLLM nor a GPU nor root |

License: [Apache 2.0](LICENSE)
