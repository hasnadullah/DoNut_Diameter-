# Project Architecture - Parallel Donut CV Pipeline

This document details the system design, concurrency model, and synchronization
architecture of the Computer Vision Pipeline.

## Concurrency Model: Threading (not multiprocessing)

This pipeline uses Python's `threading` module (`Thread` + `ThreadPoolExecutor`),
not `multiprocessing`.

### Why threading works here despite the GIL

CPython's Global Interpreter Lock (GIL) prevents multiple threads from executing
**Python bytecode** simultaneously. This normally makes threading useless for
CPU-bound pure-Python work.

However, this pipeline's hot path is almost entirely **OpenCV and NumPy C++
operations** (`cv2.inRange`, `cv2.morphologyEx`, `cv2.findContours`,
`cv2.distanceTransform`, `cv2.watershed`, NumPy array math). These libraries
release the GIL internally while executing their C++ implementation, so multiple
threads *can* run this work truly in parallel across CPU cores -- the GIL is only
held for the comparatively small amount of pure-Python glue code around each call
(queue puts/gets, dict construction, id generation).

This is why threading was chosen over multiprocessing:
- No IPC/pickling overhead for passing image and mask arrays between stages
  (multiprocessing would require serializing NumPy arrays across process
  boundaries, which is expensive for full-resolution images).
- No process-spawn cost per run.
- Genuine parallelism is still achieved because the actual CPU-heavy work
  happens inside OpenCV's C++ layer, outside the GIL's reach.

**This is not a theoretical claim** -- it's verified empirically: the benchmark
(see BENCHMARK_REPORT.md) shows real, scaling speedup (1.43x at (1,1) workers up
to 2.33x at (8,4) workers) as worker counts increase, which would not happen if
the GIL were serializing the actual work.

---

## Architecture Diagram (Producer-Consumer)

```mermaid
graph TD
    A[Main Process] -->|Submits image paths| B[(Task Queue - queue.Queue)]

    subgraph "Stage A - Mask Refinement (ThreadPoolExecutor producers)"
        B --> W_A1[Stage A Thread 1]
        B --> W_A2[Stage A Thread 2]
        B --> W_A3[Stage A Thread N]
    end

    W_A1 -->|"(path, image, mask, refined)"| C[(Shared Queue)]
    W_A2 -->|"(path, image, mask, refined)"| C
    W_A3 -->|"(path, image, mask, refined)"| C

    subgraph "Stage B - Measurement (consumer threads)"
        C --> W_B1[Stage B Thread 1]
        C --> W_B2[Stage B Thread M]
    end

    W_B1 -->|Appends to shared list| D[results list]
    W_B2 -->|Appends to shared list| D

    W_A1 -.->|log start/end| L[TimelineLogger]
    W_B1 -.->|log start/end| L

    D --> E[Sorted results_parallel.csv]
    L --> F[timeline_log.jsonl]
```

### Simplified data flow
Input Images + Rough Masks
|
v
[ThreadPoolExecutor: Stage A producers]
generate_mask() -> refine()
|
v
Shared queue.Queue()
|
v
[Consumer Threads: Stage B]
extract_donuts() -> measure_donut()   <-- starts as soon as ANY
|                                    image's mask is refined,
v                                    while other images are
Thread-safe results list                     still being refined
|
v
Sorted, consolidated CSV + overlays
---

## Queue and Shared-State Structures

### 1. Task submission (Main thread -> Stage A workers)
`ThreadPoolExecutor.submit(producer, path, queue, worker_id)` per image.
No explicit task queue object -- the executor's internal work queue plays
this role.

### 2. Shared Queue (Stage A producers -> Stage B consumers)
A single `queue.Queue()` instance. Holds one entry per **fully processed
image** (mask generation + refinement done for that image); Stage B then
extracts individual donuts from it. Measurement work therefore starts on
image *i* while Stage A is still refining image *i+1, i+2, ...* -- this is
the overlap the benchmark's Gantt chart demonstrates.

- **Queue element**: `(path: Path, image: np.ndarray, mask: np.ndarray, refined: np.ndarray)`
- **Sentinel**: `None`, one per Stage-B worker, pushed after all Stage-A work is submitted and `queue.join()` confirms every item has been consumed.

### 3. Results list (Stage B consumers -> Main thread)
A plain Python `list`, appended to directly by consumer threads via
`results.extend(local)`. Safe here because `list.extend` executes under a
single GIL-held bytecode sequence, and results are only read *after* all
consumer threads have been joined -- there is no concurrent read/write.

### 4. Timeline log (all workers -> `TimelineLogger`)
A `Lock`-protected in-memory list (`TimelineLogger.log()`), flushed to
`timeline_log.jsonl` after the run completes.
- **Entry fields**: `stage` ("Stage_A"/"Stage_B"), `item_id`, `worker_id`, `start_ts`, `end_ts`

---

## Shutdown Flow

1. Stage B consumer threads are started first, blocking on `queue.get()`.
2. Stage A producers run inside a `ThreadPoolExecutor` context manager; each
   pushes its `(path, image, mask, refined)` tuple onto the shared queue as
   it finishes, and calls `TimelineLogger.log()` for Stage A.
3. `q.join()` blocks the main thread until every enqueued item has had
   `task_done()` called on it by a consumer -- **including on exception**
   (wrapped in `try/finally`), so a single bad image can't cause a
   permanent hang.
4. Once `q.join()` returns, one `None` sentinel per Stage-B worker is
   pushed; each consumer exits its loop on receiving `None`.
5. All consumer threads are joined.
6. Results are sorted deterministically by `(image_name, donut_id)` and
   written to CSV; the timeline log is flushed to disk.

## Error Handling

Both `producer()` and `consumer()` wrap their per-item work in `try/except`.
A failure in Stage A pushes a placeholder rather than crashing the thread
pool; a failure in Stage B is logged and the loop continues -- critically,
`task_done()` is called in a `finally` block so an exception never leaves
`queue.join()` waiting forever for an item that will never complete.