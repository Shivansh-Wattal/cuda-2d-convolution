# Optimizing 2D Convolution on the GPU with CUDA

A 2D convolution written in CUDA and made about **12 times faster** in three steps. Each step moves the data closer to where it is used: first by reading global memory in the right order, then by using on-chip memory, and finally by reusing values in registers.

All versions are in [`conv_kernels.cu`](conv_kernels.cu).

```mermaid
flowchart LR
    B["<b>Baseline</b><br/>82.39 ms"] --> V1["<b>Variant 1</b><br/>read memory in order<br/>24.58 ms"] --> V2["<b>Variant 2</b><br/>shared and<br/>constant memory<br/>13.96 ms"] --> V3["<b>Variant 3</b><br/>4 pixels per thread<br/>6.85 ms"]

    classDef red fill:#F9D0C4,stroke:#B5543A,color:#1F1F1F
    classDef blue fill:#DCE9F9,stroke:#2A78D6,color:#1F1F1F
    classDef green fill:#C9EBD0,stroke:#2E7D43,color:#1F1F1F
    class B red
    class V1,V2 blue
    class V3 green
```

## The problem

Convolution computes every output pixel from a square of input pixels around it. Each input pixel is multiplied by a weight from the *kernel*, and the results are added up. With an 11×11 kernel, that is 121 multiplications per output pixel. Pixels outside the image count as zero.

The arithmetic is simple. The hard part is **getting the data to the threads**: neighbouring output pixels need almost the same input pixels, so a simple program reads the same values from slow memory again and again.

Two facts about the GPU explain all the optimizations:

- **Threads run in groups of 32, called warps.** When a warp reads addresses that are next to each other, the hardware combines them into a few large requests. This is called *coalescing*.
- **Memory closer to the threads is faster.**

```mermaid
flowchart LR
    G["<b>Global memory</b><br/>large, off-chip, slow<br/>used by the baseline and variant 1"] --> S["<b>Shared and<br/>constant memory</b><br/>small, on-chip, fast<br/>added in variant 2"] --> R["<b>Registers</b><br/>private to a thread, fastest<br/>reused in variant 3"]

    classDef red fill:#F9D0C4,stroke:#B5543A,color:#1F1F1F
    classDef blue fill:#DCE9F9,stroke:#2A78D6,color:#1F1F1F
    classDef green fill:#C9EBD0,stroke:#2E7D43,color:#1F1F1F
    class G red
    class S blue
    class R green
```

## Baseline

Every thread computes one output pixel and reads everything from global memory. The problem is which thread gets which pixel:

```c
int row = blockIdx.y * blockDim.y + threadIdx.x;
int col = blockIdx.x * blockDim.x + threadIdx.y;
```

Consecutive threads work on consecutive **rows**. Images are stored row by row, so these pixels are a whole image width apart in memory. With blocks of 16×16 threads, one warp covers two columns of 16 pixels, and its reads cannot be combined.

```mermaid
block-beta
    columns 5
    h["Memory"] h0["Column 0"] h1["Column 1"] h2["Column 2"] h3["..."]
    r0["Row 0"] a0["Thread 0"] a1["Thread 16"] a2[" "] a3[" "]
    r1["Row 1"] b0["Thread 1"] b1["Thread 17"] b2[" "] b3[" "]
    r2["Row 2"] c0["Thread 2"] c1["Thread 18"] c2[" "] c3[" "]
    r3["..."] d0["..."] d1["..."] d2[" "] d3[" "]

    classDef head fill:#F2F2F0,stroke:#A3A39E,color:#1F1F1F
    classDef red fill:#F9D0C4,stroke:#B5543A,color:#1F1F1F
    class h,h0,h1,h2,h3,r0,r1,r2,r3,a2,a3,b2,b3,c2,c3,d2,d3 head
    class a0,a1,b0,b1,c0,c1,d0,d1 red
```

## Variant 1: read global memory in order

The mapping is swapped, so that consecutive threads work on consecutive **columns** of the same row:

```c
int row = blockIdx.y * blockDim.y + threadIdx.y;
int col = blockIdx.x * blockDim.x + threadIdx.x;
```

The block becomes 32×2 threads, so each warp covers exactly one row of 32 neighbouring pixels.

```mermaid
block-beta
    columns 6
    h["Memory"] h0["Column 0"] h1["Column 1"] h2["Column 2"] h3["..."] h4["Column 31"]
    r0["Row 0"] a0["Thread 0"] a1["Thread 1"] a2["Thread 2"] a3["..."] a4["Thread 31"]
    r1["Row 1"] b0["Thread 32"] b1["Thread 33"] b2["Thread 34"] b3["..."] b4["Thread 63"]

    classDef head fill:#F2F2F0,stroke:#A3A39E,color:#1F1F1F
    classDef green fill:#C9EBD0,stroke:#2E7D43,color:#1F1F1F
    classDef blue fill:#DCE9F9,stroke:#2A78D6,color:#1F1F1F
    class h,h0,h1,h2,h3,h4,r0,r1 head
    class a0,a1,a2,a3,a4 green
    class b0,b1,b2,b3,b4 blue
```

Each warp now reads neighbouring addresses, which the hardware combines. Much less of every memory request is wasted:

| | Baseline | Variant 1 |
|---|---|---|
| Useful part of each 32-byte sector | 6.9 bytes | 22.5 bytes |
| Global load efficiency | 21.56% | 70.31% |

## Variant 2: use on-chip memory

In variant 1, neighbouring threads still read mostly the same pixels from global memory, and every thread reads the same kernel weights. Variant 2 moves both on-chip:

- **Kernel weights go to constant memory.** They never change while the kernel runs, and all threads read the same ones.
- **Input pixels go to shared memory.** Each block copies the part of the image it needs once, and all its threads then read from that copy.

```mermaid
flowchart LR
    K["Kernel weights"] --> C["Constant memory"]
    I["Image in<br/>global memory"] -->|"each pixel once<br/>per block"| S["Shared memory<br/>tile of the image"]
    S --> W["Wait until the<br/>tile is complete"]
    W --> T["All threads of the<br/>block compute"]
    C --> T
    T --> O["Output in<br/>global memory"]

    classDef red fill:#F9D0C4,stroke:#B5543A,color:#1F1F1F
    classDef blue fill:#DCE9F9,stroke:#2A78D6,color:#1F1F1F
    classDef green fill:#C9EBD0,stroke:#2E7D43,color:#1F1F1F
    classDef grey fill:#F2F2F0,stroke:#A3A39E,color:#1F1F1F
    class I,O red
    class C,S blue
    class T green
    class K,W grey
```

### Loading the tile

A block needs its own pixels plus a border around them, because the kernel reaches beyond the edge. The tile therefore has `(block width + k − 1) × (block height + k − 1)` pixels for a k×k kernel.

All threads load it together. In each round, every thread copies one pixel, then jumps ahead by the size of the block. For a block of 8×4 threads and a 5×5 kernel, the tile has 12×8 pixels and is loaded in 4 rounds:

```mermaid
block-beta
    columns 12
    a["Round 1<br/>8×4 pixels"]:8 b["Round 2<br/>4×4 pixels"]:4
    c["Round 3<br/>8×4 pixels"]:8 d["Round 4<br/>4×4 pixels"]:4

    classDef green fill:#C9EBD0,stroke:#2E7D43,color:#1F1F1F
    classDef blue fill:#DCE9F9,stroke:#2A78D6,color:#1F1F1F
    classDef red fill:#F9D0C4,stroke:#B5543A,color:#1F1F1F
    classDef grey fill:#F2F2F0,stroke:#A3A39E,color:#1F1F1F
    class a green
    class b blue
    class c red
    class d grey
```

A `__syncthreads()` barrier follows, so that no thread starts computing before the tile is complete. The actual kernel uses blocks of 32×8 threads.

## Variant 3: reuse values in registers

Two neighbouring output pixels need almost the same input: only one column differs. So in variant 3, each thread computes **4 output pixels in a row** instead of one.

For one row of a 5×5 kernel, these are the input pixels that the 4 outputs need:

```mermaid
block-beta
    columns 9
    h["Input pixel"] h0["0"] h1["1"] h2["2"] h3["3"] h4["4"] h5["5"] h6["6"] h7["7"]
    o0["Output 0"] a["used"]:5 a1[" "]:3
    o1["Output 1"] b0[" "] b["used"]:5 b1[" "]:2
    o2["Output 2"] c0[" "]:2 c["used"]:5 c1[" "]
    o3["Output 3"] d0[" "]:3 d["used"]:5

    classDef head fill:#DCE9F9,stroke:#2A78D6,color:#1F1F1F
    classDef green fill:#C9EBD0,stroke:#2E7D43,color:#1F1F1F
    classDef grey fill:#F2F2F0,stroke:#A3A39E,color:#1F1F1F
    class h,h0,h1,h2,h3,h4,h5,h6,h7,o0,o1,o2,o3 head
    class a,b,c,d green
    class a1,b0,b1,c0,c1,d0 grey
```

Four separate threads would need 20 pixels. One thread computing all four needs only 8 different ones, so many values can stay in its registers and be used again. Each kernel weight is also loaded once for four pixels.

A block has 16×8 threads and covers 64×8 output pixels. Computing more than 4 pixels per thread was slower, because each thread then needs more resources and fewer threads fit on the GPU at the same time.

## Results

Measured with 16 images of 2048×2048 pixels and an 11×11 kernel:

```mermaid
xychart-beta
    title "Execution time in ms (lower is better)"
    x-axis ["Baseline", "Variant 1", "Variant 2", "Variant 3"]
    y-axis "ms" 0 --> 90
    bar [82.39, 24.58, 13.96, 6.85]
```

| | Baseline | Variant 1 | Variant 2 | Variant 3 |
|---|---|---|---|---|
| Execution time (ms) | 82.39 | 24.58 | 13.96 | **6.85** |
| Speedup over the baseline | 1× | 3.35× | 5.90× | **12.0×** |
| Throughput (MPix/s) | 814 | 2,730 | 4,807 | **9,792** |
| Instructions per cycle | 0.67 | 2.88 | 3.36 | **3.86** |
| Memory throughput (GB/s) | 3.98 | 16.95 | 30.65 | **63.24** |

- **The baseline was limited by memory.** Changing only the order in which threads read the image made it more than 3 times faster.
- **Instructions per cycle rise at every step**, because threads spend less time waiting for data.
- **Memory throughput also rises**, although each pixel is read less often. The same work finishes in much less time, so more useful data moves per second.

## Supported sizes

Variants 2 and 3 expect image sizes that divide evenly into blocks: the height must be a multiple of 8, and the width a multiple of 32 for variant 2 or 64 for variant 3. The tile must also fit into the 48 KB of shared memory that a block can use, which allows kernels up to 91×91 in variant 2 and 79×79 in variant 3.

## About the code

The baseline kernel and the function interfaces come from a GPU programming assignment of the Computer Architecture course at IISc, Bangalore. The kernels are called by the course's benchmark program, which is not included here.
