# Device benchmark (CartPole-v1, DQN, 128x128 MLP, torch 2.11.0+cu128, CUDA 12.8)

## A. One training run

| device | torch threads | batch | env steps/s | updates/s | train time (s) | process CPU % | GPU util % | VRAM used (MB, device) | torch peak (MB) |
|---|---|---|---|---|---|---|---|---|---|
| cpu | 1 | 128 | 868 | 825 | 23.0 | 97 | 24 | 1,439 | – |
| cpu | 4 | 128 | 840 | 798 | 23.8 | 397 | 27 | 1,439 | – |
| cpu | 28 | 128 | 477 | 453 | 41.9 | 2,541 | 26 | 1,439 | – |
| cuda | 1 | 128 | 573 | 544 | 34.9 | 96 | 35 | 1,588 | 17.9 |
| cpu | 1 | 512 | 626 | 595 | 31.9 | 98 | 20 | 1,439 | – |
| cpu | 4 | 512 | 795 | 755 | 25.2 | 395 | 10 | 1,439 | – |
| cpu | 28 | 512 | 412 | 391 | 48.6 | 2,552 | 22 | 1,382 | – |
| cuda | 1 | 512 | 568 | 539 | 35.2 | 94 | 34 | 1,519 | 18.7 |

## B. N independent runs in parallel (aggregate throughput, batch 128)

| device | parallel runs | aggregate env steps/s | aggregate updates/s | per-run env steps/s | wall time (s) | system CPU % | GPU util % | VRAM used (MB) |
|---|---|---|---|---|---|---|---|---|
| cpu | 8 | 2,817 | 2,536 | 653 | 28.4 | 35 | 25 | 1,368 |
| cuda | 8 | 1,250 | 1,125 | 204 | 64.0 | 37 | 80 | 2,558 |
| cpu | 20 | 5,130 | 4,618 | 516 | 39.0 | 78 | 25 | 1,368 |
| cuda | 20 | 1,270 | 1,143 | 75 | 157.5 | 82 | 87 | 4,336 |
