| Arm | Selection | Setting |
|-----------|---------------------------------------------|------------------------------------------------------|
| Adaptive | lowest mean DMR over the four tuning scenarios | B = 1000 µs, α = 0.02, η = 4 |
| Best fixed K | lowest DMR per scenario; K(M) on held-out | K = 1024 / 2048 / 512 / 128 (tuning scenarios); 1024 / 512 (held out) |
| Global fixed K | lowest mean DMR over the four tuning scenarios | K = 128 |
| Slack-only | lowest mean DMR over the four tuning scenarios | B = 1000 µs, α = 0.02, η = 0 |
| Backlog-only | lowest mean DMR over the four tuning scenarios | B = 1000 µs, α = ∞, η = 4 |
| Risk-gap | lowest mean DMR over the four tuning scenarios | g = ∞, K_hi = 512 |
| Util.-target K | not tuned: predicted utilization target 10%, floor K = 32 | K = 1024 / 1024 / 32 / 32 (tuning scenarios); 1024 / 32 (held out) |
| K32 | default (Risk-cache) | K = 32 |
