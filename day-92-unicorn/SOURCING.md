# Sourcing (what was read, and what was not)

**Paper:** "UniCORN: Unified Vision-Centric 4D Occupancy Forecasting and ReasoNing for Autonomous Driving",
Yuxiang Yang, Jiaru Zhong, Huaiyuan Xu, Junliang Chen, Yi Wang, Lap-Pui Chau (The Hong Kong Polytechnic University,
per the project page), arXiv 2612.05416, cs.CV (cross-list cs.AI), dated 3 Dec 2026 (mirror metadata). Comments
field: 25 pages, 12 figures. The project page lists the venue as AAAI 2027.

| source | status | used for |
|---|---|---|
| arxiv.org abs / html / pdf | **rate-limited** (403 / RATE_LIMIT_EXCEEDED, 4 attempts) | nothing |
| arcxiv.org/abs/2612.05416 (mirror of arXiv metadata) | read | title, authors, date, category, abstract (paraphrased) |
| metarobo.github.io/UniCORN (authors' project page) | read in full | architecture description, DriveReason-4D statistics, all four result tables |
| modelscope.cn/papers/2612.05416 | read (metadata only) | confirms the one-line summary |
| github.com/metarobo/UniCORN | cloned: empty repository | nothing (no code released yet) |

**Numbers quoted from the paper** all come from the authors' project page (Tables A-D in README.md), not from
the PDF. Two differences the page states in text (67.16 vs DriveLM +25.67; +8.42 over QA-only; +0.31 over Occ.-only)
were checked against its tables.

**Not available to me** (would need the PDF): the vision backbone and LLM backbone names, voxel resolution, history
length, the exact formulation of the semantic-guided interaction (query / key / value sources, how k is chosen),
loss functions, the content of each of the three training stages, latency / FPS, the limitations section, and which
occupancy table is nuScenes vs OpenOccupancy. The toy's choices for all of these are mine and are labelled as such.

**Aggregator sites** (aipapers.ai, arxivlens, pulseaugur, syncai) were not used for any number.
