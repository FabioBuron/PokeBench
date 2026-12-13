# PokeBench — LLM & RL Benchmark for Pokémon Gen 1 Random Battles

**PokeBench** evaluates tactical decision-making under imperfect information in `gen1randombattle` on Pokémon Showdown across two standardized 50-game tiers: **`PokeBench v1`** (vs. `heuristic`, `1500.0 Elo`) and **`PokeBench v2`** (vs. **`PokeBench-Ref`**, `107k params · 442 KB`).

Under strict Fair Play parity (`gen1-bench-2.0`), **`PokeBench-Ref`** reaches **`1790.0 Elo`** (`3.0 ms/turn` on local CPU, **`$0.00`** API cost) and defeats the strongest evaluated LLMs **`90–94%`** of the time (`1528.6 Elo` for top LLM `nim-minimax-m3.1-flash`, the only LLM above `heuristic`).

---

## TL;DR

[![Watch the 38s PokeBench Demo (with audio)](docs/demo/pokebench_demo_poster.png)](https://github.com/FabioBuron/poke-showdown-harness/releases/download/v2.0.0/pokebench-demo-web.mp4)

**[▶ Watch / Download 38s Narrated Demo (1080p Web · 4.6 MB)](https://github.com/FabioBuron/poke-showdown-harness/releases/download/v2.0.0/pokebench-demo-web.mp4)** · [HQ Master (13.6 MB)](https://github.com/FabioBuron/poke-showdown-harness/releases/download/v2.0.0/pokebench-demo.mp4)

- **Fair Play LLMs (`gen1-bench-2.0`):** `5,880` battles (`170k+` turns) where LLMs see only public `/randbats` move pools, deterministic Gen 1 math, and a `2,904`-token cached prefix — zero hidden state.
- **Tiny NN vs. Frontier LLMs:** [`PokeBench-Ref`](models/PokeBench-Ref.pt) (`107k params · 442 KB`) reaches **`1790.0 Elo`**, beating the strongest evaluated LLMs **`90–94%`** of the time at **`$0.00`** API cost and **`~4,500x`** lower latency (`3.0 ms/turn`).
- **Play Live Out of the Box:** [`models/PokeBench-Ref.pt`](models/PokeBench-Ref.pt) is bundled in the repo — clone and run `scripts/play_live.py --agent PokeBench-Ref` directly on `play.pokemonshowdown.com`.

---

## Official PokeBench Leaderboard

Unified Bradley-Terry ranking (`gen1-bench-2.0`, anchor `heuristic = 1500.0`) consolidated without historical duplicates (`gen1-bench-1.0` archived in DuckDB). Full per-tier tables in **[`docs/llm_leaderboard.md`](docs/llm_leaderboard.md)** and standard commercial rates in **[`benchmarks/pricing.json`](benchmarks/pricing.json)**.

| Rank | Model | Thinking | Elo (`95% CI`) | `v1` WR (vs `heuristic`) | `v2` WR (vs `PokeBench-Ref`) | Latency ms/turn | Cache Hit | Est. API Cost / 100g |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **`PokeBench-Ref`** *(107k · 442 KB)* | `—` | **1790.0** `[1760.0, 1821.8]` | — | — | **3.0** | n/a | **$0.00** *(local CPU)* |
| 2 | `nim-minimax-m3.1-flash` | `enabled` | **1528.6** `[1456.1, 1596.9]` | **62.0%** (`31/50`) | **10.0%** (`5/50`) | 13,558.8 | 55.7% | **$1.32** |
| 3 | `heuristic` *(Anchor)* | `—` | **1500.0** `[1500.0, 1500.0]` | — | — | — | n/a | — |
| 4 | `zai-glm-4.5-flash` | `disabled` | **1465.4** `[1384.7, 1538.8]` | **50.0%** (`25/50`) | **8.0%** (`4/50`) | 9,901.7 | **61.6%** | **$1.59** |
| 5 | `nim-nemotron-3-ultra-550b` | `disabled` | **1444.5** `[1337.8, 1541.5]` | **42.0%** (`21/50`) | — | 11,804.1 | 0.3% | **$8.61** |
| 6 | `nim-laguna-xs-2.1` | `none` | **1401.1** `[1282.9, 1500.0]` | **36.0%** (`18/50`) | — | **2,718.4** | 59.0% | **$0.63** |
| 7 | `nim-nemotron-3.5-lightning-30b` | `disabled` | **1337.8** `[1216.2, 1430.3]` | **28.0%** (`14/50`) | — | 4,104.6 | 25.3% | **$0.86** |
| 8 | `nim-nemotron-3.5-super-120b` | `disabled` | **1334.8** `[1228.7, 1424.3]` | **28.0%** (`14/50`) | **6.0%** (`3/50`) | 9,129.0 | 0.1% | **$2.84** |
| 9 | `random` | `—` | **728.2** `[569.0, 827.1]` | — | — | — | n/a | — |

---

## Performance & Efficiency Charts

![PokeBench Official Elo Leaderboard](docs/charts/elo_leaderboard.png)
*Only `nim-minimax-m3.1-flash` (`thinking: enabled`) clears the heuristic anchor (`1500.0`), still `261` Elo behind `PokeBench-Ref`.*

![PokeBench Cost-Efficiency Frontier](docs/charts/efficiency_cost_elo.png)
*At standard commercial API pricing, `PokeBench-Ref` dominates the Pareto frontier (`$0.00` on local CPU vs. `$0.63–$8.61` per 100 games for LLMs).*

![PokeBench Tokens and Latency Breakdown](docs/charts/tokens_and_latency.png)
*Prompt caching cuts `55%–62%` of input traffic on supported providers, while `PokeBench-Ref` decides `~900–4,500x` faster via direct tensor inference.*

---

## Evaluate a Model on PokeBench (Quickstart)

1. **Start local Showdown and configure credentials in `.env`** (never commit `.env` to git):
   ```bash
   docker compose up -d
   # .env: NVIDIA_API_KEY=... / ZAI_API_KEY=... / OPENROUTER_API_KEY=... / ANTHROPIC_API_KEY=...
   ```
2. **Register your model in [`benchmarks/llm_suite.json`](benchmarks/llm_suite.json)** (and its rate card in [`benchmarks/pricing.json`](benchmarks/pricing.json) for cost normalization).
3. **Run the resumable evaluation and regenerate charts:**
   ```bash
   OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python scripts/run_llm_suite.py --only <your-model-id>
   uv run python scripts/generate_charts.py
   ```

---

## Play Live with `PokeBench-Ref` (`scripts/play_live.py`)

The trained calibration checkpoint [`models/PokeBench-Ref.pt`](models/PokeBench-Ref.pt) (`107k params · 442 KB`) is bundled directly in this repository so you can play immediately after cloning. Configure `SHOWDOWN_USERNAME` and `SHOWDOWN_PASSWORD` in `.env` to connect to the official `play.pokemonshowdown.com` server (use a residential IP or Tailscale Exit Node if running from a cloud host):

```bash
# Challenge mode (accept challenges from authorized users; --agent nn:models/PokeBench-Ref.pt also works)
uv run python scripts/play_live.py --agent PokeBench-Ref --mode challenge --allow-users YourUsername --games 0

# Official ladder mode (gen1randombattle)
uv run python scripts/play_live.py --agent PokeBench-Ref --mode ladder --games 5 --cooldown 8.0
```

---

## Fair Play & Documentation

- **Zero hidden-state leakage:** the LLM agent never accesses `opp_battle`, unrevealed sets, or future states.
- **Public `/randbats` tooltip:** legal move pool from `gen1_randbats_priors.json` minus revealed moves, plus Bayesian threat priors (`Sleep`, `Para`, `Explosion`, `Recovery`, `Freeze`).
- **Deterministic Gen 1 calculator (`gen1_physics.py`):** expected damage `%` HP, `OHKO`/`2HKO` flags, type multipliers, `BaseSpeed / 512` crit rate, and effective speeds (`0.25x` paralysis).
- **Clean tactical context:** 4-turn `recent_history`, explicit clause flags (`sleep_clause_active`, `freeze_clause_active`, `opp_must_recharge`), bench pivot matchups (`bench_is_safe_pivot`), and `reasoning -> action_id` ordering over a `2,904`-token cacheable prefix.

**References:** [`benchmarks/protocol.md`](benchmarks/protocol.md) · [`benchmarks/pricing.json`](benchmarks/pricing.json) · [`docs/llm_leaderboard.md`](docs/llm_leaderboard.md) · [RL calibration history (`v1 -> v5`)](docs/v5_ladder_results.md)

```bash
uv run python -m unittest discover -s tests -v
```
