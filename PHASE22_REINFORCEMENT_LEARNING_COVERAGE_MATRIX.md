# Phase 22 — Reinforcement Learning Coverage Matrix

Updated: 2027-01-02

## Status and scope

Phase 22 is **PARTIAL**: the local tabular implementation and regression criteria pass, while requested browser interaction and theme verification remain pending because the browser host is unavailable. It adds five selectable NumPy-backed tabular control agents to MLBench's existing value-based GridWorld workflow. The project `.venv` live discovery reports **139 identities: 114 available selectable algorithms, one hidden compatibility alias, 24 unavailable optional implementations, and zero diagnostics**. This phase adds no dependency and preserves the existing `/api/reinforcement` contract and algorithm IDs.

The execution adapter remains deliberately bounded to value-based agents and MLBench's deterministic discrete GridWorld. It does not accept user-supplied environment code. GridWorld implements `reset(seed) -> (observation, info)` and the five-value `step` protocol, but its observation and action spaces are integer counts/specifications, not `gymnasium.spaces` objects; it is not presented as a native Gymnasium environment.

## Algorithm and update coverage

| Agent | Update and semantics | Key parameters / provenance | Cost and restrictions |
|---|---|---|---|
| Q-learning (existing) | One-step off-policy target `r + γ maxₐ Q(s',a)`; true termination suppresses bootstrap | NumPy custom agent; common learning rate, discount and exploration controls | O(|S||A|) table; tabular discrete states/actions |
| SARSA (existing) | One-step on-policy target `r + γ Q(s',a')`; the selected next action is used | NumPy custom agent; supports next-action lifecycle | O(|S||A|); policy and action selection must remain aligned |
| Expected SARSA | One-step expected behavior-policy value `r + γ Σₐ π(a|s')Q(s',a)` | NumPy custom agent; epsilon-greedy or softmax probability distribution | O(|S||A|); target expectation is over configured behavior policy |
| Double Q-learning | Randomly updates one table; selects the maximizing action in that table and evaluates it in the other | NumPy custom agent; two Q tables | O(2|S||A|); reduces maximization bias, does not guarantee unbiased estimates |
| Monte Carlo Control | Full-episode return updates, with first-visit or every-visit state-action handling | `visit_mode=first_visit|every_visit`; NumPy custom agent | O(|S||A|) table plus episode buffer O(T); update waits for an episode boundary |
| n-step SARSA | On-policy n-step reward sum plus the selected action-value bootstrap when available | Integer `n_step`; NumPy custom agent | O(|S||A| + n) working memory; terminal targets do not bootstrap, truncated targets do |
| Dyna-Q | Observed one-step Q update plus sampled planning updates from an empirical `(state, action) -> (reward, next_state, terminated)` model | Integer `planning_steps` in [0,20]; NumPy custom agent | O(|S||A| + observed state-action pairs); planning is included in preflight work units |

All registered RL algorithms retain custom implementation provenance rather than claiming a third-party native estimator. Parameter schemas flow through the shared catalog and validator. The UI and generated Python code carry the selected agent parameters. Q-table inspection reads the retained trained table.

## Exploration, episode boundaries, evaluation

| Behavior | Implemented contract | Boundary / limitation |
|---|---|---|
| Epsilon-greedy | Configurable epsilon; optional per-episode decay down to `epsilon_min` | `epsilon_min` cannot exceed initial epsilon; decay is applied at episode start |
| Softmax | Numerically stabilized Boltzmann probabilities using positive temperature | Not exposed as a UCB/bandit guarantee; policy-specific parameters are conditional |
| Ties | `first` or seeded `random` tie breaking | Greedy evaluation chooses the first maximum deterministically and does not mutate training exploration state |
| Termination | `terminated=True` suppresses value bootstrap | Applies to Q-learning, Expected SARSA, Double Q and Dyna planning targets |
| Time limit | `truncated=True` preserves bootstrap from the final observed state/action value | Training and evaluation report terminated and truncated episode counts separately |
| Training/evaluation | Separate episode runs; evaluation is greedy when supported and performs no policy/table updates | Evaluation consumes environment-step budget but not Dyna planning-update budget |
| Seed | Request seed initializes environment and agent paths with deterministic per-run offsets | Reproducibility is local to current implementation/version and fixed configuration |

UCB1 is documented as educational-only because a per-state action-selection bonus in this changing MDP is not the stationary single-bandit setting behind UCB1's standard guarantee. N-step Q-learning was not registered: a naive off-policy multi-step target would need an explicit correction or a separately named backup algorithm. These distinctions are reflected in the Knowledge Center.

## Resource controls and observed execution

`core.reinforcement.MAX_TOTAL_RL_STEPS` remains **5,000,000 per request**. Preflight accounting is:

`configured agents × (training episodes + evaluation episodes) × max steps` environment-step upper bound, plus `training episodes × max steps × Dyna-Q planning_steps` planning-update upper bound for each Dyna-Q configuration.

The combined work bound is rejected before algorithm import if it exceeds the cap. Planning steps are schema-limited to 20. Results expose estimated environment steps, planning updates and total work units, plus actual training/evaluation environment steps, episode boundary counts and actual planning-update count.

The focused integration fixture ran seven configurations (Q-learning, SARSA and all five additions), 3 training and 2 evaluation episodes each with a 4-step limit. Preflight estimates were **140 environment steps + 60 Dyna-Q planning updates = 200 work units**. Actual totals were 21 training episodes / 84 environment steps and 14 evaluation episodes / 56 environment steps; all 35 episodes truncated at the configured limit in this fixture. Dyna-Q used 60 planning updates. A separate Dyna-Q HTTP smoke test used **one in-process Flask client POST**, with 2 training + 1 evaluation episodes, a 3-step limit and 2 planning updates per training transition: estimated 9 environment steps + 12 planning updates = 21 work units. These are test-fixture counts, not performance benchmarks.

## Optional backend and library assessment

| Candidate | Evidence and fit | Disposition |
|---|---|---|
| Gymnasium | MIT package; binary-only dependency resolution succeeded for Windows CPython 3.14 and Linux x86_64 CPython 3.14. GridWorld is not a native Gymnasium env/space implementation, and there is no backend that consumes Gymnasium environments. | Not added; protocol resemblance alone provides no executable integration. See [Gymnasium](https://pypi.org/project/gymnasium/) and [time-limit semantics](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/). |
| Stable-Baselines3 | MIT; binary-only resolution for SB3 2.9.2 and PyTorch succeeded on Windows CPython 3.14 and Linux x86_64 CPython 3.14. Provides neural DQN/A2C/PPO and continuous-control methods. No SB3 runtime was installed or executed. | Deferred: significant optional PyTorch CPU/memory footprint, no neural training-work or replay-buffer budget, and no native Gymnasium environment/space contract. SAC/TD3 continuous Box actions do not fit this GridWorld. See [package metadata](https://pypi.org/project/stable-baselines3/2.9.2/) and [algorithm support](https://stable-baselines3.readthedocs.io/en/master/guide/algos.html). |
| SB3-Contrib | MIT package; binary-only resolution for 2.9.2 succeeded with compatible SB3/PyTorch dependency resolution on both platforms. Runtime not installed or exercised. | Deferred with SB3: adds no value-based tabular integration under the current environment and resource contract. See [package metadata](https://pypi.org/project/sb3-contrib/2.9.2/). |
| CleanRL | Single-file research implementations, not a modular estimator adapter; checked project Python range was `<3.11`, incompatible with this local CPython 3.14 runtime. | Deferred: Python/API mismatch, PyTorch footprint, and no matching current environment contract. See [repository](https://github.com/vwxyzjn/cleanrl) and [project metadata](https://github.com/vwxyzjn/cleanrl/blob/master/pyproject.toml). |

All package checks above were dependency-resolution dry runs using binary wheels only; they establish resolver/platform availability, not installation, execution, or deployment support. No optional package was installed by this phase. Core requirements were not changed.

## Knowledge Center and verification

Five article identities were added for the five executable agents; existing article identities and educational text were retained. Runtime support, availability, parameters and provenance are projected from registry discovery into Encyclopedia, Tree, Graph, Search, Library Directory and article views. UCB1 and n-step Q remain educational-only. No duplicate article was introduced.

Focused regression tests cover registry identities/diagnostics, terminal and truncation bootstrap, Expected SARSA expectation, Double Q table selection, Monte Carlo visit semantics, n-step SARSA targets, Dyna model/planning updates, exploration parameter validation and stability, GridWorld's discrete contract, aggregate resource rejection before import, seven-agent evaluation accounting, and one Flask HTTP request.

Recorded verification:

- Phase22 RL: **12/12**; four-paradigm regression: **15/15**; algorithm execution: **28/28**.
- Knowledge Center, Python code generation (including executable Dyna-Q output and RL notebook configuration), and resources Node suites: **76/76**.
- Resource guard and final stabilization suites: **8/8**, **5/5**, **12/12**. Model management and inspection: **11/11** and **27/27**.
- Registry, metadata, and Phase18–20 compatibility suites: **2/2**, **6/6**, **19/19**, **3/3**, **3/3**, plus Phase18 **1 pass / 4 optional-runtime skips**, Phase19 **2 pass / 10 skips**, Phase20 anomaly **2 pass / 5 skips**, and Phase20 dimensionality **2 pass / 4 skips**. Optional skips reflect packages absent in the core environment; these are not runtime claims.
- `git diff --check` passed. Generated tracked `.pyc` changes were restored after test execution.

Local Windows CPython 3.14 and Node behavior are in scope. CUA reported that the browser access host and native app pipe were unavailable, so browser UI/theme/dashboard interaction verification could not be run. Linux runtime and production deployment are not claimed.

## References

- Sutton and Barto, *Reinforcement Learning: An Introduction*, [2nd edition site](https://incompleteideas.net/book/the-book-2nd.html).
- Hasselt, [Double Q-learning](https://doi.org/10.1609/aaai.v24i1.7561).
- Sutton, [Dyna, an integrated architecture for learning, planning, and reacting](https://doi.org/10.1016/0004-3702(90)90025-U).
- Auer, Cesa-Bianchi and Fischer, [Finite-time Analysis of the Multiarmed Bandit Problem](https://doi.org/10.1023/A:1013689704352).
