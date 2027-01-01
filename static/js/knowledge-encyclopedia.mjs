// Educational-only records. They are not registry items and never enter execution.
import { supervisedEducationalArticles } from "./supervised-encyclopedia.mjs";
const family = (name, discipline, purpose, math, process, assumptions, complexity, strengths, limits, inputs, example, related, references, entries) => Object.freeze({
  name, discipline, purpose, math, process, assumptions, complexity, strengths, limits, inputs, example, related,
  references: Object.freeze(references), entries: Object.freeze(entries.map((entry) => Object.freeze(entry))),
});
const method = (name, kind = "method", description = "", options = {}) => ({
  name, kind, description, aliases: options.aliases || [], runtime_id: options.runtime_id || null,
  runtime_ids: options.runtime_ids || (options.runtime_id ? [options.runtime_id] : []),
  implementation: options.implementation || "Educational reference; no executable MLBench contract.",
  variants: options.variants || "Implementation-specific; see the linked reference. Not a separate algorithm unless the method definition changes.",
  objective: options.objective || "Not applicable as a separate objective; see the family definition.",
  cost: options.cost || "Depends on sample count, feature dimension, representation and implementation.",
  support_status: options.status || (options.runtime_id || options.runtime_ids?.length ? "supported" : ["concept", "framework", "procedure", "setting", "taxonomy", "problem family", "field", "risk concept", "privacy framework", "security protocol"].includes(kind) ? "not_applicable" : "unsupported"),
  library_availability: options.availability || (options.runtime_id || options.runtime_ids?.length ? "Current MLBench runtime implementation." : /not installed/i.test(options.implementation || "") ? "Not installed here." : /installed.*not registered|installed.*unregistered/i.test(options.implementation || "") ? "Library installed, not registered in MLBench." : "Not verified in this runtime."),
  references: options.references || [],
});
const F = (name, purpose, math, process, assumptions, complexity, strengths, limits, inputs, example, related, refs, entries) =>
  family(name, "Concepts and methods", purpose, math, process, assumptions, complexity, strengths, limits, inputs, example, related, refs, entries);
const S = (id, letter, title, summary, groups) => Object.freeze({ id, letter, title, summary, groups: Object.freeze(groups) });
const ref = (url) => [url];

const baseEncyclopediaSections = Object.freeze([
  S("foundations", "A", "Mathematical and Statistical Foundations", "Prerequisites for understanding objectives, uncertainty, generalization and computational limits.", [
    F("Linear algebra and decompositions", "Vectors and matrices represent features, parameters and transformations; matrix decompositions expose subspace and conditioning structure.", "SVD: X=UΣVᵀ. Rank counts nonzero singular values under a numerical tolerance; condition number describes sensitivity.", "Check shapes and scaling; inspect rank/conditioning; select a factorization whose assumptions fit the task.", "Finite-dimensional numeric representation; rank and conditioning depend on scaling and tolerance.", "Dense square factorization is typically cubic time and quadratic storage; sparse structure changes both.", "Makes projections and least squares precise.", "Ill-conditioning and dense conversion can amplify error and memory.", "Dense or supported sparse arrays.", "PCA uses leading singular directions of centered observations.", "PCA, least squares, optimization", ref("https://numpy.org/doc/stable/reference/routines.linalg.html"), [
      method("Vectors, matrices, norms", "concept", "Coordinate representations and magnitude/distance measures.", { aliases:["L1", "L2", "Frobenius"] }),
      method("Rank, null space, conditioning", "concept", "Independent directions and numerical sensitivity of a linear problem."),
      method("Eigenvalue decomposition", "method", "Diagonalizes eligible square matrices; symmetric matrices admit orthogonal eigenvectors."),
      method("Singular Value Decomposition", "method", "Factors a rectangular matrix into orthogonal singular directions and nonnegative singular values.", { aliases:["SVD"], variants:"Full, reduced, truncated, randomized." }),
      method("QR and Cholesky", "method", "QR supports least-squares solves; Cholesky factors symmetric positive-definite matrices.", { variants:"Pivoted QR and dense/sparse forms." }),
    ]),
    F("Numerical linear-system and root-finding methods", "Direct and iterative solvers approximate solutions to linear systems or scalar equations; each method has distinct assumptions and convergence behavior.", "Linear system Ax=b. Bisection maintains f(a)f(b)≤0; Newton updates xₖ₊₁=xₖ−f(xₖ)/f′(xₖ).", "Check solvability and conditioning; select direct factorization or iterative method; choose tolerances and iteration limits; verify residuals and convergence.", "Direct factorizations require compatible matrix structure; iterative convergence depends on spectrum/preconditioning; bracketing methods require a continuous sign-changing interval; Newton requires usable derivatives and initialization.", "Dense direct factorization is commonly O(n³) time/O(n²) storage; sparse/iterative cost depends on nonzeros, iterations and matrix-vector products.", "Makes solver choice and stopping behavior explicit.", "Ill-conditioning, poor initial values, violated assumptions and premature stopping can produce inaccurate or absent solutions.", "A, b or a scalar continuous function; method-specific structure and tolerances.", "A least-squares estimator may use a factorization internally, but MLBench does not expose every method as an independent choice.", "Least squares, kernel solves, optimization", ["https://docs.scipy.org/doc/scipy/reference/linalg.html", "https://docs.scipy.org/doc/scipy/reference/optimize.html"], [
      method("Gaussian Elimination", "numerical method", "Uses row operations and pivoting to reduce Ax=b to triangular form, then back-substitutes. Partial pivoting mitigates some numerical instability but does not cure ill-conditioning.", { variants:"No pivoting, partial pivoting, complete pivoting; pivot choice is a numerical implementation detail.", objective:"Find x satisfying Ax=b; inspect the residual ||Ax-b||.", cost:"Dense O(n³) arithmetic and O(n²) storage.", implementation:"Numerical linear-algebra libraries implement elimination through factorizations; MLBench does not expose a standalone solver selector.", status:"unsupported", references:["https://docs.scipy.org/doc/scipy/reference/linalg.html"] }),
      method("Gauss-Jordan Elimination", "numerical method", "Continues row reduction to reduced row-echelon form, transforming the right-hand side along with the coefficient matrix.", { variants:"Pivoted row reduction; numerical rank tolerance must be chosen.", objective:"Solve a linear system or compute an inverse-like representation; direct inversion is usually not preferred for solving Ax=b.", cost:"Dense O(n³) arithmetic and O(n²) storage.", implementation:"Available as a textbook procedure; no dedicated MLBench configuration option.", status:"unsupported", references:["https://docs.scipy.org/doc/scipy/reference/linalg.html"] }),
      method("LU Decomposition", "factorization", "Factors a square matrix as a product of lower and upper triangular factors, optionally with row permutations; triangular solves then recover x.", { variants:"Pivoted or unpivoted; sparse and dense implementations differ.", objective:"Solve Ax=b via factorization and triangular substitutions.", cost:"Dense factorization O(n³); repeated right-hand sides reuse factors.", implementation:"SciPy exposes LU factorization and solve routines; not a user-selectable MLBench estimator solver.", status:"unsupported", references:["https://docs.scipy.org/doc/scipy/reference/linalg.html"] }),
      method("Cholesky Decomposition", "factorization", "For symmetric positive-definite A, factors A=LLᵀ (or UᵀU) and solves through two triangular systems.", { variants:"Lower/upper factor; sparse and dense implementations.", objective:"Solve a positive-definite linear system with structure-specific factorization.", cost:"Dense O(n³) factorization and O(n²) storage; often about half the leading work of general LU.", implementation:"SciPy and NumPy provide routines; admissibility requires positive definiteness.", status:"unsupported", references:["https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.cho_factor.html"] }),
      method("Jacobi Iteration", "iterative method", "Splits A=D+L+U and iterates x⁽ᵏ⁺¹⁾=D⁻¹(b−(L+U)x⁽ᵏ⁾).", { variants:"Weighted Jacobi changes the relaxation factor.", objective:"Find a fixed point of the linear-system iteration; monitor residual and step norm.", cost:"Sparse O(nnz(A)) per iteration when implemented without explicit inverse.", implementation:"Educational method; not an exposed MLBench solver option.", status:"unsupported", references:["https://netlib.org/templates/templates.pdf"] }),
      method("Gauss-Seidel Iteration", "iterative method", "Updates coordinates using newly computed values in the same sweep; the iteration matrix differs from Jacobi.", { variants:"Forward, backward and symmetric sweeps.", objective:"Iteratively solve Ax=b; convergence is not guaranteed for arbitrary A.", cost:"Typically O(nnz(A)) work per sweep for sparse systems.", implementation:"Educational method; no MLBench solver selector.", status:"unsupported", references:["https://netlib.org/templates/templates.pdf"] }),
      method("Successive Over-Relaxation", "iterative method", "Applies a relaxation parameter ω to a Gauss-Seidel-style update; useful values and convergence depend on matrix structure.", { variants:"SOR and symmetric SOR; ω=1 recovers Gauss-Seidel.", objective:"Accelerate a compatible stationary iteration while controlling convergence.", cost:"Typically O(nnz(A)) work per sweep; iteration count is problem-dependent.", implementation:"Educational method; no MLBench solver selector.", status:"unsupported", references:["https://netlib.org/templates/templates.pdf"] }),
      method("Conjugate Gradient", "iterative method", "Builds conjugate search directions for symmetric positive-definite systems without forming a matrix inverse.", { variants:"Preconditioned CG; stopping by residual, tolerance and iteration ceiling.", objective:"Solve Ax=b for symmetric positive-definite A.", cost:"About O(nnz(A)) per iteration plus vector operations; convergence depends on conditioning and preconditioning.", implementation:"SciPy provides `cg`; not exposed as a general MLBench estimator solver option.", status:"unsupported", references:["https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.cg.html"] }),
      method("GMRES", "iterative method", "Builds a Krylov subspace and minimizes the residual over that subspace for a general nonsymmetric linear system.", { variants:"Restarted GMRES and left/right preconditioning.", objective:"Reduce ||b−Ax|| for a nonsymmetric system.", cost:"Matrix-vector products plus growing/restarted orthogonalization and basis storage.", implementation:"SciPy provides `gmres`; not an exposed MLBench estimator solver option.", status:"unsupported", references:["https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.gmres.html"] }),
      method("LSQR and LSMR", "iterative method", "Use bidiagonalization/Krylov processes to solve sparse least-squares or damped least-squares problems without forming AᵀA.", { variants:"LSQR and LSMR have related but distinct stopping and residual behavior.", objective:"Minimize ||Ax−b||, optionally with damping; compatible implementations support sparse/linear operators.", cost:"Per iteration dominated by products with A and Aᵀ; bounded working vectors avoid dense normal equations.", implementation:"SciPy provides both methods; MLBench does not expose them as estimator solver choices.", status:"unsupported", references:["https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.lsqr.html", "https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.lsmr.html"] }),
      method("Bisection", "root-finding method", "Repeatedly halves a continuous sign-changing interval; the midpoint error bound is half the final interval width.", { variants:"Bracketed scalar root finder; termination uses interval width, residual or iteration cap.", objective:"Find x with f(x)=0 inside a valid bracket.", cost:"O(k) function evaluations for k bisections; linear convergence.", implementation:"SciPy supplies a bracketing root solver; the MLBench browser demo uses a fixed bounded example only.", status:"unsupported", references:["https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.bisect.html"] }),
      method("False Position", "root-finding method", "Uses the secant through bracket endpoints to propose a root while preserving a sign-changing bracket.", { variants:"Regula falsi and modified endpoint-retention variants.", objective:"Find a scalar root while maintaining a bracket; endpoint stagnation can slow convergence.", cost:"One new function evaluation per iteration; convergence may be linear and problem-dependent.", implementation:"A classical numerical method; no MLBench estimator or Configure option.", status:"unsupported", references:["https://docs.scipy.org/doc/scipy/reference/optimize.html"] }),
      method("Fixed-Point Iteration", "root-finding method", "Rewrites a root problem as x=g(x) and iterates xₖ₊₁=g(xₖ); local contraction conditions support convergence.", { variants:"Scalar/vector fixed-point maps; damping can alter convergence.", objective:"Find a fixed point, equivalently a root of x−g(x)=0.", cost:"One map evaluation per iteration; rate depends on the local derivative/operator.", implementation:"General numerical procedure; no MLBench estimator selector.", status:"unsupported", references:["https://docs.scipy.org/doc/scipy/reference/optimize.html"] }),
      method("Newton-Raphson", "root-finding method", "Uses a local derivative or Jacobian to form a tangent-based update; convergence is often locally quadratic near a simple root with a good start.", { variants:"Damped and line-search Newton methods address globalization; derivative/Jacobian estimation is separate.", objective:"Solve f(x)=0; the update requires a nonzero derivative in the scalar case.", cost:"Derivative/Jacobian evaluation and linear solve per step; dimension-dependent.", implementation:"SciPy provides scalar and vector root methods; no generic MLBench root-finder option.", status:"unsupported", references:["https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.newton.html"] }),
      method("Secant Method", "root-finding method", "Approximates a derivative from two prior iterates and updates without analytic derivative input.", { variants:"Scalar secant; starting pair and safeguards affect behavior.", objective:"Find a scalar root using function values only.", cost:"One new function evaluation per iteration; superlinear local convergence under suitable conditions.", implementation:"SciPy provides `root_scalar` with a secant method; no MLBench estimator option.", status:"unsupported", references:["https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.root_scalar.html"] }),
    ]),
    F("Probability, inference and information", "Probability models uncertainty; statistics defines summaries and inference under a sampling model.", "Bayes: p(θ|D)∝p(D|θ)p(θ). Entropy: H(X)=−Σₓp(x)log p(x).", "Declare population, sampling process and estimand; distinguish observed summaries from inferred population properties.", "Distribution and dependence assumptions must be stated.", "Depends on dimension and inference method; exact discrete enumeration may be exponential.", "Clarifies priors, likelihood, uncertainty and information gain.", "A probability score is not automatically calibrated; assumptions can fail.", "Samples, random variables and likelihoods.", "Entropy can score a split; a confidence interval describes uncertainty for a defined estimand.", "Bayesian models, decision trees, metrics", ref("https://www.statlearning.com/"), [
      method("Probability distributions", "concept", "Probability laws specify support and distributional shape.", { aliases:["Bernoulli", "Binomial", "Categorical", "Normal", "Poisson", "Gamma", "Beta"] }),
      method("Descriptive and inferential statistics", "concept", "Observed summaries differ from population claims requiring a sampling model."),
      method("Bayesian inference", "method", "Combines likelihood and prior into a posterior; prediction may average over posterior uncertainty.", { variants:"Conjugate, sampling-based, variational and approximate." }),
      method("Entropy and mutual information", "concept", "Quantify uncertainty and dependence; mutual information does not imply causation."),
      method("Statistical learning theory", "concept", "Studies finite-sample generalization under hypothesis, loss and data assumptions."),
      method("Bias-variance and generalization", "concept", "The familiar squared-error decomposition requires assumptions and is not universal across metrics."),
    ]),
    F("Calculus, numerical methods and optimization", "Differentiation and numerical procedures solve objectives; an optimizer is not itself the predictive model.", "Gradient ∇θL(θ); first-order update θₜ₊₁=θₜ−ηgₜ. Guarantees depend on objective and constraints.", "Specify objective and feasible set; choose solver; inspect termination, conditioning and tolerance.", "Convexity and differentiability are method-specific; derivative-free methods need neither.", "Per-iteration objective/gradient cost times iteration and line-search count.", "Makes convergence and numerical stability explicit.", "A numerical optimum may still be statistically misspecified or locally optimal.", "Objective, parameters, constraints.", "L-BFGS solves a smooth objective; evolutionary search can handle a bounded black-box score.", "Neural training, regression, AutoML", ref("https://docs.scipy.org/doc/scipy/reference/optimize.html"), [
      method("Calculus and automatic differentiation", "concept", "Chain rules compute derivatives; autodiff propagates them through a computation graph.", { aliases:["autodiff", "backpropagation"], variants:"Forward and reverse mode." }),
      method("Gradient-based optimization", "optimizer family", "Uses derivatives of an objective; gradient descent, SGD, Momentum and Nesterov have distinct update rules.", { variants:"Full-batch, stochastic, minibatch; Momentum and Nesterov." }),
      method("Derivative-free optimization", "optimizer family", "Searches objective values without requiring derivatives; evolutionary, simplex and surrogate methods have different assumptions and budgets."),
      method("Convex versus non-convex optimization", "concept", "Convex objectives have global-optimum properties under standard conditions; non-convex problems may have multiple stationary points."),
      method("Numerical stability", "concept", "Stable algorithms limit amplification of floating-point and data perturbations."),
      method("Computational complexity", "concept", "Asymptotic growth under assumptions, not wall-time or peak-RSS guarantees."),
      method("Regularization", "concept", "Penalty or constraints trade fit against complexity; strength is generally a hyperparameter."),
    ]),
  ]),
  S("reinforcement", "I", "Reinforcement Learning", "Sequential decision making optimizes reward through environment interaction; evaluation is episode- and policy-dependent.", [
    F("MDPs, dynamic programming and bandits", "An MDP defines states, actions, transitions and rewards; a bandit lacks general state transitions.", "Bellman optimality: Q*(s,a)=E[r+γ maxₐ′Q*(s′,a′)]. Bandits use reward estimates without a full transition model.", "Specify state/action/reward/terminal semantics; choose policy and discount; update from transitions; evaluate across episodes/seeds.", "Markov property and reward specification; exploration changes sampled returns.", "Dense DP can be O(|S|²|A|); sample methods depend on transitions.", "Formal environment/decision contract.", "Reward hacking, partial observation and stochastic variance.", "Environment transitions (s,a,r,s′).", "Q-Learning maxes next-state actions; SARSA uses the next behavior action.", "Offline RL, imitation", ref("https://www.andrew.cmu.edu/course/10-703/textbook/BartoSutton.pdf"), [
      method("Markov Decision Process", "framework", "States, actions, transition kernel, reward and discount.", { aliases:["MDP"], variants:"Finite/infinite horizon, discounted/average reward." }),
      method("Bellman equations", "concept", "Recursive value identity using reward and expected future value."),
      method("Dynamic Programming", "algorithm family", "Uses known transition model for evaluation/improvement.", { variants:"Policy/value iteration." }),
      method("Monte Carlo methods", "algorithm family", "Estimate values from complete sampled returns."),
      method("Temporal Difference", "algorithm family", "Bootstrapped update from reward and next-state estimate.", { aliases:["TD(0)", "TD(lambda)"] }),
      method("Q-Learning", "algorithm", "Off-policy tabular update to maximal next-action value.", { runtime_id:"q_learning", implementation:"Custom MLBench tabular Q-Learning/GridWorld." }),
      method("SARSA", "algorithm", "On-policy update using selected next action.", { runtime_id:"sarsa", implementation:"Custom MLBench tabular SARSA/GridWorld." }),
      method("Expected SARSA", "algorithm", "Uses behavior-policy expectation for next action value."),
      method("Double Q-Learning", "variant", "Separates action selection and value estimation to reduce maximization bias."),
      method("Dyna-Q", "algorithm", "Combines direct experience with planning using learned transition/reward model."),
      method("Multi-Armed Bandits", "problem family", "Balances exploration and exploitation among uncertain rewards.", { variants:"Epsilon-greedy, UCB, Thompson sampling, softmax." }),
    ]),
    F("Deep, policy-gradient, continuous and offline RL", "Function approximation and policy-gradient methods differ in action space, data reuse and update constraints.", "PPO uses clipped/penalized policy ratio; SAC maximizes reward plus entropy; TD3 uses twin critics, delayed policy updates and target smoothing.", "Declare environment, action/observation spaces, steps, episodes, seeds and termination; cap resource budget.", "Stationarity, reward scaling, replay/rollout assumptions and action bounds.", "High: environment steps, model size and rollout/replay storage dominate.", "Can handle large observations and continuous controls.", "High variance, tuning burden and unsafe interactions.", "Gymnasium-like environment and typed action/observation spaces.", "SAC/TD3 need continuous control; MLBench's current GridWorld agents are tabular/discrete.", "Imitation, model-based control", ref("https://stable-baselines3.readthedocs.io/en/master/"), [
      method("REINFORCE", "algorithm", "Monte Carlo policy-gradient estimate weights log-policy gradient by return."),
      method("DQN, Double DQN, Dueling DQN", "algorithm family", "Neural value learning with replay/target networks; double selection and dueling head alter value estimation.", { implementation:"SB3 has DQN; variants depend on implementation." }),
      method("A2C and A3C", "algorithm family", "Synchronous versus asynchronous actor-critic update designs.", { implementation:"SB3 has A2C; original A3C is distinct." }),
      method("PPO and TRPO", "algorithm family", "Policy updates use clipped surrogate or trust-region constraint.", { implementation:"SB3 PPO; TRPO is separate." }),
      method("DDPG, TD3 and SAC", "continuous-control family", "Deterministic actor-critic, twin-delayed deterministic, and stochastic maximum-entropy off-policy methods.", { implementation:"SB3 APIs exist; not executable in current MLBench environment contract." }),
      method("Model-based and model-free learning", "taxonomy", "Planning with a transition model versus learning values/policy without explicit planning model."),
      method("Offline reinforcement learning", "setting", "Learns from fixed data; distribution shift and extrapolation error are central."),
      method("Multi-agent reinforcement learning", "setting", "Multiple agents create nonstationarity and credit assignment issues."),
      method("Imitation and inverse RL", "setting", "Learns behavior from demonstrations versus infers reward under assumptions."),
    ]),
  ]),
  S("deep", "J", "Deep Learning", "Architecture, activation, objective, initialization and optimizer are distinct taxonomy levels.", [
    F("Neural computation and optimization", "Neural networks compose parameterized maps; backpropagation computes gradients, while optimizers update parameters.", "Forward: hₗ=φ(Wₗhₗ₋₁+bₗ). Reverse-mode differentiation applies chain rule to loss.", "Choose architecture/objective; initialize; forward pass; compute loss/gradient; update; validate.", "Data modality, normalization, initialization and optimizer affect training stability.", "Work scales with parameter/activation count, batches and epochs; optimizer state adds memory.", "Flexible representations.", "Data hungry and sensitive to training details; finite runs may not converge.", "Tensor inputs and task objective.", "AdamW and SGD are optimizers, not models.", "SSL, generative AI", ref("https://pytorch.org/docs/stable/"), [
      method("Perceptrons and multilayer networks", "architecture family", "Affine maps and nonlinear activations form a trainable function.", { aliases:["MLP", "ANN"], runtime_id:"mlp_clf", implementation:"sklearn MLP registered; deep framework variants are separate." }),
      method("Forward propagation and backpropagation", "procedure", "Evaluates layer graph then applies reverse chain rule."),
      method("Activation functions", "component", "ReLU, sigmoid, tanh, GELU change nonlinear response.", { variants:"ReLU, Leaky ReLU, sigmoid, tanh, GELU." }),
      method("Weight initialization", "method", "Sets scale to support signal/gradient flow.", { variants:"Xavier/Glorot, He/Kaiming, orthogonal." }),
      method("SGD, Momentum and Nesterov", "optimizer family", "First-order updates with velocity or look-ahead gradient."),
      method("AdaGrad, RMSProp, Adam and AdamW", "optimizer family", "Adaptive gradient statistics; AdamW decouples weight decay."),
      method("Normalization and regularization", "component family", "Batch/Layer/Group normalization, dropout and weight decay have different effects."),
      method("CNNs", "architecture family", "Shared local filters model spatial data.", { aliases:["Convolutional Neural Networks"], variants:"Kernel, stride, padding, dilation, pooling." }),
      method("RNN, LSTM and GRU", "architecture family", "Recurrent states process sequences; gates control information flow."),
      method("Attention and Transformers", "architecture family", "Content-dependent weighted aggregation and stacked attention/feed-forward blocks.", { variants:"Encoder/decoder, masks, heads, positional encoding." }),
      method("Graph Neural Networks", "architecture family", "Aggregates neighbor information over graph.", { aliases:["GCN", "GAT", "GraphSAGE"] }),
      method("Residual and Dense Networks", "architecture family", "Skip additions or concatenation change signal/feature flow."),
      method("Vision Transformers and seq2seq", "architecture family", "Patch attention for vision and encoder-decoder sequence mapping."),
      method("Neural Architecture Search", "optimization task", "Searches architecture space under budget; not one architecture."),
    ]),
  ]),
  S("generative", "K", "Generative AI", "Separate distribution model, architecture, objective, adaptation and application workflow.", [
    F("Generative models and objectives", "Generative models describe or sample data distributions; discriminative methods target labels or conditional decisions.", "VAE ELBO=E_q log p(x|z)−KL(q(z|x)||p(z)); autoregressive p(x₁:T)=∏ₜp(xₜ|x₁:t−1).", "Define modality/objective; train within budget; evaluate fidelity, coverage, utility, memorization and risks separately.", "Likelihood, latent and adversarial assumptions differ.", "Large models may need substantial accelerator time; sampler cost varies by method.", "Can synthesize or model complex data.", "Bias, privacy, hallucination and evaluation challenges.", "Text, image, audio, video or structured data.", "Diffusion iteratively denoises; GAN optimizes adversarial objective.", "Representation learning, MLOps", ref("https://arxiv.org/abs/1906.02691"), [
      method("Generative versus discriminative", "concept", "Models joint/data distributions versus directly modeling labels/decision rule."),
      method("Variational Autoencoders", "algorithm family", "Latent-variable model trained with ELBO.", { aliases:["VAE"], variants:"Prior, likelihood and KL weighting." }),
      method("GANs", "algorithm family", "Generator/discriminator adversarial training.", { aliases:["WGAN", "StyleGAN"] }),
      method("Diffusion models", "algorithm family", "Learn reverse denoising process.", { aliases:["DDPM", "score-based"], variants:"Noise schedule, prediction target, sampler, steps." }),
      method("Normalizing flows", "algorithm family", "Invertible transforms with change-of-variables density."),
      method("Autoregressive models", "algorithm family", "Factorize joint distribution in an order."),
    ]),
    F("Language models, retrieval and adaptation", "Tokenized sequence models support generation; retrieval and fine-tuning are separate system/training techniques.", "Causal language model factorizes next-token probabilities. RAG conditions generation on retrieved context but does not guarantee truth.", "Version tokenizer/model/corpus; evaluate evidence and outputs; protect private data and handle prompt injection.", "License and capabilities are model-specific; retrieved content may be stale/adversarial.", "Inference cost depends on token count/model/context; indexes and adapters use storage.", "Flexible language interfaces.", "Hallucination, privacy leakage, bias and prompt injection.", "Token sequences and optional retrieval corpus.", "LoRA updates low-rank adapters; it is not a base model or optimizer.", "Responsible AI, MLOps", ref("https://huggingface.co/docs/transformers/index"), [
      method("Large Language Models", "model family", "Large sequence models trained with language objectives; behavior depends on data and adaptation."),
      method("Tokenization and embeddings", "component", "Maps text to token IDs then dense representations."),
      method("Retrieval-Augmented Generation", "system architecture", "Retrieves evidence and passes it to a generator.", { aliases:["RAG"] }),
      method("Fine-tuning and PEFT", "training method", "Adapts all or selected parameters; label leakage and data rights still apply."),
      method("LoRA and adapters", "method family", "Adds low-rank or small trainable modules.", { aliases:["LoRA", "QLoRA"] }),
      method("Generative evaluation", "evaluation family", "Human/automatic measures for quality, diversity, utility, factuality, safety and memorization; no single metric suffices."),
      method("Hallucination and responsible use", "risk concept", "Plausible output may be unsupported; controls depend on use and evidence."),
    ]),
  ]),
  S("time-series", "L", "Time Series and Forecasting", "Chronological data require origin-aware splits and prevention of future leakage.", [
    F("Classical statistical time series", "Models autocorrelation, trend, seasonality, state or conditional variance.", "ARIMA combines AR, differencing and MA; GARCH models conditional variance.", "Index time/frequency; diagnose; fit past-only; evaluate rolling origin.", "Regularity and stationarity treatment must be stated; residual diagnostics matter.", "Classical univariate models often modest; multivariate state-space varies.", "Established diagnostics and interpretable structure.", "Breaks, irregular intervals and omitted exogenous variables.", "Chronological series and timestamps.", "Forecast at time t uses only data available through t.", "Temporal ML, causal", ref("https://www.statsmodels.org/stable/user-guide.html"), [
      method("Decomposition", "analysis method", "Separates trend, seasonal and residual components under additive/multiplicative assumptions."),
      method("ACF and stationarity", "diagnostic concepts", "Lag correlation and distributional invariance; a test does not prove stationarity."),
      method("AR, MA and ARMA", "model family", "Lagged values and innovations for stationary series."),
      method("ARIMA and SARIMA", "model family", "Differencing with AR/MA; SARIMA adds seasonality."),
      method("ETS, Exponential Smoothing, Holt-Winters", "model family", "Level/trend/seasonality with exponentially decaying weights."),
      method("VAR and state-space models", "model family", "Joint lagged multivariate dynamics or latent state/observation equations."),
      method("Kalman Filter", "algorithm", "Recursive linear-Gaussian state estimate; nonlinear variants approximate."),
      method("Prophet", "implementation", "Additive trend/season/holiday decomposable forecasting model; library-specific."),
      method("GARCH", "model family", "Conditional variance from lagged shocks and variance terms."),
    ]),
    F("Neural forecasting and evaluation", "Temporal convolution, residual blocks and attention forecast sequences with different horizon strategies.", "Direct, recursive and multi-horizon predictions have different error propagation; no common objective.", "Construct past-only windows; walk-forward validation; fit preprocessing within each temporal training window.", "Horizon, exogenous feature availability and time gaps matter.", "Neural cost scales with sequence length/model/epochs.", "Can represent nonlinear temporal patterns.", "High data need and leakage risk; shuffled CV is normally invalid.", "Ordered samples, timestamps and forecast horizon.", "TimeSeriesSplit is an evaluation splitter, not a forecasting algorithm.", "Online learning, metrics", ref("https://otexts.com/fpp3/"), [
      method("Temporal Convolutional Networks", "architecture", "Causal/dilated convolutions model temporal receptive fields.", { aliases:["TCN"] }),
      method("N-BEATS and N-HiTS", "forecasting architectures", "Residual block forecasting, with hierarchical interpolation in N-HiTS."),
      method("Temporal Fusion Transformer", "architecture", "Attention/recurrent components for multi-horizon forecasting.", { aliases:["TFT"] }),
      method("Forecast metrics", "evaluation family", "MAE/RMSE/scaled/percentage metrics answer different questions; zero targets affect percentage losses."),
      method("Walk-forward validation", "evaluation method", "Train on chronological prefixes and evaluate later windows.", { aliases:["rolling-origin", "TimeSeriesSplit"], implementation:"Evaluation strategy, not forecasting algorithm." }),
    ]),
  ]),
  S("paradigms", "M", "Additional Learning Paradigms", "Describe data access, task structure and adaptation setting; not every paradigm is one estimator.", [
    F("Online, streaming, active and continual learning", "Online updates consume observations over time; active learning queries labels; continual learning aims to retain prior task capability.", "Online updates operate on arriving batches; active selection optimizes query value; continual methods trade plasticity and forgetting.", "Declare stream order, labeling budget, drift and state-retention policy.", "Data may be non-IID/nonstationary; static shuffled CV can be invalid.", "Per-update may be bounded; state/replay storage can grow.", "Works with changing data/label budgets.", "Order and drift change evaluation semantics.", "Ordered stream and optional label oracle.", "River learn_one is streaming update semantics, not a batch sklearn fit.", "Time series, MLOps", ref("https://riverml.xyz/latest/"), [
      method("Online and incremental learning", "setting", "Updates from new rows/batches without necessarily revisiting all history.", { aliases:["partial_fit"] }),
      method("Streaming learning and concept drift", "setting", "Processes streams and monitors changes in input or target relation."),
      method("Active learning", "setting", "Selects unlabeled examples for annotation under a budget.", { variants:"Uncertainty, diversity, expected change, query-by-committee." }),
      method("Continual and lifelong learning", "setting", "Learns a task sequence while reducing catastrophic forgetting.", { variants:"Replay, regularization, parameter isolation." }),
    ]),
    F("Transfer, domain and task structure", "Moves information across tasks/domains or changes output structure.", "Multi-task objectives share representations; domain adaptation targets a distribution shift.", "Name source/target domains; prevent target test leakage; report each domain/task.", "Relatedness and label spaces must align; negative transfer is possible.", "Includes source model, adaptation and per-task validation cost.", "Can reuse prior data/model knowledge.", "Shift or label mismatch may degrade results.", "Multiple domains/tasks or vector/label-set outcomes.", "Multi-label predicts nonexclusive labels; multi-output regression predicts a vector response.", "Meta/few-shot, causal", ref("https://proceedings.mlr.press/v28/pan13.html"), [
      method("Transfer learning", "setting", "Reuses representation or parameters across tasks."),
      method("Domain adaptation and generalization", "setting", "Adapts using target data versus aims to transfer without target training examples."),
      method("Multi-task learning", "setting", "Shares statistical strength across tasks."),
      method("Multi-label classification", "task", "One row may have several labels; threshold and label dependence matter."),
      method("Multi-output regression", "task", "Predicts several numeric outcomes; scaling/loss weights matter."),
      method("Few-shot and zero-shot learning", "setting", "Uses few labeled examples or none for a target task."),
      method("Meta-learning", "paradigm", "Learns across tasks for adaptation under a task-distribution assumption."),
      method("Weak supervision and Positive-Unlabeled learning", "setting", "Uses noisy heuristics or positives plus unlabeled examples with labeling-process assumptions."),
      method("Multiple-Instance Learning", "setting", "Labels bags when instance labels may be unknown."),
      method("Causal machine learning", "field", "Combines causal estimands/assumptions with statistical learning; predictive accuracy does not identify effects."),
    ]),
    F("Federated, distributed and privacy-preserving learning", "Distribution moves computation; privacy requires a formal mechanism and threat model.", "Federated averaging aggregates client updates; differential privacy bounds output changes for neighboring datasets.", "Specify clients, communication, aggregation, adversary and privacy accounting.", "Federated learning alone does not guarantee privacy.", "Communication and synchronization may dominate compute.", "Data locality or distributed throughput.", "Update leakage, client heterogeneity and operational complexity.", "Partitioned client data and network.", "Spark MLlib/Dask-ML are systems; not every algorithm is distributed.", "MLOps and security", ref("https://arxiv.org/abs/1602.05629"), [
      method("Federated learning", "setting", "Coordinates model learning without centrally collecting raw examples by default."),
      method("Distributed machine learning", "systems setting", "Partitions data, model or compute across workers."),
      method("Differential privacy", "privacy framework", "Formal randomized mechanism with epsilon/delta and neighboring-data definition."),
      method("Secure aggregation", "security protocol", "Conceals individual client updates under a cryptographic threat model."),
    ]),
  ]),
  S("specialized", "N", "Specialized Applications", "Application domains impose their own observation units, labels and evaluation protocols.", [
    F("Recommendation and learning to rank", "Recommendation estimates user-item utility; ranking orders candidates within query/user context.", "Matrix factorization R≈UVᵀ over observed interactions; ranking losses compare order/relevance.", "Split by user/time as deployment requires; do not treat unseen exposure as negative automatically.", "Exposure/selection bias and implicit feedback semantics.", "Factorization about O(|Ω|·k·epochs); retrieval indexes add storage.", "Personalized ordered results.", "Offline metrics may be biased by exposure.", "User-item events, context, relevance/group IDs.", "NDCG@k evaluates rank relevance within a query group.", "Bandits and causal inference", ref("https://developers.google.com/machine-learning/recommendation"), [
      method("Collaborative filtering", "family", "Uses interaction patterns without requiring content features."),
      method("Content-based recommendation", "family", "Ranks items from item/user attributes and preferences."),
      method("Hybrid recommendation", "system", "Combines collaborative, content and context signals."),
      method("Matrix factorization", "algorithm family", "Latent user/item factors predict interaction."),
      method("Learning to Rank", "task/family", "Pairwise/listwise losses or metric-oriented ranking within groups.", { aliases:["LTR", "LambdaMART"] }),
    ]),
    F("Survival analysis", "Models time-to-event while accounting for right censoring; censoring is not ordinary missing target data.", "Kaplan-Meier S(t)=∏(1−dᵢ/nᵢ); Cox h(t|x)=h₀(t)exp(xᵀβ) under proportional hazards.", "Define time/event/censoring; form risk sets; validate assumptions and time-aware metrics.", "Censoring and proportional hazards assumptions.", "Depends on sample/features/tie handling; forests multiply tree costs.", "Uses censored event information.", "Treating censored time as an observed event biases analyses.", "Duration, event flag and covariates.", "Kaplan-Meier is a curve estimator, not ordinary regression.", "Forecasting", ref("https://scikit-survival.readthedocs.io/en/stable/user_guide/00-introduction.html"), [
      method("Kaplan-Meier", "statistical estimator", "Nonparametric survival curve with right censoring."),
      method("Cox proportional hazards", "regression model", "Semiparametric hazard effects under proportional hazards."),
      method("Survival forests", "algorithm family", "Tree ensembles estimate survival or cumulative hazard."),
    ]),
    F("Language, vision, speech, graph and spatial learning", "Modality-specific pipelines define tokenization, image geometry, acoustic alignment, graph structure or spatial dependence.", "No universal objective spans NLP, vision, audio, graph and spatial learning.", "Choose split unit consistent with deployment (person, image, recording, graph, region); document preprocessing.", "Modality and dependence assumptions differ.", "Model and input size; graph/sequence structure may dominate.", "Specialized representations and objectives.", "Cross-modality comparisons need task-specific metrics.", "Text, images, waveforms, graphs, coordinates or space-time arrays.", "A graph model requires node/edge semantics; NetworkX alone is not a learned GNN.", "Generative and graph methods", ref("https://networkx.org/documentation/stable/reference/algorithms/community.html"), [
      method("Natural Language Processing", "application domain", "Language tasks over token sequences; tokenization and context are model-specific."),
      method("Computer Vision", "application domain", "Image/video tasks with spatial structure and augmentation."),
      method("Speech and audio learning", "application domain", "Waveform or spectral sequence tasks with temporal alignment."),
      method("Graph machine learning", "application domain", "Node/edge/graph tasks; distinguish graph algorithms from feature-matrix estimators."),
      method("Spatial and spatiotemporal learning", "application domain", "Models geographic dependence and time; coordinate systems and leakage units matter."),
      method("Association rule mining", "pattern-mining family", "Finds itemset co-occurrence rules, not predictive classifiers by default."),
      method("Apriori", "algorithm", "Grows frequent itemsets level by level using downward-closure pruning."),
      method("FP-Growth", "algorithm", "Compresses transactions into an FP-tree and mines conditional pattern bases."),
      method("Eclat", "algorithm", "Uses vertical transaction-ID set intersections to count itemsets."),
    ]),
  ]),
  S("data-prep", "O", "Data Preparation and Feature Engineering", "Preprocessing is part of the learning pipeline and must respect split boundaries.", [
    F("Data validation, missingness, scaling and encoding", "Validates types/roles and maps raw values into estimator-compatible features.", "Standardization z=(x−μ)/σ; encoders define category-to-column maps; fitted stats belong to training rows.", "Validate schema; split; fit imputer/encoder/scaler on training partition; transform validation.", "Missingness mechanism and category drift matter.", "Often O(n·p), but categorical expansion may greatly increase p.", "Makes model inputs explicit and repeatable.", "Global preprocessing leaks information; dense expansion can exhaust memory.", "Typed columns with stable row identity.", "One-hot encode inside fold, retaining unknown-category policy.", "Pipelines and model validation", ref("https://scikit-learn.org/1.10/modules/preprocessing.html"), [
      method("Data cleaning and validation", "workflow", "Checks schema, ranges, duplicates, missingness and row identity."),
      method("Missing-value handling", "method family", "Imputation or estimator-native missing behavior; missingness can itself be informative."),
      method("Scaling and normalization", "method family", "Standard, robust, min-max and vector normalization have different geometry."),
      method("Categorical encoding", "method family", "One-hot, ordinal, target and native categorical paths have different leakage/ordering risks."),
      method("Discretization", "feature transform", "Maps continuous ranges to bins; fit bins inside training folds."),
      method("Feature construction and extraction", "method family", "Creates domain transforms or representations."),
      method("Feature selection", "method family", "Filter, wrapper and embedded selectors must be trained inside folds."),
      method("Filter, wrapper and embedded selection", "method variants", "Filters use data-level scores; wrappers evaluate a learner repeatedly; embedded methods select during model fitting. Selection must remain fold-local."),
      method("Class imbalance and SMOTE", "preprocessing family", "Resampling/augmentation must occur only within training folds."),
      method("Data augmentation", "method family", "Creates label-preserving transformed examples; validity is domain-specific."),
      method("High-cardinality features", "data issue", "Can expand memory and overfit; encoding choice and split isolation matter."),
      method("Pipeline and reproducible preprocessing", "workflow", "Binds learned transforms to model fitting and fold boundaries."),
      method("Data leakage prevention", "principle", "Validation information must not influence learned preprocessing, selection or tuning."),
    ]),
  ]),
  S("evaluation", "P", "Evaluation and Experimental Methodology", "Metrics and splits define estimands; values from different aggregation semantics are not interchangeable.", [
    F("Metrics, thresholds and calibration", "A metric maps outcomes/scores to a defined quantity; averaging and undefined domains must be explicit.", "Precision=TP/(TP+FP); recall=TP/(TP+FN); RMSE=√mean((y−ŷ)²); metric direction/units vary.", "Choose task metric before looking at final holdout; preserve label order, averaging and missing-value policy.", "Metric domain, class prevalence and decision threshold matter.", "Usually linear in evaluated examples; ranking/curves sort scores.", "Comparisons can be reproducible and interpretable.", "Metric optimization can overfit; no one metric captures all error costs.", "True labels and predictions/scores appropriate to metric.", "Pooled OOF RMSE differs from arithmetic mean fold RMSE.", "Statistical analysis", ref("https://scikit-learn.org/1.10/modules/model_evaluation.html"), [
      method("Classification metrics", "metric family", "Accuracy, precision/recall/F1, balanced accuracy, MCC and confusion matrix answer different questions."),
      method("Binary, macro, micro, weighted and multilabel averaging", "aggregation", "Defines class/sample contribution to aggregate score."),
      method("ROC and Precision-Recall curves", "curve metrics", "Threshold-swept discrimination; PR emphasizes positive prevalence."),
      method("Probability calibration", "evaluation/method", "Compares probabilities with observed frequencies; calibration is not discrimination."),
      method("Threshold optimization", "decision method", "Selects cutoff under declared utility/cost; must be nested or held out."),
      method("Regression metrics", "metric family", "MAE, MSE/RMSE, R² and percentage losses have different units and domains."),
      method("Clustering and anomaly metrics", "metric family", "Internal geometry and external reference agreement answer distinct questions."),
      method("Ranking and forecast metrics", "metric family", "NDCG/MAP and horizon-specific forecast losses require grouped/time-aware interpretation."),
      method("Reinforcement-learning metrics", "metric family", "Report episodic return, success, safety/resource constraints and variability across independent seeds; environment reward alone may hide task failures."),
    ]),
    F("Splitting, uncertainty and fair comparisons", "Validation design targets a deployment estimand; statistical comparison needs independent experimental units.", "Nested CV separates selection and performance; confidence intervals/tests require assumptions and independent blocks.", "Choose split by groups/time; tune inside training; report pooled predictions, fold means/SD and dataset-level uncertainty separately.", "Exchangeability, group independence, time order and test-set independence are design assumptions.", "Nested/search CV multiplies model fits; bootstrap/test work adds bounded computation.", "Controls leakage and quantifies uncertainty.", "Treating folds as independent datasets exaggerates evidence.", "Rows with group/time metadata and deterministic seeds.", "Use GroupKFold for subject groups; walk-forward for future forecasting.", "Reproducibility and AutoML", ref("https://scikit-learn.org/1.10/modules/cross_validation.html"), [
      method("Holdout and cross-validation", "evaluation methods", "Holdout uses one untouched partition; CV repeatedly trains on designated folds."),
      method("Group-aware and temporal validation", "evaluation methods", "Keeps groups or chronological ordering isolated."),
      method("Nested cross-validation", "evaluation method", "Search is inside outer training partition."),
      method("Bootstrap and confidence intervals", "uncertainty methods", "Resampling interval targets a defined statistic under a sampling assumption."),
      method("Significance tests and effect sizes", "statistics", "Tests are not effect magnitude; multiplicity correction is needed for families."),
      method("Learning and validation curves", "diagnostics", "Show score/work versus training size or hyperparameter."),
      method("Reproducibility and fair benchmarking", "principles", "Document data, splits, seeds, versions, resource and comparison contract."),
    ]),
  ]),
  S("optimization", "Q", "Optimization and AutoML", "Optimizers and search procedures are not predictive algorithms; budgets and nested validation matter.", [
    F("Continuous and derivative-free optimization", "Solvers minimize objectives under constraints through different information and convergence mechanisms.", "SGD update θ←θ−ηg; Newton uses curvature; coordinate descent updates one coordinate/block.", "Define objective, domain, tolerance and stopping; compare convergence status and resource cost.", "Convexity/smoothness assumptions determine guarantees.", "Gradient cost per iteration; second-order methods may use expensive factorization.", "Broad set of continuous optimization tools.", "Convergence does not guarantee good model/generalization.", "Objective and constraints.", "AdamW is an optimizer; L-BFGS is a quasi-Newton method.", "Neural and linear models", ref("https://docs.scipy.org/doc/scipy/reference/optimize.html"), [
      method("Gradient Descent and SGD", "optimizer family", "Full-batch versus stochastic/minibatch gradient updates."),
      method("Momentum and Nesterov", "optimizer methods", "Use velocity; Nesterov evaluates a look-ahead gradient."),
      method("AdaGrad, RMSProp, Adam and AdamW", "optimizer methods", "Adaptive gradient scaling; AdamW decouples weight decay."),
      method("Newton and quasi-Newton", "optimizer family", "Uses Hessian or approximations such as L-BFGS."),
      method("L-BFGS", "optimizer", "Limited-memory quasi-Newton method that approximates curvature from recent parameter/gradient differences."),
      method("Coordinate Descent", "optimizer", "Optimizes one coordinate/block at a time."),
      method("Convex optimization", "field", "Optimization with convex objective/feasible set and corresponding global guarantees."),
      method("Linear and quadratic programming", "optimization problem", "Linear/quadratic objective and constraints; solver output status matters."),
      method("Evolutionary algorithms and Genetic Algorithms", "optimizer family", "Population-based variation and selection for black-box search."),
      method("Particle Swarm Optimization", "optimizer", "Population moves using individual/social best positions."),
    ]),
    F("Search, Bayesian optimization and AutoML", "Search allocates finite trials/resources over configurations; AutoML composes multiple choices under a budget.", "Grid enumerates Cartesian candidates; random samples; Hyperband/successive-halving allocate resources; TPE models promising regions.", "Define search space and score; keep search nested in outer training data; enforce candidate×fold×fit budget.", "Search result is conditional on space, budget, seed and validation method.", "Candidate counts can explode; Bayesian methods add surrogate overhead.", "More efficient allocation than blind full grids in some spaces.", "Selection overfits validation and can exceed fit/memory limits.", "Estimator, parameter space and validation design.", "A solver-choice list is a hyperparameter, not a separate registry algorithm.", "Nested CV, resource guards", ref("https://optuna.readthedocs.io/en/stable/"), [
      method("Grid and Random Search", "search method", "Exhaustive declared values versus seeded sampling from distributions."),
      method("Successive Halving and Hyperband", "search methods", "Prune weaker candidates while increasing resources for survivors."),
      method("Bayesian Optimization", "search family", "Uses probabilistic surrogate/acquisition for expensive black-box objectives."),
      method("Tree-structured Parzen Estimator", "search method", "Models parameter densities for good/bad observations.", { aliases:["TPE"] }),
      method("Optuna", "library/optimization framework", "Provides study/trial orchestration and samplers; not itself a model algorithm."),
      method("AutoML and Neural Architecture Search", "system/search families", "Automate pipeline or architecture choices under declared objective and budget."),
    ]),
  ]),
  S("responsible", "R", "Explainability and Responsible AI", "Explanations, fairness, privacy and robustness answer different questions and have assumptions.", [
    F("Explanations and feature effects", "Attributions and response plots describe model behavior under a chosen background/reference distribution.", "Permutation importance measures score change after feature permutation; SHAP is an additive attribution family under its value definition.", "Choose global/local target; record data distribution; avoid interpreting correlated features as independent evidence.", "Attributions can vary with baseline, dependence treatment and model.", "Permutation and SHAP can need many model evaluations; bounded inference matters.", "Can expose reliance and failure patterns.", "Explanation is not causality or model truth.", "Fitted model and appropriate background/features.", "PDP averages predictions while ICE shows per-row response curves.", "Causal inference and uncertainty", ref("https://shap.readthedocs.io/en/latest/"), [
      method("Global and local explanation", "concept", "Summarizes overall behavior versus one prediction."),
      method("Feature and permutation importance", "method family", "Importance can be impurity-derived or score-based permutation; each has bias/assumptions."),
      method("SHAP and LIME", "explanation methods", "Additive Shapley-inspired attribution versus local surrogate fit.", { implementation:"SHAP/LIME are optional explainability packages in MLBench; exact model support is capability-dependent." }),
      method("PDP, ICE and ALE", "plot methods", "Marginal average, individual curves and accumulated local effects differ under feature dependence."),
      method("Counterfactual explanations", "method family", "Finds feasible input change that alters output under constraints."),
      method("Integrated Gradients", "attribution method", "Integrates gradients along path from baseline to input for differentiable models."),
    ]),
    F("Fairness, uncertainty, privacy and robustness", "Audits subgroup outcomes, predictive uncertainty, data privacy and adversarial/stability behavior.", "Differential privacy uses formal neighboring datasets; fairness metrics encode different parity/utility criteria.", "Define population/subgroups, threat model and uncertainty target; inspect intersections and metric tradeoffs.", "No single fairness definition is universally correct; uncertainty calibration and attacker model matter.", "Audit and adversarial testing depend on model calls; privacy mechanisms affect utility.", "Makes harms and uncertainty measurable.", "A metric pass does not prove absence of harm or security.", "Labels, subgroup attributes, threat/decision context.", "Equalized odds and demographic parity can conflict under differing base rates.", "Evaluation and MLOps", ref("https://fairlearn.org/main/user_guide/assessment/overview.html"), [
      method("Fairness, bias and responsible evaluation", "framework", "Measures disparities under explicit group and outcome definitions."),
      method("Robustness and adversarial examples", "field", "Studies sensitivity to perturbation and threat-model constrained attacks."),
      method("Data/model privacy and Differential Privacy", "field/framework", "Protects information under specific formal and operational assumptions."),
      method("Uncertainty quantification", "method family", "Separates aleatoric/epistemic or predictive uncertainty only under method assumptions."),
    ]),
  ]),
  S("ml-systems", "S", "MLOps and ML Systems", "Systems practices surround training, versioning, deployment and safety; they are not algorithms.", [
    F("Lifecycle, versioning and serialization", "Tracks data, code, environment, experiments and artifacts so results can be reproduced and audited.", "A model artifact is parameters plus implementation/schema metadata; serialization compatibility/security is part of the contract.", "Version data/config/code; record environment; validate artifacts; load only trusted formats; monitor retention.", "Artifact format and model/library versions constrain portability.", "Storage, serialization and registry costs depend on artifact size and history.", "Reproducibility and lifecycle control.", "Pickle-style loading of untrusted files can execute code; ONNX coverage is operator-dependent.", "Versioned datasets, configs, metrics and model artifacts.", "A model registry records artifacts; it is not a learning algorithm.", "Dependency policy and security", ref("https://mlflow.org/docs/latest/ml/model-registry/"), [
      method("Experiment tracking and model registries", "system capability", "Records runs, metrics, versions and artifacts."),
      method("Data/model versioning", "system capability", "Links artifacts to immutable data/code/config identity."),
      method("Reproducible environments", "engineering practice", "Pins tested dependency snapshots while distinguishing declarations and verified compatibility."),
      method("Model serialization and ONNX", "interoperability", "Portable graph format support depends on converter, operators and runtime."),
      method("Batch and online inference", "serving patterns", "Batch throughput versus per-request latency and state contracts."),
      method("Model deployment and monitoring", "system lifecycle", "Serves predictions and monitors drift, failures and resource behavior."),
    ]),
    F("Efficiency, security and deployment", "Compression and acceleration change memory/latency/accuracy; system security spans data, models and supply chain.", "Quantization maps values to lower precision; pruning removes/zeros structure; distillation trains student to approximate teacher behavior.", "Measure same workload before/after; validate accuracy and resource changes; cap concurrency and protect ownership.", "Hardware, runtime and model operator support determine gains.", "Distributed training and GPU setup add communication/runtime overhead.", "Can lower serving costs when measured.", "No guaranteed speedup; compression may reduce accuracy.", "Model, hardware and threat model.", "A container, GPU and library availability do not establish production capacity.", "Performance baseline and dependency policy", ref("https://onnxruntime.ai/docs/"), [
      method("Compression, pruning and quantization", "optimization family", "Reduce size/operations with accuracy and hardware-dependent effects."),
      method("Knowledge distillation", "training method", "Student learns from teacher outputs/representations."),
      method("CPU/GPU acceleration", "systems topic", "Backend/hardware execution; not an algorithm."),
      method("Distributed training", "systems topic", "Synchronizes partitions/workers with communication and failure costs."),
      method("Resource efficiency", "engineering topic", "Measures fit/predict, memory, requests, artifacts and concurrency on stated workloads."),
      method("ML security and supply-chain security", "security topic", "Protects inputs, artifacts, dependencies, access and inference paths."),
    ]),
  ]),
  S("regression", "C", "Supervised Regression", "Numeric targets, target domains and loss units define which regression estimand is being learned.", [
    F("Linear, polynomial and regularized regression", "Linear models predict from weighted features; polynomial regression first expands the basis and is still linear in coefficients.", "OLS minimizes ||y−Xβ||²; Ridge adds α||β||²₂; Lasso adds α||β||₁; Elastic Net combines penalties.", "Set roles; fit encoding/scaling inside training folds; solve the chosen objective and inspect residual assumptions.", "Linear conditional-mean structure is an assumption; prediction is not causal inference.", "Dense least squares about O(np²+p³); polynomial feature count can grow combinatorially.", "Fast baseline and explicit penalties.", "Collinearity, expansion and extrapolation can be problematic.", "Numeric target; compatible features and design matrix.", "Compare Ridge and Lasso with fold-local scaling.", "GLM, PLS and robust regression", ref("https://scikit-learn.org/1.10/modules/linear_model.html"), [
      method("Ordinary Least Squares", "algorithm", "Minimizes squared residuals; rank-deficient designs need a stable solver or regularization.", { aliases:["OLS", "LinearRegression"], runtime_id:"linear_regression" }),
      method("Weighted Least Squares", "algorithm", "Weights residual squares by known/estimated precision.", { aliases:["WLS"], implementation:"statsmodels WLS; not registered." }),
      method("Generalized Least Squares", "algorithm", "Weights residuals by an error-covariance model.", { aliases:["GLS"], implementation:"statsmodels GLS; not registered." }),
      method("Polynomial Regression", "pipeline/model family", "Expands features then fits a linear estimator; degree is a parameter, not a new solver.", { runtime_id:"polynomial_reg", implementation:"MLBench polynomial pipeline; post-preprocessing expansion is included in resource checks." }),
      method("Ridge", "algorithm", "L2-penalized least squares.", { aliases:["Ridge Regression"], runtime_id:"ridge_regression", variants:"alpha and compatible solver." }),
      method("Lasso and Elastic Net", "algorithm family", "L1 can produce exact zero coefficients; Elastic Net mixes L1/L2.", { aliases:["Lasso", "ElasticNet"], runtime_id:"lasso", variants:"alpha, l1_ratio and coordinate-descent controls." }),
      method("Orthogonal Matching Pursuit", "algorithm family", "Greedy sparse approximation selects features correlated with residual.", { aliases:["OMP"], runtime_id:"orthogonal_matching_pursuit", implementation:"scikit-learn OrthogonalMatchingPursuit and OrthogonalMatchingPursuitCV; CV is nested inside the outer training partition." }),
      method("ARD Regression", "algorithm", "Bayesian linear model with feature-specific precision priors.", { runtime_id:"ard_regression", implementation:"scikit-learn ARDRegression; feature-specific Bayesian precisions." }),
    ]),
    F("Robust, Bayesian and generalized linear regression", "Robust loss reduces selected outlier influence; GLMs specify response distribution and link; Bayesian methods include priors.", "GLM: g(E[Y|X])=Xβ. Quantile regression minimizes pinball loss; Huber loss is quadratic near zero and linear in tails.", "Choose a scientifically meaningful target/loss; validate response domain before fitting; keep tuning inside training partitions.", "Poisson/count, Gamma/positive and Tweedie power support differ; robust loss changes the estimand.", "Iterative methods scale with iterations·n·p; RANSAC and Theil–Sen can multiply fits.", "Matches non-Gaussian targets or robust goals.", "No loss is universally robust; domain violations should be rejected.", "Numeric response satisfying family support constraints.", "A median quantile estimates conditional median, not mean.", "Survival, distributions and uncertainty", ref("https://scikit-learn.org/1.10/modules/linear_model.html"), [
      method("Huber Regression", "algorithm", "Quadratic central and linear tail residual penalty.", { runtime_id:"huber_reg" }),
      method("RANSAC", "algorithm", "Random subsets and consensus residual threshold select inliers/base fit.", { aliases:["RANSACRegressor"], runtime_id:"ransac_reg", variants:"Base estimator, loss, threshold, subset size and stop rules." }),
      method("Theil-Sen", "algorithm", "Spatial median of subset least-squares solutions.", { runtime_id:"theil_sen_reg", cost:"Subset count can grow rapidly; guarded." }),
      method("Bayesian Ridge", "algorithm", "Gaussian priors and evidence-based precision estimates.", { runtime_id:"bayesian_ridge" }),
      method("Poisson, Gamma and Tweedie regression", "model family", "Distributional GLMs with distinct support and variance relationships.", { runtime_id:"poisson_reg", implementation:"Separate scikit-learn PoissonRegressor, GammaRegressor and TweedieRegressor records; each has different parameter/domain rules." }),
      method("Quantile Regression", "algorithm", "Asymmetric pinball loss estimates a conditional quantile.", { aliases:["QuantileRegressor"], runtime_id:"quantile_reg", variants:"τ in (0,1), alpha and solver." }),
      method("Partial Least Squares Regression", "algorithm", "Supervised latent components maximize predictor-response covariance.", { aliases:["PLS"], runtime_id:"pls_regression", implementation:"scikit-learn PLSRegression; supervised latent projection distinct from PCA." }),
      method("Isotonic Regression", "algorithm", "Fits a one-dimensional monotone function under order constraints.", { runtime_id:"isotonic_reg", implementation:"scikit-learn IsotonicRegression through MLBench's strict single-feature adapter." }),
      method("Generalized Additive Models", "model family", "Adds smooth feature functions, often penalized splines.", { aliases:["GAM"], implementation:"pyGAM is an external candidate, not installed." }),
    ]),
    F("Kernel, tree, Gaussian-process and neural regression", "Nonlinear response functions come from kernels, partitions, probabilistic functions or learned features.", "Gaussian processes produce posterior distributions under a kernel/likelihood; SVR uses epsilon-insensitive loss.", "Keep transforms inside folds; select kernel/objective; review data-size cost.", "Scaling, kernel validity and extrapolation are important.", "Kernel memory often O(n²); dense GP fit often O(n³); ensemble/neural work depends on members/epochs.", "Flexible relationships; GP may provide uncertainty.", "Expensive and extrapolation/uncertainty semantics vary.", "Numeric response and compatible feature representation.", "SVR score is not a calibrated uncertainty interval.", "Forecasting, ensembles", ref("https://scikit-learn.org/1.10/supervised_learning.html"), [
      method("Support Vector Regression", "algorithm family", "Fits an epsilon/nu-insensitive margin around regression function.", { aliases:["SVR", "NuSVR", "LinearSVR"], runtime_id:"svr", variants:"Kernel, C, epsilon/nu, gamma with conditions." }),
      method("Gaussian Process Regression", "algorithm", "Bayesian nonparametric regression with posterior predictive distribution.", { aliases:["GPR"], runtime_id:"gaussian_process_reg", cost:"O(n²) kernel memory and typically O(n³) factorization; guarded." }),
      method("Decision-tree and ensemble regression", "family", "Tree partitions and ensemble aggregation represent nonlinear effects.", { runtime_id:"random_forest_reg", implementation:"Tree, ExtraTrees, RandomForest, Gradient/Histogram Boosting, bagging/boosting and voting/stacking registrations are separate IDs." }),
      method("Spline and nonparametric regression", "family", "Uses flexible basis functions or local neighborhoods; smoothing/bandwidth controls complexity.", { implementation:"pyGAM, statsmodels and SciPy alternatives require individual compatibility review." }),
    ]),
  ]),
  S("clustering", "D", "Clustering", "Grouping methods depend on geometry, density, graph construction and cluster-shape assumptions.", [
    F("Partition and prototype methods", "K-Means optimizes centroids; medoid methods choose observed representatives; fuzzy methods output memberships.", "K-Means minimizes Σᵢ||xᵢ−μ_zᵢ||²; this objective is not universal to clustering.", "Choose representation, k, metric and initialization; optimize; evaluate reference labels only after fit.", "Euclidean compact groups suit K-Means; scale/outliers and initialization matter.", "Lloyd K-Means about O(nkp·iterations); pairwise methods can store O(n²).", "Simple scalable centroid baseline.", "Requires k and misses arbitrary shapes.", "Numeric rows; spherical methods normalize directions.", "Compare different seeds and inspect stability.", "Density and hierarchy", ref("https://scikit-learn.org/1.10/modules/clustering.html"), [
      method("K-Means", "algorithm", "Alternates centroid assignment and mean updates.", { runtime_id:"kmeans", variants:"k-means++/random, Lloyd/Elkan, n_init and tolerance." }),
      method("Mini-Batch K-Means", "algorithm variant", "Approximates centroid updates on small batches.", { runtime_id:"minibatch_kmeans" }),
      method("Bisecting K-Means", "algorithm variant", "Repeatedly splits a selected cluster with two-means subproblems.", { runtime_id:"bisecting_kmeans" }),
      method("K-Medoids", "algorithm", "Uses observed medoid and general dissimilarity.", { implementation:"sklearn-extra KMedoids; not installed/registered.", cost:"Distance matrix can require O(n²) storage." }),
      method("Spherical K-Means", "algorithm variant", "Uses normalized vectors and angular/cosine geometry.", { implementation:"Specialized implementation; not registered." }),
      method("BIRCH and BICO", "family", "BIRCH summarizes points in a CF-tree; BICO is a coreset/streaming approximation.", { runtime_id:"birch", implementation:"sklearn Birch registered; BICO is educational-only." }),
      method("Fuzzy C-Means", "algorithm", "Soft memberships minimize fuzzifier-weighted distances.", { implementation:"scikit-fuzzy cmeans; not installed/registered." }),
    ]),
    F("Hierarchy, density, graph and mixture methods", "Creates merge trees, density-connected regions, spectral partitions, graph communities or probabilistic components.", "DBSCAN uses ε-neighborhood/core density; Gaussian mixtures maximize likelihood by EM; definitions and objectives are distinct.", "Build distances, affinity or graph; apply method; expose noise and actual artifacts without invented distances.", "Metric, density and graph construction shape result; some require pairwise matrices.", "Pairwise methods may use O(n²) memory; DBSCAN worst-case can be quadratic.", "Can find non-centroid or nested structure.", "Parameter sensitivity and memory growth.", "Feature rows or graph edges according to method.", "DBSCAN's −1 label denotes noise; spectral clustering uses an affinity graph.", "Outlier detection and representation", ref("https://scikit-learn.org/1.10/modules/clustering.html"), [
      method("Agglomerative clustering", "algorithm", "Merges the closest clusters under linkage.", { runtime_id:"agglomerative", variants:"Ward, complete, average, single; Ward needs Euclidean." }),
      method("DBSCAN", "algorithm", "Density reachability with ε and minimum-points; sparse points are noise.", { runtime_id:"dbscan" }),
      method("OPTICS", "algorithm", "Orders rows to expose density clusters over varying radius.", { runtime_id:"optics", variants:"Xi or DBSCAN extraction." }),
      method("HDBSCAN", "algorithm", "Selects stable hierarchical density clusters over scales.", { runtime_id:"hdbscan" }),
      method("Spectral Clustering", "algorithm", "Clusters graph-Laplacian embedding.", { runtime_id:"spectral_clustering", cost:"Affinity storage/eigensolver may be expensive." }),
      method("Affinity Propagation", "algorithm", "Similarity message passing selects exemplars; not graph-community detection.", { runtime_id:"affinity_propagation", implementation:"scikit-learn AffinityPropagation.", cost:"Quadratic pairwise similarity storage." }),
      method("Mean Shift", "algorithm", "Moves centers toward kernel-density modes; cluster count is inferred.", { runtime_id:"mean_shift" }),
      method("Gaussian Mixture Model", "algorithm family", "Mixture likelihood gives soft component membership.", { aliases:["GMM"], runtime_id:"gaussian_mixture", variants:"Covariance and initialization; Bayesian mixture has priors." }),
      method("Louvain and Leiden", "graph algorithms", "Heuristically optimize graph community modularity; input graph matters.", { implementation:"NetworkX/igraph; MLBench has no graph-data contract." }),
      method("ROCK", "algorithm", "Link-based clustering for categorical objects.", { implementation:"Specialized implementations; not registered." }),
    ]),
  ]),
  S("representation", "E", "Dimensionality Reduction and Representation Learning", "Projection, factorization, manifold embedding and learned representations have different objectives.", [
    F("Linear factorization and projections", "Find subspaces for variance, reconstruction, independence, nonnegativity or response covariance.", "PCA maximizes centered projected variance/reconstruction; NMF approximates X≈WH with W,H≥0; PLS is supervised.", "Fit projection on training rows only; transform validation with learned parameters.", "Numeric matrix; NMF needs nonnegative input; component count is rank/data constrained.", "Dense PCA often O(min(np²,pn²)); truncated/randomized methods trade exactness.", "Compact reusable representations.", "Linear structure may miss nonlinear geometry; components can be unstable.", "Numeric dense/sparse matrix according to estimator.", "PCA is unsupervised; LDA and PLS use target information.", "Feature selection, manifold learning", ref("https://scikit-learn.org/1.10/modules/decomposition.html"), [
      method("PCA", "algorithm", "Orthogonal directions of maximal centered variance.", { runtime_id:"pca", variants:"Full, randomized, ARPACK/covariance solver where supported; whiten parameter." }),
      method("Incremental PCA", "algorithm variant", "Batch-updated PCA; estimator batching does not make parsing/preprocessing out-of-core.", { aliases:["IPCA"], runtime_id:"incremental_pca" }),
      method("Kernel PCA", "algorithm", "Eigenvectors of centered kernel matrix.", { runtime_id:"kernel_pca", cost:"Pairwise memory may be quadratic." }),
      method("Sparse PCA", "algorithm", "Sparse loadings under reconstruction objective.", { implementation:"sklearn SparsePCA exists; unregistered." }),
      method("SVD and Truncated SVD", "factorization/algorithm", "SVD is a factorization; TruncatedSVD extracts leading components without centering.", { aliases:["LSA"], runtime_id:"truncated_svd" }),
      method("ICA and FastICA", "algorithm family", "Finds statistically independent latent directions.", { runtime_id:"fast_ica", variants:"Whitening, contrast function, parallel/deflation." }),
      method("Factor Analysis", "algorithm", "Shared latent factors plus feature-specific noise.", { runtime_id:"factor_analysis", implementation:"scikit-learn FactorAnalysis." }),
      method("NMF and Dictionary Learning", "algorithm family", "Nonnegative factorization versus sparse codes over learned atoms.", { runtime_ids:["nmf", "dictionary_learning", "minibatch_dictionary_learning"], variants:"NMF divergence/solver/init and DictionaryLearning fit/transform algorithm plus optional mini-batch updates." }),
      method("Gaussian and Sparse Random Projection", "algorithm family", "Random maps approximately preserve pairwise distances with probabilistic dimension bounds.", { runtime_ids:["gaussian_random_projection", "sparse_random_projection"], implementation:"scikit-learn GaussianRandomProjection and SparseRandomProjection; each has a distinct stable runtime ID." }),
      method("LDA and PLS as supervised reduction", "method family", "Project using class separation or response covariance; not unsupervised PCA.", { runtime_id:"lda", status:"restricted", implementation:"LDA is registered only as a classifier; supervised PLS regression is available under its own regression ID." }),
    ]),
    F("Manifold embeddings and autoencoders", "Nonlinear methods preserve selected neighborhoods, geodesics, distances or reconstruction structure.", "t-SNE minimizes KL divergence between neighborhood distributions; UMAP optimizes a fuzzy-graph objective; objectives are not interchangeable.", "Choose metric/neighborhood; build graph/distance structure; optimize embedding; interpret only supported geometry.", "Axes/scale are generally not semantic; seed and neighborhood parameters matter.", "Many methods need neighbor/pairwise structures; t-SNE may be quadratic depending on solver.", "Visualize nonlinear local structure.", "2D separation is not proof of clusters or predictive value.", "Numeric rows and valid metric; image/network variants need their modality.", "Compare neighborhood preservation; do not infer causal or global distances from arbitrary embeddings.", "Clustering, SSL", ref("https://scikit-learn.org/1.10/modules/manifold.html"), [
      method("Isomap", "algorithm", "Graph geodesic approximation followed by MDS.", { runtime_id:"isomap", implementation:"scikit-learn Isomap." }),
      method("LLE", "algorithm family", "Preserves local linear reconstruction weights.", { aliases:["standard", "modified", "Hessian", "LTSA"], runtime_id:"locally_linear_embedding", implementation:"scikit-learn LocallyLinearEmbedding." }),
      method("t-SNE", "algorithm", "Nonconvex neighborhood-probability embedding.", { runtime_id:"tsne", variants:"Exact/Barnes-Hut, perplexity, rate and initialization." }),
      method("UMAP", "algorithm", "Fuzzy neighborhood graph embedding.", { implementation:"umap-learn UMAP; not installed/registered." }),
      method("PaCMAP and TriMap", "algorithm family", "Pair/triplet constraints preserve different neighborhood relations.", { implementation:"External research implementations; not integrated." }),
      method("Multidimensional Scaling", "algorithm family", "Coordinates approximate supplied dissimilarities under stress.", { aliases:["MDS"], implementation:"sklearn MDS unregistered; metric/nonmetric forms." }),
      method("Autoencoders", "neural representation family", "Encoder-decoder minimizes reconstruction or related objective.", { runtime_id:"linear_autoencoder", implementation:"MLBench registers a bounded numeric denoising autoencoder; deep variants are separate." }),
    ]),
  ]),
  S("anomaly", "F", "Anomaly and Novelty Detection", "Outlier detection on reference rows differs from predicting novel unseen observations.", [
    F("Statistical, covariance, distance and margin methods", "Estimate a reference distribution, neighborhood or boundary and score deviations.", "Score orientation and threshold are method-specific; a score is not automatically a probability.", "Fit on reference training rows; preserve score convention and fitted threshold; keep novelty path distinct.", "Scaling, contamination and reference population matter.", "Covariance may cost O(p³); kernels may need O(n²) memory.", "Classical interpretable baselines.", "Threshold conventions differ; scores cannot be compared raw across methods.", "Mostly numeric features under method metric assumptions.", "A high score may mean normal in one API and anomalous in another; normalize only through explicit contract.", "Density and isolation", ref("https://scikit-learn.org/1.10/modules/outlier_detection.html"), [
      method("Isolation Forest", "algorithm", "Random partitions isolate anomalies in fewer path steps.", { runtime_id:"isolation_forest" }),
      method("Local Outlier Factor", "algorithm", "Compares local density with neighboring densities.", { aliases:["LOF"], runtime_id:"local_outlier_factor", variants:"Transductive outlier versus novelty prediction are different contracts." }),
      method("One-Class SVM", "algorithm", "Fits a kernel boundary around reference observations.", { runtime_id:"one_class_svm", variants:"Kernel, nu and gamma." }),
      method("SGD One-Class SVM", "algorithm", "Stochastic linear one-class objective.", { runtime_id:"sgd_one_class_svm", implementation:"scikit-learn SGDOneClassSVM." }),
      method("Elliptic Envelope", "algorithm", "Robust covariance ellipsoid.", { runtime_id:"elliptic_envelope", implementation:"scikit-learn EllipticEnvelope." }),
      method("Distance/density anomaly methods", "family", "Neighbor distance or local probability density supplies score.", { aliases:["kNN detector", "kernel density"] }),
    ]),
    F("Specialized tabular, ensemble and deep methods", "Histogram, copula, feature subsets or learned reconstruction provide specialized anomaly scores.", "HBOS sums featurewise histogram rarity under independence; deep SVDD learns compact representation under one-class objective.", "Keep feature transforms inside training rows and report score/threshold semantics.", "Independence, stationarity, modality and representation assumptions vary.", "Feature bagging multiplies fits; neural training adds epochs and memory.", "Broader assumptions and data types.", "No universal anomaly score semantics.", "Tabular/time series/image according to method.", "Reconstruction error is a signal, not a calibrated probability.", "Forecast residuals and representation learning", ref("https://pyod.readthedocs.io/en/latest/pyod.models.tabular.html"), [
      method("HBOS", "algorithm", "Histogram rarity with independence approximation.", { implementation:"PyOD HBOS, not installed." }),
      method("COPOD", "algorithm", "Empirical copula tail score.", { implementation:"PyOD COPOD, not installed." }),
      method("ECOD", "algorithm", "Empirical distribution tail score.", { implementation:"PyOD ECOD, not installed." }),
      method("ABOD", "algorithm", "Angular variance among neighbors.", { implementation:"PyOD ABOD, not installed.", cost:"Brute-force forms grow rapidly with n and dimension." }),
      method("CBLOF and LODA", "algorithm family", "Cluster-size/distance scoring versus sparse projection histograms.", { implementation:"PyOD methods, not installed." }),
      method("Feature Bagging", "algorithm family", "Combines detectors trained on feature subsets.", { implementation:"PyOD FeatureBagging, not installed; multiplies fits." }),
      method("Autoencoder anomaly detection and Deep SVDD", "algorithm family", "Uses reconstruction or one-class neural representation scores.", { implementation:"Deep implementations; no MLBench adapter." }),
      method("Time-series anomaly detection", "application family", "Uses forecast residual, seasonality, change points or sequence scores.", { aliases:["change-point detection"] }),
    ]),
  ]),
  S("semi", "G", "Semi-Supervised Learning", "Uses labeled and unlabeled examples under explicit masks; withheld evaluation labels remain separate.", [
    F("Pseudo-label, graph and multi-view methods", "Adds inferred labels or propagates labels over a graph; the methods use different assumptions.", "Self-training iteratively adds selected pseudo-labels; graph methods impose label smoothness over sample similarities.", "Maintain original, inferred and evaluation labels separately; fit preprocessing within training partitions.", "Confidence/cluster assumptions, view separation and class balance matter.", "Repeated learner fit or graph affinity can multiply work and memory.", "Can use unlabeled examples.", "Errors can self-reinforce; transductive behavior differs from inductive prediction.", "Explicit labeled mask, unlabeled feature rows and task classes.", "Self-training adds selected high-confidence rows but those labels are predictions, not ground truth.", "Active learning and SSL", ref("https://scikit-learn.org/1.10/modules/semi_supervised.html"), [
      method("Self-Training", "algorithm", "Classifier iteratively adds selected pseudo-labels.", { runtime_id:"self_training", aliases:["pseudo-labeling"], variants:"Threshold or selected count, base learner." }),
      method("Label Propagation", "algorithm", "Propagates labels over similarity graph.", { runtime_id:"label_propagation", variants:"Kernel/graph and convergence." }),
      method("Label Spreading", "algorithm", "Normalized graph propagation with soft clamping.", { runtime_id:"label_spreading" }),
      method("Co-Training and Tri-Training", "algorithm family", "Co-training exchanges confident predictions across views; tri-training uses three learners.", { implementation:"Research methods; MLBench has no paired-view contract." }),
      method("Transductive SVM", "algorithm", "Uses unlabeled inputs in a transductive large-margin objective.", { aliases:["TSVM"], implementation:"Not an MLBench solver." }),
    ]),
    F("Consistency and deep semi-supervision", "Regularizes predictions across graph neighbors or perturbed views of unlabeled examples.", "FixMatch combines weak-view pseudo-label selection with strong-view consistency loss.", "Specify labeled mask, augmentation, threshold and step budget.", "Low-density separation and augmentation validity are often assumed.", "Deep approaches require many optimizer updates; graph construction may be quadratic.", "Uses unlabeled signal without true labels.", "Wrong augmentations or labels bias model.", "Modality-specific labeled/unlabeled data.", "Mean Teacher uses EMA targets; it is not the same as self-training classifier wrapper.", "Deep SSL and transfer", ref("https://doi.org/10.1145/279943.279962"), [
      method("Consistency Regularization", "method family", "Penalizes prediction changes across input perturbations.", { variants:"Mean Teacher, VAT, MixMatch, ReMixMatch and FixMatch." }),
      method("FixMatch", "algorithm", "Confidence-filtered weak pseudo-label plus strong-view training.", { implementation:"Deep framework method, not executable in MLBench." }),
      method("MixMatch and ReMixMatch", "algorithm family", "Mix pseudo-label and consistency objectives with method-specific distribution alignment."),
      method("Mean Teacher", "algorithm", "EMA teacher supplies consistency targets.", { implementation:"Deep method, not MLBench." }),
      method("Virtual Adversarial Training", "algorithm", "Regularizes local distributional smoothness under adversarial perturbation.", { aliases:["VAT"] }),
    ]),
  ]),
  S("self", "H", "Self-Supervised Learning", "Pretext objective, architecture and downstream evaluation are separate taxonomy levels.", [
    F("Contrastive and predictive learning", "Contrastive methods compare positive/negative views; predictive methods infer withheld or future structure.", "InfoNCE uses a log-softmax over a positive pair and negative examples; denominator/sampling change the objective.", "Construct modality-valid views; train encoder/objective; evaluate downstream task separately.", "Augmentations must preserve task information; negatives and batch policy matter.", "Deep training scales with model, views, epochs and batch memory.", "Learns features without human labels.", "False negatives or destructive transformations can harm features.", "Image, text, audio or sequences.", "SimCLR uses in-batch negatives; BYOL does not require explicit negatives.", "Transfer learning", ref("https://proceedings.mlr.press/v119/chen20j.html"), [
      method("SimCLR", "algorithm", "Two augmented views, projection head and contrastive objective.", { variants:"Augmentations, temperature, batch size." }),
      method("MoCo", "algorithm", "Momentum encoder and key queue provide contrastive references.", { aliases:["Momentum Contrast"] }),
      method("CPC", "algorithm", "Predicts future latent representations from context.", { aliases:["Contrastive Predictive Coding"] }),
      method("Representation evaluation and downstream tasks", "evaluation method", "Uses linear probes, fine-tuning or transfer tasks to assess learned representations; each protocol answers a different question."),
      method("Autoregressive pretraining", "objective family", "Factorizes sequence probability into next-token/step conditional predictions."),
    ]),
    F("Self-distillation and redundancy reduction", "Learns consistency without identical negative-pair mechanisms; methods differ in targets and collapse prevention.", "BYOL has online/target prediction; Barlow Twins penalizes cross-correlation from identity.", "Build view pairs; optimize method-specific teacher/student or correlation objective.", "Architecture, augmentation and collapse-avoidance assumptions are method-specific.", "High neural compute and memory.", "Can learn transferable representations without labels/negatives.", "Methods are not interchangeable merely because they use two views.", "Usually image/sequence and neural framework.", "Compare BYOL, SimSiam, Barlow Twins and VICReg by objective.", "Contrastive, masked modeling", ref("https://proceedings.mlr.press/v139/zbontar21a.html"), [
      method("BYOL", "algorithm", "EMA online/target bootstrap objective without explicit negative pairs.", { implementation:"Deep method, not MLBench executable." }),
      method("SimSiam", "algorithm", "Stop-gradient Siamese branches and predictor.", { implementation:"Research method." }),
      method("Barlow Twins", "algorithm", "Cross-correlation identity objective reduces redundancy.", { implementation:"Research method; not linear contrastive learning." }),
      method("VICReg", "algorithm", "Invariance, variance and covariance regularizers.", { implementation:"Research method." }),
      method("DINO and SwAV", "algorithm family", "Teacher/student self-distillation versus swapped cluster assignment.", { implementation:"Distinct deep-vision objectives." }),
    ]),
    F("Masked and reconstruction objectives", "Reconstructs masked/corrupted inputs or predicts hidden content.", "MAE uses asymmetric image encoder/decoder; denoising autoencoder reconstructs clean input from corruption.", "Mask/corrupt input; encode; reconstruct; test representation on separate task.", "Mask unit and target define information learned.", "Compute depends on token/patch size, model and epochs.", "Dense self-supervision.", "Reconstruction alone does not prove downstream utility.", "Image, text, audio or structured inputs under explicit masking.", "MAE is not MLBench's numeric denoising autoencoder.", "Autoregressive learning", ref("https://openaccess.thecvf.com/content/CVPR2022/papers/He_Masked_Autoencoders_Are_Scalable_Vision_Learners_CVPR_2022_paper.pdf"), [
      method("Masked Autoencoder", "algorithm", "Reconstructs masked image patches through asymmetric vision transformer.", { aliases:["MAE"], implementation:"Deep method, not MLBench executable." }),
      method("Denoising Autoencoder", "algorithm", "Maps corrupted input back to clean target.", { runtime_id:"linear_autoencoder", implementation:"Registered bounded numeric custom implementation; distinct from MAE." }),
      method("Masked Language Modeling", "objective", "Predicts selected masked tokens from surrounding context.", { aliases:["MLM", "BERT objective"] }),
    ]),
  ]),
  S("classification", "B", "Supervised Classification", "Predict discrete labels; decision, probability and class-order contracts differ.", [
    F("Linear and discriminant classifiers", "Linear rules score wᵀx+b; discriminant models specify class-conditional distributions.", "Logistic regression models log odds; LDA assumes shared class covariance; QDA permits class-specific covariance.", "Fit preprocessing and coefficients on training rows; obtain scores/probabilities; apply a declared decision rule.", "Class support, feature scaling and covariance assumptions matter.", "Dense linear methods often scale near O(iterations·n·p); covariance solvers add dimension-dependent costs.", "Fast baselines and interpretable coefficient structure.", "Linear boundaries can miss nonlinear structure; coefficients are not causal effects.", "Labeled rows and categorical target; numeric encoding for most methods.", "Compare logistic regression and LDA on shared stratified folds.", "SVM, Bayes, calibration", ref("https://scikit-learn.org/1.10/supervised_learning.html"), [
      method("Logistic Regression", "algorithm", "Discriminative linear classifier estimating class probabilities through a link.", { aliases:["logit", "LR"], runtime_id:"logistic_regression", implementation:"scikit-learn LogisticRegression (registered).", variants:"LBFGS, liblinear, Newton-family, SAG, SAGA where exposed; penalty compatibility is solver/version dependent.", objective:"Regularized negative log likelihood." }),
      method("RidgeClassifier and RidgeClassifierCV", "algorithm family", "Linear least-squares classification with L2 regularization; CV form selects alpha within the training partition.", { runtime_ids:["ridge_classifier", "ridge_classifier_cv"], implementation:"scikit-learn RidgeClassifier and RidgeClassifierCV; their native solver and cross-validation behavior are separate runtime configurations." }),
      method("Passive-Aggressive", "algorithm", "Online large-margin updates occur mainly on violated examples.", { aliases:["PassiveAggressiveClassifier", "PA"], variants:"Hinge/squared-hinge loss, aggressiveness, averaging." }),
      method("Perceptron", "algorithm", "Mistake-driven linear threshold learner; scores are not generally calibrated probabilities.", { runtime_id:"perceptron", implementation:"scikit-learn Perceptron (registered)." }),
      method("Linear Discriminant Analysis", "algorithm", "Gaussian class-conditional model with shared covariance; linear decision boundary.", { aliases:["LDA"], runtime_id:"lda", implementation:"scikit-learn LinearDiscriminantAnalysis (registered).", variants:"SVD, LSQR, eigen; shrinkage is solver-dependent." }),
      method("Quadratic Discriminant Analysis", "algorithm", "Class-specific covariance estimates yield quadratic boundaries.", { aliases:["QDA"], runtime_id:"qda", implementation:"scikit-learn QuadraticDiscriminantAnalysis (registered).", variants:"Regularization/covariance settings are API constrained." }),
    ]),
    F("Naive Bayes and Bayesian networks", "Naive Bayes combines class priors with feature likelihoods under conditional independence; Bayesian networks encode a directed dependency graph.", "p(y|x)∝p(y)∏ⱼp(xⱼ|y); smoothing adjusts sparse count estimates.", "Estimate priors and likelihoods on training partitions; combine log-likelihoods for numerical stability.", "Feature domain must match likelihood model; conditional independence is an approximation.", "Usually O(n·p) plus category/class storage.", "Fast and useful for sparse high-dimensional baselines.", "Independence assumptions and probability calibration can be poor.", "Categorical, binary, count or continuous features as required.", "MultinomialNB needs nonnegative counts; GaussianNB models continuous values.", "Logistic regression, probabilistic graphs", ref("https://scikit-learn.org/1.10/modules/naive_bayes.html"), [
      method("Gaussian Naive Bayes", "algorithm", "Per-class Gaussian likelihood with featurewise means and variances.", { aliases:["GaussianNB"], runtime_id:"naive_bayes" }),
      method("Multinomial Naive Bayes", "algorithm", "Class likelihood from nonnegative event counts.", { runtime_id:"multinomial_nb", variants:"Additive smoothing alpha and prior handling." }),
      method("Bernoulli Naive Bayes", "algorithm", "Binary feature-presence likelihood including absent-feature contributions.", { runtime_id:"bernoulli_nb" }),
      method("Categorical Naive Bayes", "algorithm", "Likelihoods over discrete integer-coded feature categories.", { aliases:["CategoricalNB"], runtime_id:"categorical_nb" }),
      method("Complement Naive Bayes", "algorithm", "Uses complement-class counts; often useful for imbalanced text.", { runtime_id:"complement_nb" }),
      method("Bayesian networks", "algorithm family", "Factorize a joint distribution with a DAG and conditional probability factors.", { implementation:"pomegranate/pgmpy and other libraries; none registered." }),
    ]),
    F("Decision trees and rules", "Tree induction recursively partitions feature space; split criterion and pruning distinguish methods.", "CART split reduces a criterion such as Gini or entropy; ID3 uses categorical information gain. These are different algorithms.", "Search splits; partition rows; stop under constraints; prune if defined; route future examples through tests.", "ID3 categorical semantics differ from numeric CART; feature/target rows must align.", "Greedy trees commonly sort candidate thresholds; worst-case and categorical costs vary.", "Readable local decisions and nonlinear regions.", "Unrestricted trees overfit; high-cardinality categorical splits can become wide.", "Labeled rows; categorical/numeric domain depends on algorithm.", "CART can threshold a numeric feature; ID3 branches over categories.", "Forests and boosting", ref("https://scikit-learn.org/1.10/modules/tree.html"), [
      method("ID3", "algorithm", "Categorical information-gain tree with multiway splits.", { runtime_id:"categorical_id3", implementation:"Custom MLBench categorical ID3; distinct from sklearn CART." }),
      method("C4.5 and J48", "algorithm", "Adds gain ratio, numeric thresholds and pruning to the ID3 lineage.", { implementation:"Weka J48 is a related implementation; not executable here." }),
      method("C5.0", "algorithm", "Commercial successor family with implementation-specific boosting/resource behavior.", { implementation:"C50 package; not in runtime." }),
      method("CART", "algorithm", "Binary recursive partitioning with numeric thresholds.", { runtime_id:"decision_tree_clf", implementation:"scikit-learn DecisionTreeClassifier (registered)." }),
      method("CHAID", "algorithm", "Uses chi-square tests for multiway splits.", { implementation:"R CHAID implementations; not registered." }),
      method("QUEST", "algorithm", "Statistical variable/split selection designed to reduce selection bias.", { implementation:"Research implementations; not registered." }),
      method("ExtraTreeClassifier", "algorithm", "Randomizes candidate thresholds in one tree.", { runtime_id:"extra_tree_clf", implementation:"scikit-learn ExtraTreeClassifier (registered)." }),
      method("Rule learning", "family", "Predicts through explicit if/then rules; RIPPER and RuleFit have distinct procedures.", { aliases:["RIPPER", "RuleFit"] }),
    ]),
    F("Neighbors, margins, Gaussian processes and neural classifiers", "Local geometry, separating margins, probabilistic functions and learned representations yield different score semantics.", "SVM, Gaussian-process and neural objectives depend on their kernels, likelihoods and losses.", "Choose representation/kernel/metric; fit only on training rows; align class labels for probabilities.", "Scaling, class support and kernel validity must be checked.", "Kernel SVM/GP can use O(n²) memory; neighbor prediction compares with stored data; neural cost depends on model/epochs.", "Flexible nonlinear boundaries and optional uncertainty.", "Scores are not necessarily calibrated; training can be costly.", "Labeled feature matrix under supported dense/sparse contract.", "Compare linear and RBF SVC on identical outer splits.", "Tree ensembles, calibration", ref("https://scikit-learn.org/1.10/supervised_learning.html"), [
      method("Support Vector Classifier", "algorithm", "Maximum-margin classifier with optional kernel-induced feature space.", { aliases:["SVC", "SVM"], runtime_id:"svm", implementation:"scikit-learn SVC (registered).", variants:"Linear, RBF, polynomial, sigmoid and bounded precomputed mode; C/gamma/degree are parameters.", cost:"Kernel work/memory can grow quadratically; MLBench guards apply." }),
      method("Linear SVC", "algorithm", "Linear margin classifier with specialized linear solvers.", { aliases:["LinearSVC"], runtime_id:"linear_svc", variants:"Hinge/squared hinge, penalty/dual compatibility." }),
      method("Gaussian Process Classifier", "algorithm", "Prior over latent functions mapped to classes by a likelihood.", { aliases:["GPC"], runtime_id:"gaussian_process_clf", cost:"Kernel matrices scale O(n²) memory; guarded." }),
      method("Nearest-neighbor classifiers", "family", "Assigns labels using local distances and a vote/weighting rule.", { aliases:["KNN", "KNeighborsClassifier"], runtime_id:"knn", variants:"Metric, k, weights, search algorithm." }),
      method("Neural classifiers", "architecture family", "Learn nonlinear features and scores through stacked trainable layers.", { aliases:["MLP", "CNN", "Transformer"], runtime_id:"mlp_clf", implementation:"sklearn MLP is registered; deep CNN/Transformer methods are educational-only." }),
    ]),
    F("Ensembles and imbalance", "Bagging, boosting, voting and stacking combine models by distinct sampling, stagewise, aggregation or meta-learning procedures.", "Bagging aggregates bootstrap fits; boosting adds stages; stacking trains a meta-estimator from out-of-fold base predictions.", "Keep base preprocessing and meta-features within training folds; validate composition and account nested fits.", "Base estimator and class-order compatibility; stacking needs feasible inner CV.", "Fit count multiplies with members and inner folds; artifacts retain fitted estimators.", "Can reduce variance or combine complementary biases.", "Leakage risk and multiplied cost.", "Labeled rows and validated estimator composition.", "Compare Random Forest and Gradient Boosting as distinct methods.", "Single learners, cost-sensitive methods", ref("https://scikit-learn.org/1.10/modules/ensemble.html"), [
      method("Random Forest", "algorithm", "Bootstrap trees with feature subsampling and aggregation.", { runtime_id:"random_forest_clf" }),
      method("Extra Trees", "algorithm", "Ensemble of highly randomized trees.", { runtime_id:"extra_trees_clf" }),
      method("Bagging", "algorithm", "Fits base models on sampled data and aggregates.", { runtime_id:"bagging_clf" }),
      method("AdaBoost", "algorithm", "Sequentially reweights examples or residual-like targets per variant.", { runtime_id:"adaboost_clf", variants:"Estimator, loss/algorithm by version, rate and count." }),
      method("Gradient Boosting", "algorithm", "Stagewise functional gradient steps reduce a differentiable loss.", { runtime_id:"gradient_boosting_clf", variants:"Loss, rate, subsampling and tree structure." }),
      method("XGBoost", "library implementation", "Regularized gradient tree boosting.", { implementation:"XGBoost XGBClassifier; not installed or registered.", variants:"Booster, objective, tree method and regularization.", references:ref("https://xgboost.readthedocs.io/en/stable/python/python_api.html") }),
      method("LightGBM", "library implementation", "Histogram gradient boosting with leaf-wise tree growth.", { implementation:"LightGBM LGBMClassifier; not installed or registered.", variants:"Objective, leaves, bins, boosting mode.", references:ref("https://lightgbm.readthedocs.io/en/latest/Parameters.html") }),
      method("CatBoost", "library implementation", "Boosting implementation with ordered categorical processing options.", { implementation:"CatBoostClassifier; not installed or registered.", variants:"Loss, boosting, depth and categorical handling.", references:ref("https://catboost.ai/docs/en/concepts/algorithm-main-stages") }),
      method("Voting and Stacking", "ensemble families", "Voting aggregates; stacking learns a meta-model from cross-fitted outputs.", { runtime_id:"voting_clf", implementation:"Voting and Stacking adapters exist; composition is structured configuration." }),
      method("Imbalanced-learning methods", "family", "Sampling, class costs and specialized objectives address prevalence through different mechanisms.", { aliases:["SMOTE", "RUSBoost", "class weighting"], implementation:"imbalanced-learn is not installed; sampling must remain fold-local." }),
    ]),
  ]),
].sort((a, b) => a.letter.localeCompare(b.letter)));

const supervisedFamilyTargets = Object.freeze({
  "Decision Trees": "Decision trees and rules",
  "Rule-Based Learning": "Decision trees and rules",
  "Linear Classifiers": "Linear and discriminant classifiers",
  "Bayesian Classifiers": "Naive Bayes and Bayesian networks",
  "Instance-Based and Prototype Learning": "Neighbors, margins, Gaussian processes and neural classifiers",
  "Support Vector Methods": "Neighbors, margins, Gaussian processes and neural classifiers",
  "Ensemble Learning": "Ensembles and imbalance",
  "Imbalanced Learning": "Ensembles and imbalance",
  "Neural Classifiers": "Neighbors, margins, Gaussian processes and neural classifiers",
  "Linear and Sparse Regression": "Linear, polynomial and regularized regression",
  "Linear and Generalized Least Squares": "Linear, polynomial and regularized regression",
  "Linear and Latent-Component Regression": "Linear, polynomial and regularized regression",
  "Linear, Polynomial and Spline Regression": "Linear, polynomial and regularized regression",
  "Generalized Linear Models": "Robust, Bayesian and generalized linear regression",
  "Generalized Linear and Additive Models": "Robust, Bayesian and generalized linear regression",
  "Robust Regression": "Robust, Bayesian and generalized linear regression",
  "Gaussian Process and Spatial Regression": "Kernel, tree, Gaussian-process and neural regression",
  "Local and Nonparametric Regression": "Kernel, tree, Gaussian-process and neural regression",
});

const supervisedSourceAliases = Object.freeze({
  clf_c45: Object.freeze(["C4.5 and J48"]),
  clf_c50: Object.freeze(["C5.0"]),
  clf_xgboost: Object.freeze(["XGBoost"]),
  clf_lightgbm: Object.freeze(["LightGBM"]),
  clf_catboost: Object.freeze(["CatBoost"]),
  reg_wls: Object.freeze(["Weighted Least Squares"]),
  reg_gls: Object.freeze(["Generalized Least Squares"]),
  clf_passive_aggressive: Object.freeze(["Passive-Aggressive"]),
});

export const encyclopediaSections = Object.freeze(baseEncyclopediaSections.map((section) => {
  if (!new Set(["classification", "regression"]).has(section.id)) return section;
  const articles = supervisedEducationalArticles.filter((item) => item.category === section.id);
  const groups = section.groups.map((group) => {
    const additions = articles.filter((item) => supervisedFamilyTargets[item.family] === group.name);
    if (!additions.length) return group;
    const entries = [...group.entries];
    for (const item of additions) {
      const acceptedNames = new Set([item.name, ...(supervisedSourceAliases[item.id] || [])]);
      const legacySources = entries.filter((entry) => acceptedNames.has(entry.name)).map((entry) => Object.freeze({
        ...entry, originalFamily: group.name, originalSection: section.title, originalSectionId: section.id, originalLetter: section.letter,
      }));
      const record = Object.freeze({
        name: item.name, kind: "algorithm", description: item.definition, aliases: [],
        runtime_id: null, runtime_ids: [], implementation: item.implementations.join(" "),
        variants: item.options.map((value) => value.name).join("; "), objective: item.objective,
        cost: item.complexity, support_status: item.support_status,
        library_availability: "External or research implementations only; no executable MLBench record.",
        references: item.references, article: item, legacySources: Object.freeze(legacySources),
      });
      const remainingEntries = entries.filter((entry) => !acceptedNames.has(entry.name));
      remainingEntries.push(record);
      entries.splice(0, entries.length, ...remainingEntries);
    }
    return Object.freeze({ ...group, entries: Object.freeze(entries) });
  });
  const attachedFamilies = new Set(groups.flatMap((group) => supervisedEducationalArticles
    .filter((item) => item.category === section.id && supervisedFamilyTargets[item.family] === group.name)
    .map((item) => item.family)));
  const extraFamilies = [...new Set(articles.map((item) => item.family).filter((family) => !attachedFamilies.has(family)))].map((family) => Object.freeze({
    name: family,
    discipline: "Educational-only supervised learning",
    purpose: `Independent educational articles for ${family}; these entries do not add executable registry algorithms.`,
    math: "See each article for its method-specific formulation and symbols.",
    process: "Each article gives method-specific training and prediction steps.",
    assumptions: "See the individual method record; assumptions are not shared across estimators.",
    complexity: "See each method record; cost depends on its implementation and data dimensions.",
    strengths: "See individual articles.", limits: "See individual articles.", inputs: "Method-specific; see each article.",
    example: "See each independent article.", related: "Classification, regression, validation and optimization.",
    references: Object.freeze([]),
    entries: Object.freeze(articles.filter((item) => item.family === family).map((item) => Object.freeze({
      name: item.name, kind: "algorithm", description: item.definition, aliases: [], runtime_id: null, runtime_ids: [],
      implementation: item.implementations.join(" "), variants: item.options.map((value) => value.name).join("; "),
      objective: item.objective, cost: item.complexity, support_status: item.support_status,
      library_availability: "External or research implementations only; no executable MLBench record.",
      references: item.references, article: item,
    }))),
  }));
  return Object.freeze({ ...section, groups: Object.freeze([...groups, ...extraFamilies]) });
}));

export const learningPaths = Object.freeze([
  { id:"foundations-to-modeling", title:"Foundations to a supervised model", level:"Beginner → intermediate", steps:[["Probability, inference and information","Entropy and mutual information"],["Linear and discriminant classifiers","Logistic Regression"],["Splitting, uncertainty and fair comparisons","Nested cross-validation"],["Metrics, thresholds and calibration","Classification metrics"]], description:"Connect probability and objectives to a classifier, leakage-safe validation and metric interpretation." },
  { id:"unsupervised-discovery", title:"Unsupervised structure discovery", level:"Beginner → advanced", steps:[["Partition and prototype methods","K-Means"],["Hierarchy, density, graph and mixture methods","DBSCAN"],["Linear factorization and projections","PCA"],["Statistical, covariance, distance and margin methods","Isolation Forest"]], description:"Compare partition and density assumptions, then inspect embeddings and anomaly-score meaning." },
  { id:"reinforcement-control", title:"Reinforcement learning and control", level:"Intermediate → advanced", steps:[["MDPs, dynamic programming and bandits","Markov Decision Process"],["MDPs, dynamic programming and bandits","Q-Learning"],["Deep, policy-gradient, continuous and offline RL","DDPG, TD3 and SAC"],["Splitting, uncertainty and fair comparisons","Reproducibility and fair benchmarking"]], description:"Study reward, state/action assumptions, policy learning and reproducible evaluation." },
  { id:"deep-generative", title:"Deep and generative learning", level:"Intermediate → advanced", steps:[["Neural computation and optimization","Forward propagation and backpropagation"],["Generative models and objectives","Variational Autoencoders"],["Generative models and objectives","Diffusion models"],["Contrastive and predictive learning","SimCLR"]], description:"Relate optimization and representation objectives to likelihood, adversarial and score-based generation." },
  { id:"responsible-deployment", title:"Evaluation, explanation and deployment", level:"Intermediate → advanced", steps:[["Splitting, uncertainty and fair comparisons","Group-aware and temporal validation"],["Explanations and feature effects","SHAP and LIME"],["Fairness, uncertainty, privacy and robustness","Fairness, bias and responsible evaluation"],["Lifecycle, versioning and serialization","Model deployment and monitoring"]], description:"Follow data isolation through interpretation, governance, monitoring and reproducibility." },
]);

export const comparisonGuides = Object.freeze([
  { title:"Decision-tree families", columns:["Method", "Split structure", "Data assumptions", "Pruning / complexity"], rows:[["ID3", "Categorical multiway", "Categories; continuous values need an explicit discretization step", "Information gain; high-cardinality bias is possible"],["CART", "Binary numeric or categorical tests", "Numeric thresholds supported", "Cost-complexity pruning is available"],["C4.5 / J48", "Threshold and multiway lineage", "Mixed domains in implementations such as Weka", "Gain ratio and pruning; no MLBench executable adapter"],["CHAID", "Statistical multiway", "Often categorical or binned predictors", "Chi-square based; not registered"]] },
  { title:"Clustering assumptions", columns:["Method", "Cluster shape", "Requires k", "Noise / density"], rows:[["K-Means", "Compact centroid-based", "Yes", "No explicit noise class"],["DBSCAN", "Density-connected, arbitrary shape", "No", "Marks noise; sensitive to scale and density"],["Agglomerative", "Hierarchy from linkage", "Usually a cut/count", "No universal noise semantics"],["Affinity Propagation", "Exemplar messages", "No", "Similarity and preference control exemplar count"]] },
  { title:"Self-supervised representation objectives", columns:["Method", "Positive signal", "Explicit negatives", "Main caveat"], rows:[["SimCLR", "Two augmented views", "Yes, usually in-batch", "Batch and augmentation choices matter"],["BYOL", "Online/target prediction", "No", "Teacher/target and collapse behavior matter"],["Barlow Twins", "Cross-correlation identity", "No", "Redundancy reduction objective"],["MAE", "Masked patch reconstruction", "No", "Reconstruction objective is distinct from contrastive learning"]] },
  { title:"Validation estimands", columns:["Protocol", "What is held out", "Time-aware", "Primary interpretation"], rows:[["K-fold CV", "Each fold once", "No", "Fold metrics and pooled OOF answer different summaries"],["Group CV", "Groups", "Not inherently", "Prevents group overlap"],["Forward chaining", "Future blocks", "Yes", "Estimates future-facing performance"],["Nested CV", "Outer test fold plus inner selection", "Only with a time-aware outer design", "Separates model selection from outer evaluation"]] },
]);
export const encyclopediaCounts = Object.freeze({
  sections: encyclopediaSections.length,
  families: encyclopediaSections.reduce((count, item) => count + item.groups.length, 0),
  topics: encyclopediaSections.reduce((count, item) => count + item.groups.reduce((n, group) => n + group.entries.length, 0), 0),
});

export function matchesEncyclopediaType(entry, selected) {
  if (!selected) return true;
  const kind = String(entry?.kind || "").toLowerCase();
  if (selected === "algorithm") return /algorithm|estimator|regression model/.test(kind);
  if (selected === "algorithm family") return kind.includes("family");
  if (selected === "algorithm implementation") return kind.includes("implementation");
  if (selected === "method") return /method|optimizer|search|metric|objective|optimization|procedure|pattern-mining|factorization|attribution|diagnostic/.test(kind);
  if (selected === "concept") return /concept|framework|setting|taxonomy|problem|field|risk|privacy|security|principle|task|paradigm|component|architecture|system|data issue|interoperability/.test(kind);
  if (selected === "evaluation family") return /evaluation|metric|aggregation|uncertainty|curve/.test(kind);
  if (selected === "workflow") return /workflow|procedure|system|engineering|serving|lifecycle/.test(kind);
  return kind === selected;
}

export function encyclopediaSearchText(section, group, entry, relatedRecords = []) {
  return [section.letter, section.title, section.summary, group.name, group.discipline, group.purpose, group.math,
    group.process, group.assumptions, group.complexity, group.strengths, group.limits, group.inputs, group.example,
    group.related, entry.name, entry.kind, entry.description, entry.aliases.join(" "), entry.implementation,
    entry.variants, entry.objective, entry.cost, entry.support_status, entry.library_availability,
    ...(entry.legacySources || []).flatMap((source) => [source.name, source.kind, source.description, source.aliases?.join(" "),
      source.variants, source.objective, source.implementation, source.library_availability, source.cost, ...(source.references || [])]),
    ...relatedRecords.flatMap((source) => [source.name, source.explanation, source.implementation, source.reason, ...(source.references || [])]),
    ...(entry.article ? [entry.article.definition, entry.article.formulation, entry.article.symbols,
      entry.article.training, entry.article.prediction, entry.article.preprocessing, entry.article.evaluation,
      ...entry.article.options.flatMap((item) => [item.name, item.category, item.operation, item.compatibility, item.availability])] : [])].join(" ").toLowerCase();
}
