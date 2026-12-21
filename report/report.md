<div class="title" markdown="1">

# Learning to Hop: Proximal Policy Optimization on MuJoCo Hopper-v4

Reinforcement Learning — Semester Project Report

**Group members:** [ Muhammad Abdullah Saleem, 465574] · [ Muhammad Omar Farooq, 461846] . [ Muhammad Ahsan, 417651]

December 2026

</div>

<div style="height:50px"></div>

![One of our trained agents (seed 4) during its first second. The camera follows the robot.](../results/figures/agent_filmstrip.png)

**Abstract.** We train a one-legged simulated robot, Gymnasium's `Hopper-v4`, to hop forward using Proximal Policy Optimization (PPO) implemented from scratch in PyTorch. After one million environment steps the agents reach an average return of 2740 ± 938 over five random seeds, against 17.5 for random actions, in line with published PPO results. Two of the five agents hop for the full episode almost without fail; the others move just as fast but fall earlier, and this difference in survival explains nearly all the variance between runs. Across 32 training runs we find that the learning rate is the most sensitive hyperparameter, that the clip range mainly affects learning speed, and that observation and reward normalisation, contrary to our expectation, was not needed on this task. The trained agents tolerate changes of about ±5 % in gravity, mass or friction but lose roughly half their return at +10 % gravity. The same code with the same settings also learns Walker2d-v4 (4593 ± 251) and HalfCheetah-v4 (2081 ± 557).

<div class="pagebreak"></div>

# 1. Introduction

## 1.1 The environment

`Hopper-v4` is a planar one-legged robot simulated with the MuJoCo physics engine [3] and distributed with Gymnasium [4]. It is based on the hopper of Erez et al. [13]. The robot has four rigid bodies (torso, thigh, leg and foot, with a total mass of 15.8 kg) connected by three hinge joints, each driven by a motor. An episode starts with the robot standing upright, with a small random perturbation of at most 0.005 on every position and velocity.

| | |
|---|---|
| **Observation** (11 real numbers) | height of the torso; angle of the torso; angles of the thigh, leg and foot joints; horizontal and vertical velocity of the torso; the four angular velocities |
| **Action** (3 real numbers in $[-1, 1]$) | torque applied at the thigh, leg and foot joints |
| **Reward** per step | $r_t = 1 + \dot{x}_t - 0.001\,\lVert a_t \rVert^2$: a bonus of 1 for staying upright, plus the forward velocity of the torso, minus a small penalty on torque |
| **Termination** | the robot "falls": torso height below 0.7 m, torso angle beyond ±0.2 rad, or any state variable beyond ±100 |
| **Truncation** | after 1000 steps (8 s of simulated time; one step is 0.008 s) |

The observation deliberately omits the horizontal position, so the policy cannot memorise where it is; it has to produce a periodic gait from the joint state alone.

## 1.2 Why this environment, and what makes it hard

We chose the Hopper for three reasons.

**It is a real control problem in a small package.** The robot is *underactuated*: there are six degrees of freedom (horizontal position, height, torso angle and three joints) but only three motors. The torso angle is not controlled by any motor directly; it can only be influenced through the reaction of the leg against the ground. The robot is also statically unstable, like an inverted pendulum, and the narrow healthy range of ±0.2 rad (about 11°) means that a small mistake ends the episode.

**The reward sets speed against survival.** Every step the robot stays up pays 1 plus its forward velocity, so a good gait at 2.5 m/s is worth about 3.5 per step and 3500 per episode. Moving faster raises the reward immediately, but leaning further forward also makes a fall more likely, and a fall forfeits everything that would have followed. An agent can therefore settle for a fast gait that falls after a few seconds. This is exactly where our runs differ from each other (Section 3.1).

**It is cheap enough to study properly.** The requirements ask for convergence, sensitivity and robustness analyses. Those need many training runs: deep RL results on these tasks vary strongly between random seeds [12], so a single run per setting proves little. All our training had to run on a laptop CPU (4 cores, no GPU). One million steps of Hopper take about 27 minutes per run on this machine with seven runs sharing the processor, which let us train 32 runs. Harder tasks such as Humanoid are usually trained for about ten times as many steps, which would have left room for only a handful of runs and no real analysis.

Other difficulties are shared by all MuJoCo locomotion tasks: actions are continuous, contact with the ground makes the dynamics discontinuous, and the reward for a good gait only appears after several hundred coordinated actions.

## 1.3 Problem statement

The task is a Markov decision process with states $s_t \in \mathbb{R}^{11}$, actions $a_t \in [-1,1]^3$ and the reward above. We look for parameters $\theta$ of a stochastic policy $\pi_\theta(a \mid s)$ that maximise the expected discounted return

$$J(\theta) = \mathbb{E}_{\pi_\theta}\left[\sum_{t=0}^{T} \gamma^t r_t\right], \qquad \gamma = 0.99 .$$

Performance is reported as the *undiscounted* episodic return $\sum_t r_t$, the standard metric for this benchmark. We want to know (i) how fast and how reliably the return improves, (ii) how far above a random policy the agent gets, (iii) how strongly the result depends on hyperparameters, and (iv) whether the learned gait survives changes to the robot and its surroundings.

## 1.4 Choice of algorithm

The action space decides most of the question. **DQN and Double DQN** need a maximum over actions, which is only available for a finite action set. Discretising three torques into, say, 11 levels each gives 1331 actions and throws away fine control, so value-based methods are a poor fit. **REINFORCE** handles continuous actions but uses complete-episode returns, whose variance is very high for 1000-step episodes. That leaves the **actor-critic** family:

| Method | Strength | Weakness for this project |
|---|---|---|
| A2C | simple | one gradient step per batch of data: sample-inefficient (733 ± 377 on Hopper after 1M steps in [10]) |
| DDPG / TD3 / SAC | off-policy, very sample-efficient | one gradient step per environment step (our PPO makes 0.16), on larger networks and batches, plus more machinery (replay buffer, target networks, twin critics): too slow for a multi-seed study on a CPU |
| **PPO** | stable, few hyperparameters, several epochs of updates per batch, cheap per step | on-policy, so less sample-efficient than SAC/TD3 |

We chose **PPO** [1]. Our binding constraint is computation, not samples: simulation is cheap, and PPO's low cost per step is what makes a multi-seed study possible on a laptop. PPO's central idea is also easy to state and to analyse: improve the policy as much as the collected data can justify, and no more.

We implemented the algorithm ourselves in PyTorch instead of calling a library, so that every component (advantage estimation, clipping, normalisation, handling of time limits) is visible in under 800 lines of code and can be switched off for ablations.

# 2. Methodology

## 2.1 PPO in brief

Policy-gradient methods increase the probability of actions that turned out better than expected. "Better than expected" is measured by the advantage $A(s,a) = Q(s,a) - V(s)$. A plain policy-gradient step uses each batch of data once and has no safeguard against a step so large that the new policy behaves very differently from the one that collected the data, in which case the estimate no longer holds and performance can collapse.

PPO reuses each batch for several epochs and guards against destructive steps by *clipping*. With the probability ratio $\rho_t(\theta) = \pi_\theta(a_t \mid s_t) / \pi_{\theta_{\text{old}}}(a_t \mid s_t)$, it maximises

$$L^{\text{CLIP}}(\theta) = \mathbb{E}_t\left[\min\left(\rho_t(\theta)\,\hat{A}_t,\; \text{clip}\left(\rho_t(\theta),\, 1-\epsilon,\, 1+\epsilon\right)\hat{A}_t\right)\right].$$

Once an action's probability has changed by more than a factor $1 \pm \epsilon$ in the direction the advantage favours, the gradient for that sample becomes zero: there is no incentive to move further from the data-collecting policy.

**Advantage estimation.** We use Generalised Advantage Estimation [2]. With the one-step TD error $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$,

$$\hat{A}_t = \sum_{l \ge 0} (\gamma\lambda)^l\, \delta_{t+l}, \qquad \hat{R}_t = \hat{A}_t + V(s_t).$$

$\lambda = 0$ gives the low-variance but biased one-step estimate, $\lambda = 1$ the unbiased but noisy Monte-Carlo estimate; we use $\lambda = 0.95$. $\hat{R}_t$ is the regression target of the critic.

**Total loss.** The critic $V_\phi$ is trained by regression and both networks are updated together with Adam:

$$L(\theta, \phi) = -L^{\text{CLIP}}(\theta) + c_v\, \tfrac{1}{2}\,\mathbb{E}_t\left[\left(\hat{R}_t - V_\phi(s_t)\right)^2\right] - c_e\, \mathcal{H}\left[\pi_\theta\right].$$

## 2.2 Networks

The actor and the critic are separate multilayer perceptrons, each with two hidden layers of 64 tanh units (10,119 parameters in total).

* **Actor:** $11 \to 64 \to 64 \to 3$, outputs the mean $\mu_\theta(s)$ of a diagonal Gaussian. The log standard deviation is a separate learned vector of three numbers, independent of the state and initialised to 0 (so $\sigma = 1$). Actions are sampled from $\mathcal{N}(\mu_\theta(s), \sigma^2)$ and clipped to $[-1, 1]$ before they are sent to the simulator.
* **Critic:** $11 \to 64 \to 64 \to 1$, outputs $V_\phi(s)$.
* **Initialisation:** orthogonal weights with gain $\sqrt{2}$ in hidden layers, 1 for the value output and 0.01 for the policy output, so that the initial policy mean is close to zero for every state.

Separate networks prevent the value loss, whose gradients are much larger, from disturbing the features the policy depends on [6].

## 2.3 Implementation details that matter

Besides the clipped objective, practical PPO implementations contain a number of "details" which several studies [5, 6, 7] found to account for much of the algorithm's performance. We implemented the following ones, and test the first two with an ablation in Section 3.3.

* **Observation normalisation.** The 11 observations have very different scales (joint angles of about ±1 rad, angular velocities of ±10 rad/s). Each is standardised with a running mean and standard deviation and clipped to ±10. The statistics are updated only during training rollouts and are stored with the model.
* **Reward scaling.** Rewards are divided by the running standard deviation of the discounted return. This keeps the critic's targets at a scale of about one throughout training, although real returns grow from 20 to 3500. The scaling never changes the sign of a reward.
* **Correct handling of the time limit.** An episode that stops at 1000 steps did not end because the robot failed. Treating that as a terminal state would teach the critic that hopping perfectly for 1000 steps leads to zero future reward. When an episode is truncated we therefore add the bootstrapped value $\gamma V_\phi(s_{\text{final}})$ to the last reward [11]. Real falls are treated as terminal.
* **Advantage normalisation** to zero mean and unit variance within each minibatch.
* **Linear learning-rate decay** to zero over training, **gradient-norm clipping** at 0.5, and Adam with $\epsilon = 10^{-5}$.
* **Parallel environments.** Eight environments are stepped together so the policy network processes eight observations per call. Each update therefore uses $8 \times 256 = 2048$ transitions, the same amount of data as the common single-environment setting.

## 2.4 Pseudocode

```
Algorithm 1   PPO as implemented in ppo_mujoco/train.py

Inputs: N environments, rollout length T, epochs K, minibatch size M,
        clip range eps, discount gamma, GAE parameter lambda, learning rate alpha_0
Initialise actor pi_theta, critic V_phi, running statistics of observations and returns

for update = 1, ..., U  where U = total_steps / (N*T):
    alpha <- alpha_0 * (1 - (update - 1) / U)                  # linear decay

    # 1. Collect N*T transitions with the current policy
    for t = 1, ..., T (in all N environments):
        normalise s_t;  sample a_t ~ N(mu_theta(s_t), sigma^2)
        store s_t, a_t, log pi_theta(a_t|s_t), V_phi(s_t)
        execute clip(a_t, -1, 1);  observe r_t, s_{t+1};  scale r_t
        if episode was truncated by the time limit:  r_t <- r_t + gamma * V_phi(s_final)
        d_t <- 1 if the episode ended (fall or time limit) else 0;  reset ended environments

    # 2. Advantages and value targets (backwards in time)
    for t = T, ..., 1:
        delta_t <- r_t + gamma * (1 - d_t) * V_phi(s_{t+1}) - V_phi(s_t)
        A_t     <- delta_t + gamma * lambda * (1 - d_t) * A_{t+1}
        R_t     <- A_t + V_phi(s_t)

    # 3. K epochs of minibatch gradient descent on the same data
    for epoch = 1, ..., K:
        shuffle the N*T transitions
        for each minibatch B of size M:
            A_hat <- (A - mean_B(A)) / std_B(A)
            rho   <- exp(log pi_theta(a|s) - log pi_old(a|s))
            L_pi  <- - mean_B( min(rho * A_hat, clip(rho, 1 - eps, 1 + eps) * A_hat) )
            L_V   <- 0.5 * mean_B( (R - V_phi(s))^2 )
            Adam step on  L_pi + c_v * L_V - c_e * H[pi_theta],  gradient norm clipped to 0.5

    every 20 updates: evaluate the deterministic policy a = mu_theta(s) for 10 episodes
```

## 2.5 Training and evaluation pipeline

**Training.** Every run lasts 1,000,000 environment steps (488 updates of 2048 transitions; 999,424 steps exactly), the usual budget for this benchmark. Each run is one single-threaded process; seven run in parallel on the laptop. One run takes about 27 minutes.

**What is logged.** Every training episode (return and length), and after every update the policy loss, value loss, entropy, approximate KL divergence between the old and new policy, the fraction of samples affected by clipping, and the explained variance of the critic.

**Evaluation protocol.** Training returns come from the exploring, stochastic policy, so they understate what the agent has learned. Every 20 updates (40,960 steps) training pauses and the *deterministic* policy (the Gaussian mean, no sampling) is run for 10 complete episodes in separate environments with frozen normalisation statistics. After training, the final policy is evaluated for 30 episodes with seeds never used before. Unless stated otherwise, "return" below means this final evaluation.

**Seeds and statistics.** The main configuration is trained with 5 seeds, every other configuration with 3. We report the mean ± one sample standard deviation *across seeds*. We report the final policy of every run, including the bad ones; we do not select the best checkpoint or the best seed.

**Benchmark.** A policy that samples each torque uniformly from $[-1, 1]$, evaluated for 100 episodes.

## 2.6 Hyperparameters

The defaults are the standard PPO settings for MuJoCo [1, 7]. They were fixed before any experiment was run and were not tuned on Hopper.

| Hyperparameter | Value | | Hyperparameter | Value |
|---|---|---|---|---|
| Total time steps | 1,000,000 | | Discount $\gamma$ | 0.99 |
| Parallel environments $N$ | 8 | | GAE $\lambda$ | 0.95 |
| Rollout length $T$ | 256 | | Clip range $\epsilon$ | 0.2 |
| Batch per update $N \cdot T$ | 2048 | | Value coefficient $c_v$ | 0.5 |
| Epochs per update $K$ | 10 | | Entropy coefficient $c_e$ | 0 |
| Minibatch size $M$ | 64 | | Max gradient norm | 0.5 |
| Learning rate $\alpha_0$ | $3 \times 10^{-4}$, linear decay to 0 | | Hidden layers | 2 × 64, tanh |
| Optimiser | Adam ($\epsilon = 10^{-5}$) | | Observation / reward normalisation | on / on |

## 2.7 Experiments

| Study | What is varied | Runs |
|---|---|---|
| Baseline | nothing (defaults above) | 5 seeds |
| Learning rate | $\alpha_0 \in \{3\times10^{-5},\ 10^{-4},\ 3\times10^{-4},\ 10^{-3},\ 3\times10^{-3}\}$ | 3 seeds each |
| Clip range | $\epsilon \in \{0.05,\ 0.2,\ 0.5\}$ | 3 seeds each |
| Normalisation ablation | observation and reward normalisation switched off | 3 seeds |
| Robustness | trained baseline agents tested under changed gravity, mass, friction, sensor noise and actuator noise (no retraining) | 5 agents × 39 conditions × 10 episodes |
| Scalability | same code and hyperparameters on `Walker2d-v4` and `HalfCheetah-v4` | 3 seeds each |

In total 32 training runs of one million steps each. In the sweeps, the default value is represented by baseline seeds 0–2 so that every setting is compared on the same number of seeds.

# 3. Results

## 3.1 Convergence

![**Figure 1.** Learning curves of the baseline on Hopper-v4. Thin lines are the five seeds, the thick line is their mean and the band is ± one standard deviation across seeds. (a) Average return of the training episodes, in bins of 20,480 steps. (b) Return of the deterministic policy, evaluated every 40,960 steps. (c) Length of those evaluation episodes.](../results/figures/learning_curve.png)

<div class="caption" markdown="1">**Table 1.** Evaluation return of the baseline during training (10 episodes per seed and checkpoint).</div>

{{table: convergence.md}}

**How quickly does it converge?** The mean evaluation return rises from 91 (untrained) to 1677 after 205k steps and 2599 after 410k steps, which is 93 % of the value at the end; the remaining 590k steps add only about 200. Individual runs reach a return of 1000 after a median of 205k steps (all five seeds), 2000 after 246k steps and 3000 after 348k steps (four of five seeds in both cases).

**The shape of learning is a step, not a ramp.** Panel (c) explains panel (b). The agents first learn to move forward at over 2 m/s while still falling after 250 to 350 steps, which gives a return of roughly 700 to 1200. The return then jumps as soon as the gait becomes stable enough to last the whole episode: seed 2 goes from 906 to 3187 between two consecutive evaluations (164k to 205k steps), seed 4 from 1177 to 2735 (287k to 328k steps). How long a run stays in the "fast but falling" stage differs greatly: seed 3 passes through it between two evaluations, seed 0 stays there from about 80k to 740k steps.

**How stable is it?** Not uniformly, and the average curve hides this.

* Seeds 2 and 4 converge in the proper sense. Over the last 20 % of training the evaluation return of seed 4 varies by a standard deviation of only 12 between checkpoints.
* Seed 1 reaches 3133 after 287k steps and then fluctuates between 2700 and 3330 for the rest of training.
* Seed 3 finds a full-length gait early (2895 at 123k steps), loses it at the very next evaluation (1558), spends most of the following 500k steps between 1300 and 2200 and recovers only partly (2738 at the end). The clipped objective limits how far one update can move the policy, but it does not guarantee that performance never decreases.
* Seed 0 never leaves the falling stage within the budget. It was still improving when training ended (its best checkpoint, 1867, came at 860k steps).

![**Figure 2.** Training diagnostics of the five baseline runs (smoothed over 5 updates; mean and ± one standard deviation across seeds, for the value loss in log space).](../results/figures/training_diagnostics.png)

**Loss curves (Figure 2).** The value loss falls by three orders of magnitude in the first 50k steps and the critic's explained variance reaches 0.99 within about 50k steps, so the advantage estimates are reliable long before the policy is good. The later spikes in the value loss occur when a policy first survives much longer than before and produces returns the critic has never seen. The approximate KL divergence between consecutive policies stays near 0.01 and 13 to 15 % of the samples are clipped during the middle of training: the clipping is active, but the policy changes in small, controlled steps. The policy entropy falls steadily from 4.26 nats (standard deviation 1 in each action dimension) to about 0.3 (standard deviation 0.24 to 0.35), so the agent reduces its own exploration noise without an entropy penalty. The policy loss is not a measure of progress in PPO: it is the surrogate improvement on the current batch and is roughly constant while learning proceeds.

One caveat: KL, clip fraction and policy loss all go to zero at the end because the learning rate is annealed to zero. The flat ends of the learning curves are therefore partly imposed by the schedule and are not proof that the policies could not improve further.

## 3.2 Reward maximisation against the random benchmark

<div class="caption" markdown="1">**Table 2.** Final policies on Hopper-v4 (30 evaluation episodes each, deterministic policy). For single seeds, ± is the standard deviation over episodes; in the last row it is the standard deviation of the five seed means.</div>

{{table: main_results.md}}

A random policy falls after 22 steps on average and collects a return of 17.5. The trained agents average **2740 ± 938**, about 157 times as much; even the worst of the five (seed 0, 1282) is 73 times better than random. The untrained network scores 91, more than random actions, because its near-zero torques let the robot stand for about 100 steps before it tips over.

Table 2 shows where the differences between seeds come from. All five agents move at nearly the same speed, 2.3 to 2.7 m/s. What separates them is survival: the agents of seeds 2 and 4 complete 59 of 60 episodes, the agent of seed 0 none. Since every surviving step is worth about 3.5, episode length decides the return. A return near 3500 to 3600 corresponds to hopping at about 2.5 m/s for the full 8 seconds, a distance of roughly 20 m.

## 3.3 Hyperparameter sensitivity

A warning applies to this whole section. With three seeds per setting and a standard deviation across seeds of about 1000, the mean of a setting is uncertain by roughly ±600. Differences smaller than that should not be read as real.

### Learning rate

![**Figure 3.** Effect of the initial learning rate (three seeds per value). (a) Evaluation return during training. (b) Final return; coloured dots are individual seeds, bars are ± one standard deviation.](../results/figures/lr_sensitivity.png)

<div class="caption" markdown="1">**Table 3.** Learning-rate sweep. "Average return during training" is the mean of all 25 periodic evaluations of a run and rewards fast learners. "Steps to reach" gives the median over the seeds that reached the threshold, and how many did. The last two columns are averages over all updates.</div>

{{table: learning_rate.md}}

The learning rate is the most influential hyperparameter we tested. Over a range of 100×, the mean final return varies by a factor of almost three, with an inverted-U shape.

* **Too large ($3\times10^{-3}$, $10^{-3}$).** The last two columns of Table 3 show what goes wrong. At $3\times10^{-3}$ the policy moves by a KL divergence of 0.27 per update, about 30 times more than with the default, and 63 % of all samples hit the clipping boundary. Two of three runs never get past a return of 700. Clipping removes the gradient of samples that are already outside the allowed range, but the remaining samples keep moving the shared network weights, so clipping alone does not keep the new policy close to the old one when the step size is large.
* **Too small ($3\times10^{-5}$).** Updates are about eight times smaller than with the default (KL 0.001, 1 % clipped). Learning is stable but slow, and only one of three runs reaches 2000 within the budget.
* **In between ($10^{-4}$ and $3\times10^{-4}$).** $10^{-4}$ gave the best mean (2980) and, more notably, was the only setting in which all three seeds ended above 2500. The default $3\times10^{-4}$ learns fastest at first (two seeds reach 2000 within 290k steps) but one seed stays at 1282. The difference between the two means (443) is within the noise; the lower spread of $10^{-4}$ is suggestive, and would need more seeds to confirm.

### Clip range

![**Figure 4.** Effect of the clip range ε (three seeds per value).](../results/figures/clip_sensitivity.png)

<div class="caption" markdown="1">**Table 4.** Clip-range sweep (columns as in Table 3).</div>

{{table: clip_range.md}}

A tenfold change of ε in either direction leaves the final return within noise (2069 to 2537). What ε changes is the speed of learning. With ε = 0.05 the policy is allowed to move so little per update (KL 0.001) that reaching a return of 1000 takes 492k steps instead of 205k, and the average return during training is 1262 against 2200. With ε = 0.5 the policy is allowed much larger changes: updates are seven times larger than with the default (KL 0.066), and the learning curve is more erratic without being better in the end. PPO is thus far less sensitive to ε than to the learning rate, and the default of 0.2 is a reasonable middle.

### Ablation: observation and reward normalisation

![**Figure 5.** Baseline with and without observation and reward normalisation (three seeds each; thin lines are individual seeds).](../results/figures/normalization_ablation.png)

<div class="caption" markdown="1">**Table 5.** Normalisation ablation. "Late fluctuation" is the standard deviation of the evaluation return between checkpoints of the same run during the second half of training, averaged over seeds.</div>

{{table: normalization.md}}

We expected this ablation to fail, because normalisation is widely reported as essential for PPO on MuJoCo [5, 6]. It did not: without any normalisation the final return is 2953 ± 1059, not distinguishable from the 2537 ± 1146 of the default, and all three seeds reached 2000. The logs suggest why Hopper is forgiving:

* The raw observations are already well scaled. The running standard deviations of the 11 features recorded by a baseline run lie between 0.09 and 5.1, so standardising them changes little.
* Without reward scaling the value loss is about 30,000 times larger (median 13 against 0.0004), yet the critic still explains 95 % of the variance of the returns. The gradient-norm clipping bounds every update, Adam is insensitive to the overall scale of the loss, and the separate actor network is not disturbed by the critic's large gradients.

Normalisation does appear to buy smoother training: without it the evaluation return swings by 643 between checkpoints in the second half of training, against 234 with it, and Figure 5 shows runs dropping from 3500 to below 1500 and back. We therefore keep it as the default, but on this task we cannot claim that it improves the final result. We tested this only on Hopper; Section 3.5 does not tell us whether Walker2d or HalfCheetah would also train without it.

## 3.4 Robustness to changes in the environment

The five baseline agents were tested, without retraining, under 39 conditions in which one property of the environment was changed. Each value in Figure 6 and Table 6 is the mean over 5 agents × 10 episodes.

![**Figure 6.** Return of the trained agents when one factor differs from the training condition (dotted vertical line). Thin lines are the five individual agents, the band is ± one standard deviation across agents.](../results/figures/robustness.png)

<div class="caption" markdown="1">**Table 6.** Robustness of the baseline agents. "% of nominal" is relative to the same agents in the unchanged environment.</div>

{{table: robustness.md}}

**Physics: the agents tolerate about ±5 %, and less in the "harder" direction.** A 5 % change of friction in either direction costs at most 10 % of the return, but ±10 % already costs about 40 % and ±25 % most of it. For gravity and mass the response is strongly asymmetric. A lighter robot or weaker gravity is handled well down to −25 % (96 to 111 % of the nominal return; a robot that is 10 % lighter even scores slightly higher, mainly because it falls less often). In the other direction a mere +10 % halves the return for gravity (48 %) and costs a third for mass (64 %), and at +25 % both are near 20 %. A plausible reason is that the motors' torque limits stay the same while the load grows, so the learned push-off no longer produces the flight phase the gait was timed for; we did not test this explanation directly. Halving gravity, mass or friction breaks the gait as well.

**Noise: degradation is gradual.** Actuator noise with a standard deviation of 0.2, a tenth of the full torque range, costs only 9 %. This is consistent with how the agents were trained: their own exploration noise had a standard deviation of 0.24 to 0.35 at the end of training, so they have always acted under noise of this size. Sensor noise is less well tolerated: a standard deviation of 0.1 feature standard deviations costs 24 %, and 0.2 costs 56 %. Sensor noise was never present during training.

In every condition the agents remain far better than random actions (the lowest mean return, 260, is still 15 times the random benchmark), but this mostly reflects that they stay upright for 100 to 150 steps before falling. The practical conclusion is that these policies are specialists. They exploit the exact dynamics of the simulator they were trained in and generalise only to its immediate neighbourhood.

## 3.5 Scalability: the same algorithm on other robots

To see whether the implementation is specific to Hopper, we trained it with identical hyperparameters and no code changes on two larger robots, each with 17 observations and 6 actions: `Walker2d-v4` (two legs, can fall) and `HalfCheetah-v4` (cannot fall; reward is forward speed minus control cost).

![**Figure 7.** The same code and hyperparameters on three environments (three seeds each). The dotted line is the score that CleanRL [8] reports for its PPO after 1M steps.](../results/figures/other_envs.png)

<div class="caption" markdown="1">**Table 7.** Final deterministic evaluation return after 1M steps, with the random benchmark and two published PPO results for reference (see Section 3.6 for how those were measured).</div>

{{table: other_envs.md}}

The algorithm transfers without tuning. On Walker2d the three agents reach 4593 ± 251, walk at 3.5 to 4.1 m/s and complete 81 of 90 evaluation episodes; this is the most consistent result of the whole project. On HalfCheetah the return reaches 2081 ± 557, and one of the three runs is still improving at the end of training. That is far above random (−291) but well below what tuned PPO achieves on this task (5819 in [10]): HalfCheetah is known to prefer different PPO settings, and the defaults we kept for comparability are not good ones for it.

## 3.6 Comparison with existing solutions

<div class="caption" markdown="1">**Table 8.** Hopper after 1M steps: our result and published results. Rows marked † report the standard deviation over evaluation episodes of a single trained model, not over seeds.</div>

| Implementation | Algorithm | Environment | Return | Measured as |
|---|---|---|---|---|
| **Ours** (5 seeds) | PPO | Hopper-v4 | **2740 ± 938** | deterministic policy, 30 episodes per seed |
| **Ours** (5 seeds) | PPO | Hopper-v4 | **2560 ± 750** | last 100 training episodes (stochastic policy) |
| CleanRL [8] (3 seeds) | PPO | Hopper-v4 | 2383 ± 272 | training episodes (stochastic policy) |
| SB3 RL Zoo [10] † | PPO, tuned | Hopper-v3 | 2410 ± 10 | evaluation of one trained model |
| SB3 RL Zoo [10] † | A2C | Hopper-v3 | 733 ± 377 | evaluation of one trained model |
| SB3 RL Zoo [10] † | SAC | Hopper-v3 | 2326 ± 1130 | evaluation of one trained model |
| SB3 RL Zoo [10] † | TRPO | Hopper-v3 | 3618 ± 357 | evaluation of one trained model |
| SB3 RL Zoo [10] † | TD3 | Hopper-v3 | 3606 ± 4 | evaluation of one trained model |
| SB3 RL Zoo [10] † | TQC | Hopper-v3 | 3754 ± 8 | evaluation of one trained model |

The Gymnasium documentation describes the task but gives no reference scores, so we compare with two widely used open-source libraries. Hopper-v3 and Hopper-v4 define the same task; they differ in the MuJoCo bindings and version, so numbers are comparable but not identical.

* **Against other PPO implementations, our result is on par.** Measured the same way as CleanRL (training episodes), we obtain 2560 ± 750 against their 2383 ± 272; the difference is well inside our seed variance. Our from-scratch implementation therefore reproduces the established performance of PPO on this task. On Walker2d and HalfCheetah our training-episode returns (3523 ± 512 and 1929 ± 473) are above CleanRL's (2288 ± 572 and 1443 ± 46). Our code differs from CleanRL's in, among other things, bootstrapping at the time limit and using eight environments; we did not isolate which difference, if any, is responsible, and with three seeds each the gap may partly be chance.
* **Against other algorithms, PPO is mid-table on average, but its best runs are not.** TD3, TQC and TRPO are reported at 3600 to 3750. Our two best seeds (3529 and 3585) are at that level, which suggests that about 3500 to 3700 is what a stable gait is worth in this environment and that the algorithms differ mainly in how reliably they find it within 1M steps. Our mean is lower because two of five seeds did not.

# 4. Discussion

## 4.1 Challenges

**Computation.** Everything ran on a four-core laptop without a GPU. Our first version trained at a few hundred steps per second. Profiling showed that the simulator was not the bottleneck: most time went into PyTorch's per-call overhead on very small networks. Writing the Gaussian log-density by hand instead of using `torch.distributions`, and using the fused Adam implementation, cut the cost of a gradient step by about a third without changing the algorithm. The larger gain came from running seven single-threaded training processes side by side. All 32 runs then took 2 hours 13 minutes.

**Variance between seeds.** This was the hardest part of the analysis, not of the implementation. With identical code and hyperparameters, final returns range from 1282 to 3585. Had we trained one seed per setting, we could have "shown" almost anything, for example that a learning rate of $3\times10^{-5}$ (one seed at 3289) beats the default (one seed at 1282). Three to five seeds are the minimum for an honest picture, and for several comparisons in Section 3.3 they are still too few to separate the settings.

**Episode boundaries.** Distinguishing a fall (terminal) from the time limit (not terminal) requires keeping the last observation of a truncated episode before the environment resets, and bootstrapping from it. This is easy to get wrong silently, because training still works when it is wrong, only worse.

**Choosing what to report.** Training returns (noisy policy), the best checkpoint and the best seed each tell a more flattering story than the final deterministic policy averaged over all seeds. We fixed the protocol before looking at results.

## 4.2 Insights

1. **On Hopper, return is survival.** Every trained agent hops at about 2.5 m/s. The return is decided by whether the gait lasts 300 steps or 1000, and progress arrives as a jump when it finally does.
2. **PPO limits the size of policy updates, not their consequences.** Seed 3 lost a working gait between two evaluations although its updates were as small as any other run's (KL about 0.01). Near a fall boundary, a small change of the policy can cause a large change of the return.
3. **The learning rate matters more than the clip range.** Clipping bounded the update size only when the learning rate was already reasonable; at $3\times10^{-3}$ the KL divergence was 30 times the default despite the same ε.
4. **A common piece of advice did not hold here.** Normalising observations and rewards made training smoother but not better on Hopper. It is worth testing such "essential" details on the task at hand.
5. **High return is not robustness.** An agent that completes every episode at a return of 3500 loses half of it when gravity rises by 10 %.

## 4.3 Potential improvements

* **Robustness.** Train with domain randomisation: sample gravity, mass and friction anew in each episode, and add sensor noise, so that the policy cannot rely on one exact set of dynamics. Our `make_env` function already exposes the required parameters.
* **Reliability across seeds.** Keep the best checkpoint according to the periodic evaluation instead of the last one (the best checkpoints of seeds 3 and 0 scored 3172 and 1867, against 2506 and 1282 for their final policies; a fair test would re-evaluate the selected checkpoint on fresh episodes), stop an update early when the KL divergence exceeds a target, or restart runs that are still in the falling stage after a fixed budget.
* **Learning rate.** The sweep suggests trying values between $10^{-4}$ and $3\times10^{-4}$ with more seeds.
* **Statistics.** Ten seeds per setting would turn several "suggestive" differences into conclusions.
* **Longer training and other algorithms.** Several runs were still improving at 1M steps. An off-policy method such as TD3 or SAC [14, 15] should reach a stable gait with fewer samples, at a much higher computational cost per step.
* **Per-task tuning** for HalfCheetah, where the default PPO settings are clearly not the best.

# 5. Conclusion

We implemented PPO from scratch and used it to teach the MuJoCo Hopper to hop. After one million steps the agents reach a return of 2740 ± 938 over five seeds, against 17.5 for random actions, which matches published PPO results; the same code and settings also solve Walker2d (4593 ± 251) and make good progress on HalfCheetah.

The lessons we take from the project are less about the algorithm's equations than about evaluating it:

* A learning curve averaged over seeds hides that individual runs either find a stable gait or do not. Two of our five agents are essentially perfect, one never stopped falling.
* The learning rate has to be in the right range; within it, PPO is forgiving about its other settings, including two we expected to matter (clip range, normalisation).
* A policy that maximises reward in one simulator is tuned to that simulator. Ours tolerate roughly ±5 % changes in the physics. Robustness has to be trained for; it does not come with a high return.
* Conclusions in deep RL need several seeds and a fixed evaluation protocol. Many of the effects we could have reported from single runs disappeared once we had three.

# References

1. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. *Proximal Policy Optimization Algorithms.* arXiv:1707.06347, 2017.
2. J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel. *High-Dimensional Continuous Control Using Generalized Advantage Estimation.* ICLR, 2016.
3. E. Todorov, T. Erez, Y. Tassa. *MuJoCo: A physics engine for model-based control.* IROS, 2012.
4. M. Towers et al. *Gymnasium: A Standard Interface for Reinforcement Learning Environments.* arXiv:2407.17032, 2024. Hopper documentation: gymnasium.farama.org/environments/mujoco/hopper
5. L. Engstrom, A. Ilyas, S. Santurkar, D. Tsipras, F. Janoos, L. Rudolph, A. Madry. *Implementation Matters in Deep Policy Gradients: A Case Study on PPO and TRPO.* ICLR, 2020.
6. M. Andrychowicz et al. *What Matters for On-Policy Deep Actor-Critic Methods? A Large-Scale Study.* ICLR, 2021.
7. S. Huang, R. F. J. Dossa, A. Raffin, A. Kanervisto, W. Wang. *The 37 Implementation Details of Proximal Policy Optimization.* ICLR Blog Track, 2022.
8. S. Huang et al. *CleanRL: High-quality Single-file Implementations of Deep Reinforcement Learning Algorithms.* JMLR 23(274), 2022. PPO benchmark: docs.cleanrl.dev/rl-algorithms/ppo
9. A. Raffin, A. Hill, A. Gleave, A. Kanervisto, M. Ernestus, N. Dormann. *Stable-Baselines3: Reliable Reinforcement Learning Implementations.* JMLR 22(268), 2021.
10. A. Raffin. *RL Baselines3 Zoo* (benchmark.md). github.com/DLR-RM/rl-baselines3-zoo, 2020.
11. F. Pardo, A. Tavakoli, V. Levdik, P. Kormushev. *Time Limits in Reinforcement Learning.* ICML, 2018.
12. P. Henderson, R. Islam, P. Bachman, J. Pineau, D. Precup, D. Meger. *Deep Reinforcement Learning that Matters.* AAAI, 2018.
13. T. Erez, Y. Tassa, E. Todorov. *Infinite-Horizon Model Predictive Control for Periodic Tasks with Contacts.* Robotics: Science and Systems, 2011.
14. T. Haarnoja, A. Zhou, P. Abbeel, S. Levine. *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor.* ICML, 2018.
15. S. Fujimoto, H. van Hoof, D. Meger. *Addressing Function Approximation Error in Actor-Critic Methods.* ICML, 2018.

# Appendix: reproducing the results

The submitted code contains the algorithm (`ppo_mujoco/`), the experiment definitions and analysis scripts (`experiments/`), the raw logs and trained models of all 32 runs (`results/runs/`), and the generated figures and tables. The numbers quoted in this report come from `results/summary.json`, the tables in `results/tables/` and the per-run `eval.csv` logs. `README.md` gives the commands; in short:

```
python -m experiments.run_all --workers 7       # train all 32 runs (about 2.2 hours)
python -m experiments.random_baseline           # random-action benchmark
python -m experiments.robustness                # 39 perturbed conditions
python -m experiments.make_figures              # figures, tables, summary.json
python report/build_report.py                   # this PDF
```

Software: Python 3.14, PyTorch 2.16 (CPU), Gymnasium 1.4.0, MuJoCo 4.2.0. Hardware: Intel Core i7-8650U laptop (4 cores, 8 threads), no GPU.
