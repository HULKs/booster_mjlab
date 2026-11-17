# Local changes: motor realism, velocity control, arm ownership, and ball/standup tasks

## 1. Scope and provenance

This document specifies the **net local changes after `b57b56764d43e6a865db20dfcd22698c6035fe9b`**, the excluded tip of Philipp's PR #11. It describes the resulting behavior, not every intermediate experiment.

**Snapshot:** branch `velocity-arm-control`, HEAD `31bc137` (`WIP: Checkpoint before velocity arm-control variants`), including the uncommitted arm-control implementation. The showcase branch remains at `159f398`; local `main` is `0b5c879`. Comparing only against local `main` would omit most motor and velocity changes covered here.

The recipes, equations, values, layouts, and state machines below are sufficient to reimplement **these changes** without reading their implementation files. They assume an existing MuJoCo/mjlab/RSL-RL environment and the baseline K1 model/assets; they are not a replacement for the simulator, robot geometry, or motion datasets. Exact trained weights and mesh geometry cannot be regenerated from a prose specification. Required artifacts and compatibility boundaries are identified explicitly.

### Attribution: do not count inherited PR work as ours

Already present at the excluded baseline:

- The directional torque-speed limiting framework, implicit position actuators, `BoosterEntity`, and the physics-step force-range updater. Tracking tasks already used this framework; velocity tasks did not.
- The optimizer configuration refactor and Muon support, upstream AMP/WGAN changes, and removal of the old discriminator minibatch-standard-deviation input.
- Eight-decimal ONNX metadata formatting.
- Simplified head/foot collision meshes and removal of the old head-1 collision geom from the shared XML.
- Removal of the custom terrain-collision assignment from velocity, and the terrain-boundary timeout.
- The existing Viser recording implementation and much of the base locomotion reward/domain-randomization machinery.

Our local additions include **activating torque-speed limits for velocity**, optional polynomial curves, calibration/delay changes, reduced-action policies, mixed exploration, new rewards/curricula/disturbances, new task families, compatibility fixes, and viewer controls. A commit title such as “Update K1 collision meshes” is not an accurate description of the remaining diff after the rebase: relative to this baseline, the shared XML delta is a trunk site and corrected comments.

### Reading guide

| Need | Read |
|---|---|
| Motor/controller changes | [3. Motors](#3-motor-calibration-and-torque-speed-model) |
| Simulator safety and capacities | [4. Safety](#4-safety-terminations-and-contact-configuration) |
| Deployment inputs, outputs, clock, distribution | [5. Policy contract](#5-velocity-policy-and-deployment-contract) |
| Locomotion rewards, command curriculum, pushes | [6. Velocity behavior](#6-velocity-rewards-curricula-and-disturbances) |
| External/intermittent arm control | [7. Arms](#7-new-arm-control-training-variants) |
| Receiving and trapping balls | [8. Interception](#8-ball-interception) |
| Receive/clear/pass/shoot behavior | [9. Ball control](#9-ballcontrol-receive-clear-pass-shoot) |
| Recovery policy and historical physics | [10. Standup](#10-standup-and-showcase-compatibility) |
| Play controls, retry scripts, tooling | [11. Operations](#11-viewer-and-operational-changes) |
| Reproduction and checkpoint selection | [12. Reproduction](#12-reproduction-and-migration) |
| Evidence and unresolved issues | [13. Validation](#13-validation-and-limitations) |
| Implementation locations | [14. Source map](#14-source-coverage-map) |

**Terminology:** PPO is the learning algorithm; AMP adds an imitation discriminator/style reward; DA is left/right data augmentation; Muon is an optimizer. Gaussian/Beta describe the actor's action distribution, not whether AMP is enabled.

## 2. Units, clocks, and shared conventions

Unless stated otherwise:

- Joint angles: radians; angular velocities: rad/s; output-shaft torque: Nm.
- Positions: meters; linear velocities: m/s; force: N.
- Physics timestep: **0.005 s**; decimation: **4**; policy timestep `dt`: **0.02 s**, or **50 Hz**.
- A PPO iteration collects **24 policy steps**. Curriculum “iteration” means `common_step_counter / 24`, not number of environments or total transitions across all environments. Checkpoint filenames/logged iteration indices are not the authoritative clock.
- RewardManager integrates rates: `R_task = dt * sum(weight_i * term_i)`. An event payout must divide by `dt` inside its term to avoid an unintended timestep factor.
- Runtime quaternions use MuJoCo's `wxyz`; the referenced motion pickle uses `xyzw` root rotations. Do not exchange them unchanged.

### Different clocks have different jobs

| Clock | Purpose | Reset/freeze behavior |
|---|---|---|
| `common_step_counter` | Global curriculum progress and entropy schedule | Restored from checkpoint; pinned by the play Progress control |
| Per-environment episode step count | Head sweep timing and ball impact/separation timers | Cleared only for reset environments |
| Gait phase | Accumulated stepping phase | Updated once per policy action; zeroed standing/reset |
| Arm phase counter | Move/hold/return/cooldown sequencing | Counts policy calls; independent of curriculum clock |
| Wall-clock monotonic time | Expiry of the temporary GUI push arrow | One real second |

The relevant environment lifecycle is:

1. Process raw policy actions once.
2. For each of four physics substeps: apply targets, write entity data/torque limits, step physics, update scene/sensors.
3. Increment episode and common counters; evaluate terminations, rewards, and metrics.
4. Run step/interval events on terminal states, **before automatic resets**.
5. Reset selected worlds; forward the simulator; update commands; sense; construct/cache the next observations.

Reward-time derived poses/velocities may be one physics substep old. The ball outcome tracker therefore reads free-joint translation velocity directly from `qvel`. Standup's disabled-action matching deliberately reads the **cached pre-action observation**, not a newly generated noisy observation.

## 3. Motor calibration and torque-speed model

### 3.1 Shared motor constants versus velocity-only experimental peaks

There are three distinct quantities: the old baseline motor cap, the revised shared nominal cap, and the velocity-only polynomial peak. **Do not rebuild policy action scales from the polynomial peak.**

| Joint group | Baseline cap | Shared nominal cap | Velocity polynomial peak | `Kp` | `Kd` | Armature | Shared action scale |
|---|---:|---:|---:|---:|---:|---:|---:|
| Knee, E6416 | 112 | **70** | **56.1** | 80 | 4 | 0.095625 | **0.21875** |
| Hip pitch, E6408 | 68 | **60** | **69.1** | 80 | 4 | 0.0478125 | **0.1875** |
| Hip roll, E4315 | 76 | **50** | **54.0** | 80 | 4 | 0.0339552 | **0.15625** |
| Hip yaw, E4310 | 38.3 | 38.3 | **36.9** | 80 | 4 | 0.0282528 | 0.1196875 |
| Serial ankle pitch/roll | 38.3 | 38.3 | **36.9** | 50 | 2 | 0.0565056 | 0.1915 |
| Parallel ankle A/B drive | 38.3 | 38.3 | **36.9** | 25 | 1 | 0.0282528 | 0.383 |
| Shoulder/elbow, R14 | 14 | 14 | Linear envelope, peak 14 | 10 | 1 | 0.001 | 0.35 |
| Head, HT4438 | 6 | 6 | Linear envelope, peak 6 | **10** | **1** | 0.001 | **0.15** |

Torque columns are Nm. `Kp`/`Kd` are joint position/velocity feedback gains. Shared head gains changed from **4 / 0.25** to **10 / 1**; the other gains/armatures in the table provide unchanged context.

The inherited scale rule remains:

```text
scale_j = 0.25 * shared_nominal_effort_j / stiffness_j
policy_target_j = raw_action_j * scale_j + default_position_j - encoder_bias_j
```

For example, the velocity knee now has a physical peak of 56.1 Nm but retains action scale `0.25 * 70 / 80 = 0.21875`, not `0.25 * 56.1 / 80`. The shared calibration change did change the older knee scale from 0.35 to 0.21875; the later polynomial change intentionally did not change it again.

**Scope:** velocity uses the new polynomial/linear speed-dependent bounds. Ball tasks use the revised shared constants with ordinary fixed-cap position actuators. Standup has task-local historical constants and fixed caps; see section 10. A shared configuration file is not evidence that every task uses the same actuator model.

### 3.2 Actuator delay

Shared delay changed from **2–8** to **1–4 physics steps**, retaining hold probability **0.3**. At 0.005 s this is nominally **5–20 ms**, rather than 10–40 ms. The hold probability governs reuse of the delay selection; this is not a new probability of dropping the whole policy action.

The change applies to serial and parallel robots and derived ball tasks. Restored standup intentionally keeps **2–8 steps**. The polynomial conversion preserves the selected delay settings, gains, armatures, and action scales.

### 3.3 What was missing in velocity

The baseline had the torque-speed implementation, but velocity instantiated ordinary `EntityCfg` / `MotorPositionActuatorCfg` objects without the startup initializer. Consequently, velocity had fixed limits despite the presence of `torque_speed.py`.

To activate it without losing existing robot settings:

1. Obtain a fresh ordinary robot configuration.
2. Copy all articulation and actuator dataclass fields. Convert each actuator to `BoosterPositionActuatorCfg`; attach a polynomial only to the mapped leg groups.
3. For mapped groups set actuator `effort_limit = coefficient[0]`, without changing the shared motor object or action-scale dictionary.
4. Copy the robot configuration into `BoosterEntityCfg`.
5. Register `initialize_torque_speed_limits` as a **startup** event requiring the `actuator_forcerange` model field.
6. Bind local joint indices separately from global actuator/control indices. Before each physics step, write per-world force bounds through the current model bridge.
7. Repeat the conversion when the parallel factory replaces the serial robot. Merely wrapping the serial factory is insufficient.

The updater must use the current `model.actuator_forcerange` storage, not cache a tensor that model-field expansion may replace. That bridge behavior and the directional braking rule are inherited; the velocity wiring and polynomial extension are local.

### 3.4 Polynomial definitions — all coefficients

These are user-supplied fits for **gearbox-output RPM and output Nm**, not motor-rotor RPM. Define:

```text
rpm = abs(joint_velocity_rad_s) * 30 / pi
u = rpm / reference_rpm
P(u) = c0 + c1*u + ... + c9*u^9
```

Coefficients below are in **increasing powers**, `c0` through `c9`. The following complete example also implements the cutoff and directional bounds:

```python
import math
import numpy as np

CURVES = {
    "E4310": (86.19493768, (
        36.9, -55.65943609, 222.6377444, -519.4880702,
        136.6267481, 1791.189323, -3764.547644, 3449.392868,
        -1661.506337, 364.9548036,
    )),
    "E4315": (116.2819680, (
        54.0, -55.36883483, 221.4753393, -683.9599339,
        905.1569145, 209.5206846, -1960.285540, 2259.971821,
        -1124.305378, 174.4949268,
    )),
    "E6408": (125.7741806, (
        69.1, -126.5146236, 506.0584945, -1180.803154,
        805.6254197, 1793.445291, -4264.168177, 3735.820900,
        -1543.265598, 205.3014474,
    )),
    "E6416": (120.8028756, (
        56.1, -36.31536318, 145.2614527, -793.5662150,
        2554.217799, -4600.020513, 4885.171643, -3067.836759,
        1059.216720, -201.5287653,
    )),
}
ZERO = {
    name: min(r.real for r in np.polynomial.polynomial.polyroots(c)
              if r.imag == 0 and r.real > 0)
    for name, (_, c) in CURVES.items()
}

def torque_bounds(name, velocity_rad_s):
    reference_rpm, coefficients = CURVES[name]
    peak = coefficients[0]
    u = abs(velocity_rad_s) * 30.0 / (math.pi * reference_rpm)
    if u >= ZERO[name]:
        accelerating_limit = 0.0
    else:
        value = 0.0
        for coefficient in reversed(coefficients):  # Horner evaluation
            value = value * u + coefficient
        accelerating_limit = min(peak, max(0.0, value))
    lower = -accelerating_limit if velocity_rad_s < 0 else -peak
    upper = accelerating_limit if velocity_rad_s > 0 else peak
    return lower, upper

assert torque_bounds("E6416", 0.0) == (-56.1, 56.1)
assert torque_bounds("E6416", 100.0) == (-56.1, 0.0)
assert torque_bounds("E6416", -100.0) == (0.0, 56.1)
```

Production evaluates these polynomials in batched Torch tensors; roots/constants are computed once, not each physics step. A useful independent check is a double-precision sweep against the batched implementation, including both signs of velocity and the cutoff boundary.

| Curve | First positive zero `u` | First-zero output RPM | Approximate `P(1)` Nm |
|---|---:|---:|---:|
| E4310 | 1.004330838284 | 86.568234016014 | 0.5 |
| E4315 | 1.001919083860 | 116.505122847942 | 0.7 |
| E6408 | 1.001491989810 | 125.961834395803 | 0.6 |
| E6416 | 1.001681206395 | 121.005970166972 | 0.7 |

The fit is **not abruptly cut off at `u=1`**. It continues to its first positive zero, then stays zero. Higher-degree fits can become positive again outside their useful domain; unconstrained extrapolation would restore impossible high-speed torque.

Mapping: E4310 → hip yaw and both serial ankle axes / both parallel ankle drives; E4315 → hip roll; E6408 → hip pitch; E6416 → knee. The parallel mapping is an experimental per-drive approximation, not a newly derived linkage-level torque transformation.

### 3.5 Directional bounds and retained linear envelopes

Let `A(abs(velocity))` be the accelerating torque envelope and `T` the peak:

| Joint velocity | Allowed torque |
|---|---|
| Positive | `[-T, +A]` |
| Negative | `[-A, +T]` |
| Zero | `[-T, +T]` |

**Braking/reversing torque keeps its full peak.** A symmetric `[-A,+A]` clamp would implement a different, weaker braking model.

Unmapped head/arm motors keep the inherited piecewise-linear envelope:

```text
A = T * clamp((v_no_load - abs(velocity)) / max(v_no_load - v_knee, 1e-6), 0, 1)
```

Arm values: `T=14`, knee speed `5.24 rad/s`, no-load speed `33.51 rad/s`. Head values: `T=6`, no-load speed `7.85 rad/s`; its declared knee speed `10.47` is clamped to no-load speed, producing a near-hard cutoff. These are envelope parameters, not a direct velocity clamp.

This is **not** an electrical DC motor, thermal model, learned torque estimator, or validated real-robot torque measurement. It retains implicit PD control and changes torque saturation. The experimental peaks need hardware/firmware verification before being treated as deployment limits.

## 4. Safety terminations and contact configuration

### 4.1 Excessive velocity

The new shared failure condition is:

```text
norm(root_world_linear_velocity_xyz) > 10 m/s
OR any(abs(joint_velocity) > 60 rad/s)
```

Comparisons are strict: exactly 10 or 60 does not trigger. It uses the full **3D** root speed, not XY speed, and does not threshold root angular velocity. Unless a joint selector is supplied, all robot joints are checked, including passive joints in a parallel model. It is enabled in velocity, ball, and restored standup tasks.

The inherited `out_of_terrain_bounds` remains a **timeout**, not a failure. It returns false for plane terrain. It is not a substitute for a ball escape condition.

Velocity's stochastic tilt limit changes from **63° to 70°**. While over the limit, terminate independently with probability **0.02 per policy step**. Recovery removes the risk immediately; there is no retained countdown. At 50 Hz, a continuously eligible robot has a one-second mean waiting time. Ball tasks retain 63° / 0.02; standup deliberately has no tilt or non-foot-ground-contact termination.

The non-foot-ground-contact termination uses detected contact, not a 10 N force threshold. Velocity play removes it; therefore a play session is not equivalent to training termination behavior. No torso-height or maximum-stance-width termination was added.

### 4.2 Failure reward

- Velocity: `-10 * is_failure`, integrated by `dt`, hence **-0.2 per failure** at 50 Hz.
- Ball families: weight **-5**, hence **-0.1 per failure** before AMP mixing.
- Pure timeouts receive neither failure cost. A simultaneous failure and timeout still counts as a failure.
- Standup has no added failure-reward term.

### 4.3 Contact cone and effective budgets

Velocity locally opts into MuJoCo's **elliptic** cone. Existing flat overrides were **not removed** from velocity:

| Training configuration | Cone | `nconmax` | `njmax` | CCD iterations |
|---|---|---:|---:|---:|
| Serial velocity rough | elliptic | 80 | 1500 | 50 |
| Serial velocity flat, including arm variants | elliptic | **50** | **300** | 60 |
| Parallel velocity rough / flat | elliptic | 80 / 50 | 1600 / 400 | 50 / 60 |
| Serial ball interception / BallControl | elliptic | 80 | 1500 | 60 |
| Serial standup rough / flat | **pyramidal** | 80 / 50 | 1500 / 1500 | 50 / 60 |
| Parallel standup rough / flat | pyramidal | 80 / 50 | 1600 / 1600 | 50 / 60 |

Parallel ball configs also add 100 constraint rows. Solver iterations are 10 and line-search iterations 20. These numbers distinguish effective task overrides from base defaults; this work does not establish that every configuration has enough contacts/constraints for every failure state.

An EPA horizon warning concerns a different collision-algorithm buffer. Raising `njmax` or CCD iterations does not, by itself, enlarge that buffer or prove a NaN/segfault is fixed.

### 4.4 Shared XML delta after excluding the PR

Add this site at the Trunk body origin:

```xml
<site name="trunk_site" size="0.01" pos="0.0 0.0 0.0" />
```

Correct the sole-site comment from **0.0078 mm** to **7.8 mm**. The comment correction does not move the sites. The mesh substitutions and numerically equivalent elbow-limit spelling are already in the baseline, not additional local geometry changes.

## 5. Velocity policy and deployment contract

### 5.1 Joint ordering and offsets

Canonical serial order, before exclusions:

```text
 0 Head_Yaw                 1 Head_Pitch
 2 Left_Shoulder_Pitch      3 Left_Shoulder_Roll
 4 Left_Elbow_Pitch         5 Left_Elbow_Yaw
 6 Right_Shoulder_Pitch     7 Right_Shoulder_Roll
 8 Right_Elbow_Pitch        9 Right_Elbow_Yaw
10 Left_Hip_Pitch          11 Left_Hip_Roll
12 Left_Hip_Yaw            13 Left_Knee_Pitch
14 Left_Ankle_Pitch        15 Left_Ankle_Roll
16 Right_Hip_Pitch         17 Right_Hip_Roll
18 Right_Hip_Yaw           19 Right_Knee_Pitch
20 Right_Ankle_Pitch       21 Right_Ankle_Roll
```

Nonzero home offsets: left/right shoulder roll **-1.4/+1.4**, elbow yaw **-0.4/+0.4**, both hip pitches **-0.4**, knees **0.8**, ankle pitches **-0.4**. Others are zero; default joint velocities are zero. Home root height is **0.5125 m**.

Body-only velocity uses indices 2–21; legs-only uses 10–21. Parallel policies use natural **actuated** joint order, excluding passive linkage coordinates; ankle action slots are `Ankle_A/B`, not pitch/roll. Home A/B positions are **0.334363 / 0.317093** on each side; rod pitch defaults are **-0.326563 / -0.389355**. These inherited linkage defaults must remain consistent during resets.

### 5.2 Head exclusion and independent motion

The baseline actor controlled/observed 22 joints. Current ordinary velocity controls **20 body joints plus one gait-frequency action**. Head position/velocity are absent from actor/critic joint terms and head posture costs are removed.

The physical head remains simulated and follows deterministic joint targets:

```text
t = (episode_step_before_action + 1) * dt
yaw_target   = radians(30) * sin(2*pi*t / 8)
pitch_target = radians(10) * sin(2*pi*t / 6)
```

Reset head joint positions, velocities, and targets to zero **after reset events**, including AMP motion resets. Update the targets once per policy step, apply them every physics substep, and do not use the curriculum clock. These independent head targets are physical joint targets; the policy-motor scale/bias equation applies to policy-controlled joints.

### 5.3 Observation and action dimensions

| Policy | Actor per frame / history | Critic | Environment actions |
|---|---:|---:|---:|
| Excluded baseline velocity | 75 / 1 | 90 | 22 Gaussian motors |
| Current ordinary velocity | 73 / 10 = **730** | **88** | **20 Gaussian motors + 1 Beta frequency** |
| ExternalArms velocity | 65 / 10 = **650** | **80** | **12 Gaussian legs + 1 Beta frequency** |
| ArmTakeover velocity | 74 / 10 = **740** | **89** | **20 Gaussian motors + 1 Beta frequency** |
| Standup | 73 / 10 = **730** | **88** | **22 Gaussian motors** |
| Ball interception | 76 / 10 = **760** | **91** | **22 Gaussian motors** |
| BallControl | 82 / 10 = **820** | **97** | **22 Gaussian motors** |

Ordinary velocity actor term order:

| Term | Width | Training uniform noise |
|---|---:|---|
| IMU angular velocity | 3 | ±0.2 rad/s |
| Projected unit gravity | 3 | ±0.05 per component |
| Relative body joint position | 20 | ±0.01 rad, in addition to encoder bias |
| Relative body joint velocity | 20 | ±1.5 rad/s |
| Previous raw action | 21 | none |
| Twist command `(vx, vy, yaw_rate)` | 3 | none |
| Gait `(cos, sin)` | 2 | none |
| Applied gait frequency | 1 | none |

Joint position observation is `q + encoder_bias - q_default`; joint velocity subtracts default velocity. **Previous action means raw policy output**, not scaled targets or externally overridden actuator targets. Physical arm feedback remains present in the new arm variants even when arms have no policy actions.

The critic has one uncorrupted frame, true/unbiased joint states, then 15 privileged components: base linear velocity (3), foot height (2), air time (2), contact indicators (2), and contact force vectors (6). It does not receive the actor's ten-frame history.

History is **term-major, oldest to newest**:

```text
[all 10 angular-velocity samples,
 all 10 gravity samples,
 all 10 joint-position samples,
 ...]
```

It is not ten complete concatenated frames. The oldest/newest sample timestamps are 0.18 s apart at 50 Hz. Preserve the observation manager's history/reset behavior and cached sampling; do not independently resample observation noise when computing rewards.

### 5.4 Policy-controlled gait clock

The final action is a replacement frequency offset, not an increment:

```text
frequency = 1.5 + clamp(raw_frequency_action, -0.5, +0.5)  # Hz, range 1–2
moving = any(twist_command_component != 0)
phase = (phase + dt * frequency) mod 1     if moving else 0
phase_observation = (cos(2*pi*phase), sin(2*pi*phase)) if moving else (0, 0)
```

Initialize/reset frequency to **2 Hz**, phase to zero, and raw-action history to zero. Only phase accumulates. Any nonzero command—including a pure turn or a tiny command—activates the clock. The frequency observation remains present while standing. Advancing the clock in every physics substep would make it four times too fast.

### 5.5 Gaussian motors plus Beta frequency

Motor exploration remains a learned diagonal Gaussian, initial standard deviation **1.0**. Frequency is sampled as:

```text
alpha = softplus(alpha_logit) + 1
beta  = softplus(beta_logit) + 1
X ~ Beta(alpha, beta)
frequency_action = X - 0.5
```

For `M` motors, the MLP produces **M+2** distribution parameters: M motor means and two frequency logits. The environment receives **M+1** actions. Thus ordinary velocity has 22 network outputs but **21 environment actions**; ExternalArms has 14 network outputs but **13 actions**.

Implementation rules:

- Sum Gaussian and Beta log probabilities, entropies, and KL divergences. Store/recover the complete distribution-parameter tuple for PPO.
- The affine Beta interval has width one, so the scale-Jacobian and entropy correction are zero. This is not generally true for other interval widths.
- Concentrations exceed one: this is a unimodal Beta family, not an arbitrary bimodal bounded policy.
- Zero the final two output-head rows and biases at initialization. Initial deterministic frequency action is zero, hence **1.5 Hz after the first inference**, distinct from the 2 Hz reset state.
- Deterministic export returns the motor means and `alpha/(alpha+beta) - 0.5`, **not frequency in Hz**. Deployment then applies the gait equation above.
- Frequency standard deviation is observation-dependent and bounded by the uniform-limit value `sqrt(1/12) ≈ 0.288675 Hz`. A logger average across motor and frequency standard deviations is not a motor-only noise statistic.

Motivation: an unbounded Gaussian frequency action could keep increasing its raw spread while clipping to the same applied 1–2 Hz interval. The entropy bonus still rewarded that spread. A bounded distribution removes this unbounded-frequency mechanism; it does not itself enforce temporal smoothness or prove training stability.

### 5.6 Entropy schedule and AMP construction fix

Let `I = common_step_counter / num_steps_per_env` and `p = clamp((I-7500)/2500, 0, 1)`:

```text
entropy_coefficient = initial_coefficient*(1-p) + 0.001*p
initial_coefficient = 0.01 by default
```

It stays 0.01 through iteration 7500, decreases linearly to 0.001 at iteration 10000, then stays there. This is a **combined** motor/frequency entropy coefficient. It is recomputed at each PPO/AMP update from restored environment progress, not a new local counter after resume.

The shared AMP factory changed from a static method constructing `AmpPPO(...)` to a class method constructing `cls(...)`. Merely naming a subclass in configuration did not work while construction hardcoded the base class. This enables both the velocity entropy subclass and the standup actor-only loading subclass without changing other task factories.

### 5.7 Symmetry and export

Left/right reflection must:

- Swap matching joints; negate canonical full-order indices **0, 3, 5, 7, 9, 11, 12, 15, 17, 18, 21**.
- For parallel ankle A/B actions, omit sign inversions corresponding to serial ankle roll slots 15 and 21.
- Reflect angular velocity with `(-x, +y, -z)`, polar vectors such as gravity/linear velocity with `(+x, -y, +z)`, and twist with `(+vx, -vy, -yaw_rate)`.
- Negate **both gait sine and cosine** to exchange left/right timing by half a cycle; leave frequency and takeover flag unchanged.
- Swap left/right privileged foot heights, air times, contacts, and force blocks; reflect each force as a polar vector.
- Mirror every history sample within each term. Preserve raw action frequency while mirroring only its motor prefix. Standup/overspeed flags and ball impact counts/times are reflection-invariant.

Velocity symmetry recognizes per-frame widths **75, 79, 73, 65, 74**, corresponding to critic widths 90, 94, 88, 80, 89. Critic width disambiguates variable actor history. Reject ambiguous flattened widths without an explicit frame layout and reject incompatible action widths. Legacy layouts remain supported by symmetry; that does not make their checkpoints compatible with new networks.

Export motor metadata in the position action's **target-name order**, not every actuated joint. `joint_names`, gains, default positions, and action scales must have equal length: 20 normally, 12 for ExternalArms. Keep frequency metadata separate:

```text
action_dims = [motor_count, 1]
gait_frequency_range = [1.0, 2.0]
gait_initial_frequency = 2.0
gait_frequency_action_clip = [-0.5, 0.5]
gait_frequency_action_scale = 1.0
gait_frequency_action_offset = 1.5
policy_step_dt = 0.02
```

Record independently controlled/excluded joints. Arm variants also export the **20 observed joint names and default positions/velocities separately** from the 12/20 action joints, the eight arm names, and arm ownership mode. Intermittent mode identifies `arm_override` (`0=policy`, `1=external including handover`) and the 0.5 s handover duration.

The inherited ONNX contract uses input **`obs`**, output **`actions`**, and embedded observation normalization. **Do not normalize twice.** Eight-decimal serialization is inherited and retained, not a new contribution here.

## 6. Velocity rewards, curricula, and disturbances

### 6.1 Reward inventory

Weights below multiply reward **rates** before the 0.02 s timestep factor. “Retained” means context needed to understand the resulting policy, not a newly authored reward.

| Term | Current weight | Local change / interpretation |
|---|---:|---|
| Failure | -10 | New; section 4 |
| Linear velocity tracking | 2.25 | Retained speed-relative tracking/progress blend |
| Yaw-rate tracking | 2 | Retained |
| Upright | 1 | Replaced tilt measure/tolerance rule |
| Body roll/pitch angular velocity | -0.01 | Retained |
| Angular momentum | -0.005 | Retained |
| Soft joint-position limit violation | -1 | Retained |
| Motor raw-action change | **-0.05** | Previously -0.1; excludes gait-frequency output |
| Frequency slew excess | **-0.001** | New |
| Frequency second difference | **-0.0001** | New |
| Phase-matched foot swing | **3** | New |
| Air time | 0.1 | Retained per-step reward, not landing-only |
| Minimum foot clearance | -2 | No longer penalizes height above 6 cm |
| Minimum swing peak | -0.25 | No longer penalizes landing after a peak above 6 cm |
| Foot slip | -0.2 | Retained |
| Soft landing | -0.001 → -0.005 | Revised initial weight; discrete curriculum below |
| Self collision | -1 | Retained |
| Upper-body posture | -0.1 | Head excluded; standing arm tolerance relaxed |
| Standing pose | **+2** | Replaces -0.5 mean-absolute-error penalty |

There is no new general velocity torque-squared, mechanical-power, or joint-jerk penalty. The frequency second difference is not physical joint jerk.

For retained linear tracking, let `c` be commanded XY velocity, `v` actual body-frame linear velocity, and:

```text
sigma = clamp(0.75*norm(c), 0.1, 0.5)
tracking = exp(-(norm(c-v_xy)^2 + v_z^2) / sigma^2)
progress = clamp(1 - norm(c-v_xy)/max(norm(c), 0.1), 0, 1)
term = 0.5*tracking + 0.5*progress
```

Yaw tracking uses `exp(-(command_yaw_rate-actual_yaw_rate)^2 / 0.5)`. These inherited tracking terms help explain the tradeoffs with the new penalties; they are not attributed to this change set.

### 6.2 Upright reward that distinguishes inversion

The old measure used squared horizontal projected gravity and could not distinguish upright from upside down. Let `g_b` be the unit gravity vector expressed in the selected Trunk frame:

```text
tilt = acos(clamp(-g_b.z, -1, 1))
allowed_tilt = radians(10 + 50*clamp(norm(command_xy)/2, 0, 1))
excess = max(tilt-allowed_tilt, 0)
upright = exp(-excess^2 / 0.20)
```

Full reward is allowed through **10° at rest**, increasing continuously to **60° at 2 m/s**, capped thereafter. Commanded yaw rate does not widen the allowance. This reward is separate from the 70° stochastic termination threshold.

### 6.3 Standing pose without dilution across joints

For each controlled body joint, define `e_j = abs(q_j-q_default_j)`. With `c_mag = norm(command_xy) + abs(command_yaw_rate)`:

```text
standing_gate = 1 - clamp(c_mag / 0.05, 0, 1)
pose_score = 0.5 ** sum_j((max(e_j-0.05, 0) / 0.45)^2)
term = standing_gate * pose_score
weight = +2
```

At an exactly zero command:

- Every joint within **0.05 rad**: score 1; weighted rate **+2**, or **+0.04 per policy step**.
- One joint at **0.5 rad**, all others within tolerance: score 0.5; weighted rate +1.
- Two joints at 0.5 rad: score 0.25; weighted rate +0.5.

The old mean error diluted an individual bad joint: one 0.5-rad error among 22 joints produced a mean of only 0.0227 rad. The new **sum in the exponent** makes individual large errors consequential. It is still reward shaping, not a hard stance-width or anti-splits constraint.

Upper-body posture is a separate cost: mean squared arm error divided by a regime-dependent variance. Use all eight shoulder/elbow joints, not the head. For command magnitude below 0.05, arm standard deviation is **0.15 rad**, previously 0.05. Walking also uses 0.15. Running begins at magnitude **1.0** and uses shoulder pitch **0.5**, shoulder roll **0.2**, and elbows **0.35 rad**. Weight remains -0.1.

### 6.4 Minimum clearance and phase swing

**Clearance:** for foot height `h_i` and horizontal foot speed `s_i`, charge:

```text
sum_i(max(0.06-h_i, 0) * s_i)
```

Enable only when `norm(command_xy)+abs(command_yaw_rate) > 0.05`. A stationary foot has zero speed-weighted clearance cost. Raising a foot above 6 cm no longer adds a penalty.

**Swing peak:** retain each foot's maximum height while airborne. At first ground contact, charge:

```text
sum_i(max(1 - peak_height_i/0.06, 0)^2 * first_contact_i)
```

Use the same command gate, preserve landing/peak metrics, and reset the landing foot's stored peak. This term does nothing until a landing; it does not by itself require stepping.

**Phase swing:** use the existing foot-ground `found` contact signal. With phase in `[0,1)`:

```text
left_window  = abs(phase-0.25) < 0.10
right_window = abs(phase-0.75) < 0.10
term = left_window * left_foot_airborne + right_window * right_foot_airborne
```

Multiply by `any(command != 0)` and weight 3. The windows are strictly open `(0.15,0.35)` and `(0.65,0.85)`. This is inspired by the B-Human swing-window objective, but uses simulated contacts rather than its foot-edge-height heuristic. It has no command-speed scaling and does **not** require opposite-foot support.

Retained air time pays each step per foot while its current flight time is strictly between **0.05 and 0.5 s**, gated by command magnitude above **0.2**. Do not confuse it with BallControl's landing-only air-time reward.

These changes permit higher steps and associate steps with a clock. They do not explicitly reward slower frequency or longer strides at a fixed travel speed.

### 6.5 Frequency smoothness

Keep raw, pre-clip frequency output history per environment. Let `a_k` be that raw output:

```text
rate_cost = max(abs(a_k-a_(k-1)) - 1.0*dt, 0)^2
consistency_cost = (a_k - 2*a_(k-1) + a_(k-2))^2
```

Weights are -0.001 and -0.0001. Apply in both standing and moving modes. Skip the first rate sample and first two consistency samples after reset; a partial reset must not invalidate other worlds' histories.

At 50 Hz the free slew allowance is **0.02 Hz per step**, equivalent to 1 Hz/s. A constant ramp within that allowance has zero steady-state cost in both terms. These are raw **step-difference** penalties; the second term is not divided by `dt²`. They encourage consistency, not a preferred low frequency, and do not replace bounded exploration.

### 6.6 Continuous command-limit curriculum

Interpolate lower and upper bounds **independently and linearly**, using absolute restored policy steps:

| Equivalent iteration | Policy step | X velocity, m/s | Y velocity, m/s | Yaw rate, rad/s |
|---:|---:|---|---|---|
| 0 | 0 | [-1.0, 1.2] | [-1.0, 1.0] | [-1.0, 1.0] |
| 2500 | 60000 | [-1.0, 1.5] | [-1.25, 1.25] | [-1.25, 1.25] |
| 5000 | 120000 | [-1.25, 1.5] | [-1.5, 1.5] | [-1.5, 1.5] |
| 7500 | 180000 | **[-1.5, 2.5]** | **[-1.5, 1.5]** | **[-pi, pi]** |

Clamp to endpoint values outside the milestone range. If a channel has missing stage entries, interpolate only its specified points. Rewinding/restoring the counter must recompute the corresponding limits, not retain a previously reached maximum.

This replaced discrete command-limit stages and later halved the earlier 5000/10000/15000-iteration milestone times. It does **not** ramp individual sampled commands. Resampling changed from **1–4 s to 3–8 s**, so a newly sampled command can still jump. The inherited sampler includes standing, heading-control, and forward-only configurations; K1's standing fraction is 0.2.

**Landing is different:** the inherited reward-stage implementation remains discrete. Soft-landing weight is -0.001 at steps 0 and 24000, then **-0.005 at step 168000 / iteration 7000**. There is no linear landing-weight ramp between those stages in this snapshot. Rough velocity's terrain progression remains performance-based, not reconstructable from iteration alone.

### 6.7 Duration-coupled disturbances

The old event directly changed velocity at intervals. The replacement applies a persistent **world-frame wrench to Trunk**:

1. Wait a cooldown sampled uniformly from **2–10 s**, including before the first push.
2. Sample duration `D ~ U(0.2,2.0) s`; set `N=ceil(D/dt)` and actual duration `T=N*dt`.
3. Draw a 3D standard-normal vector and normalize it to obtain an isotropic direction `n`.
4. Draw total linear impulse magnitude `J ~ U(0,50) N·s`.
5. Apply constant force `F = J*n/T` for the duration.
6. Independently draw each angular-impulse component from **[-0.5,+0.5] Nm·s**; apply torque equal to that vector divided by `T`.
7. Clear the wrench on expiry/reset and begin a new cooldown. Reset only the selected worlds.

The 50 N·s limit is a **vector magnitude**, not 50 per axis. It includes vertical directions. At the ceiling, force magnitude is 250 N for 0.2 s, 50 N for 1 s, and 25 N for 2 s. Torque limits are per axis, not a bound on total torque-vector magnitude.

The inherited impulse lifecycle is reused; local sampling budgets impulse against the quantized duration. Its remaining-time value uses `(N-0.5)*dt` to avoid an extra interval due to floating-point expiry error. Longer pushes are weaker for the same impulse, but force turns on/off rather than receiving a separate ramp envelope.

A 20 kg object at 2 m/s has momentum 40 N·s; 50 N·s was selected as a buffered perturbation budget. This is **not** a simulation of an opponent collision with that exact mass, restitution, geometry, or resulting robot velocity change.

### 6.8 Retained randomization and play differences

The following parameters are retained context for velocity and reused by the new ball/standup tasks:

| Startup randomization | Setting |
|---|---|
| Foot sliding-friction coefficient | Uniform 0.75–1.25; shared between the two feet |
| Encoder bias | Uniform ±0.015 rad |
| PD gains | Independent configured scaling ranges 0.8–1.2 for Kp and Kd |
| Trunk pseudo-inertia | `alpha_range=(-0.05,0.05)`, translation range ±0.05 |
| Limb pseudo-inertia | Same alpha range, translation range ±0.025 |
| Terrain contact `solref` | Component 0: 0.006–0.03; component 1: 0.95–1.05 |
| Terrain contact `solimp` | Components 0/1/2: 0.88–0.92 / 0.94–0.99 / 0.003–0.01 |

These are model/geom parameters; effective pair-contact friction also depends on MuJoCo's priority/mixing rules.

Ordinary velocity resets retain XY position jitter ±0.5 m, added height 0.01–0.05 m, yaw ±3.14, root XY velocity ±1 m/s, Z velocity 0.01–0.3 m/s, roll/pitch rate ±0.1 rad/s, yaw rate ±0.5 rad/s, and joint position/velocity offsets ±0.1. Parallel reset perturbations exclude the ankle linkage. AMP motion resets are a separate inherited path.

Velocity play disables actor observation noise, removes non-foot-contact termination, and uses an effectively infinite `1e9`-second episode. It **retains random pushes, physical randomization, and randomized reset motion**. Its initial flat command GUI ranges are X ±2.5, Y ±2.0, yaw ±3.7; the Progress control can subsequently recompute curriculum ranges. A standing diagnostic must explicitly remove these confounders if it needs a stationary, undisturbed start.

## 7. New arm-control training variants

These are **two additional serial, flat, DA-Muon PPO tasks**. Existing velocity, AMP, parallel, ball, and standup task configurations are unchanged. No arm variants of rough terrain or AMP were added.

| Task suffix before `-DA-Muon-Booster-K1` | Experiment | Policy arm ownership |
|---|---|---|
| `Mjlab-Velocity-Flat-ExternalArms` | `k1_velocity_external_arms_symmetric_muon` | Never; 12 leg actions + frequency |
| `Mjlab-Velocity-Flat-ArmTakeover` | `k1_velocity_arm_takeover_symmetric_muon` | Normally yes; 20 motor actions + frequency |

Both keep all 20 body-joint positions/velocities visible. ExternalArms drops eight previous-action components, giving 650 actor / 80 critic inputs. ArmTakeover adds a scalar ownership flag, giving 740 / 89. Append that flag after the actor's gait-frequency term and **before** the critic's 15 privileged components. Its actor history is ten samples, like every other actor term.

### 7.1 Target distribution and movement profile

For each of the eight arm joints, use the intersection:

```text
low  = max(q_default - 0.5, soft_lower_limit)
high = min(q_default + 0.5, soft_upper_limit)
physical_goal ~ Uniform(low, high)
```

This is uniform sampling **inside the intersected interval**, not clamping a wider random sample onto the boundary. Soft limits use the inherited 0.9 factor about the hard-limit midpoint. Default physical goal ranges are:

| Joint | Target interval, rad |
|---|---|
| Both shoulder pitches | [-0.5, 0.5] |
| Left shoulder roll | [-1.5745, -0.9] |
| Right shoulder roll | [0.9, 1.5745] |
| Both elbow pitches | [-0.5, 0.5] |
| Left elbow yaw | [-0.9, 0.1] |
| Right elbow yaw | [-0.1, 0.9] |

Both arms begin a move together; joint goals are sampled independently. Each environment has its own schedule. Draw a movement peak-speed parameter `v ~ U(0.25,1.0) rad/s`. Let `start` be the last applied arm target, `goal` the new goal, and `delta=max_j(abs(goal_j-start_j))`:

```text
N_move = max(1, ceil(1.5*delta / (v*dt)))
T_move = N_move*dt
u = elapsed_move_steps / N_move
s(u) = 3*u^2 - 2*u^3
arm_target = start + s(u)*(goal-start)
```

The factor 1.5 accounts for the peak derivative of cubic smoothstep. Each commanded joint speed during the move is at most the sampled peak; quantization may make it slightly slower. All joints reach their goals together with zero profile slope at the endpoints. These are **target-speed** bounds, not a guarantee about physical joint velocity under contact, PD dynamics, or actuator delay.

Store controller targets in encoder coordinates: add encoder bias to sampled physical goals and subtract it when applying targets, as the position-action pipeline does. On reset initialize from actual joint position plus bias. Do not teleport arm joint state to a newly sampled pose.

### 7.2 Per-environment state machines

Phase clocks count whole policy steps, not accumulated floating-point seconds or curriculum progress. Durations are rounded upward with `ceil(seconds/dt)`.

```text
ExternalArms:
  WAIT (hold last target, 3–8 s)
    -> MOVE (smoothstep to random goal)
    -> HOLD (0.5–2 s at goal)
    -> WAIT ...

ArmTakeover:
  WAIT (policy owns arms, 3–8 s)
    -> MOVE (external controller owns arms)
    -> HOLD (external controller, 0.5–2 s)
    -> RETURN (blend to policy for 0.5 s)
    -> WAIT ...
```

Start with a sampled WAIT after every reset. Thus ExternalArms also has a stationary hold before its first random move. In its HOLD plus subsequent WAIT, the arm target stays unchanged for the combined duration.

For RETURN, save the current external target once, then use the same smoothstep to blend toward the **current** policy arm target on every step. At completion use the policy target fully. `arm_override=1` throughout MOVE, HOLD, and RETURN, and zero in policy-controlled WAIT. Policy output remains the raw previous-action observation even when its arm components are ignored or blended.

A takeover starts from the last applied setpoint, not a fresh policy output. The commanded move is bounded, but RETURN targets follow a potentially changing policy; the external-move speed bound is not a bound on arbitrary policy outputs or the entire handover.

Partial reset clears only selected worlds' phases, targets, timers, ownership, and action-history validity. Applying actions during the four physics substeps must **not** advance the phase clock. Existing deterministic head sweeps remain unchanged.

### 7.3 Reward ownership

- ExternalArms: upper-body posture weight becomes zero; standing pose uses legs only. Motor action-rate naturally covers only its 12 policy motors.
- ArmTakeover: while overridden, suppress the upper-body posture cost and compute standing pose from legs only. Restore the original full-body pose/posture terms when policy ownership returns.
- For intermittent arm raw-action-change cost, compare arm actions only when **both current and previous actions were policy-owned**, with a valid previous sample. Skip the first sample after reset or handback. Leg action-rate costs continue normally.
- Keep safety, joint-limit, contact, balance, gait, and command objectives. No PPO loss/distribution masking was added for ignored arm outputs.

This prevents charging the policy a posture/change cost for an arm setpoint it could not control. It does not remove all consequences of an external disturbance: the policy must still balance. Bounded targets do not guarantee collision-free arm motion.

These networks require fresh training and a deployment controller that understands the ownership flag/arm mapping. Random arm motion is environment-side behavior, not hidden inside the exported neural network.

## 8. Ball interception

A new flat-only task family receives a rolling ball, slows it near either foot, and retains it until a **10 s** timeout. There is no velocity command and no explicit sole-only trapping reward. It has 16 registrations: serial/parallel × PPO/DA/AMP/AMP-DA × Adam/Muon.

### 8.1 Ball model and per-reset properties

Use one spherical free body:

| Parameter | Value |
|---|---|
| Nominal diameter / mass | **0.205 m / 0.37 kg** |
| Interception radius range | **0.0975–0.1075 m** |
| Mass range | **0.35–0.39 kg** |
| Inertia | Thin shell: each principal component `(2/3)*mass*radius²` |
| Contact dimension / priority | **6 / 1** |
| Sliding, torsional, rolling friction | **(0.6, 0.002, 0.00005)** |
| `solref` | **(0.02, 1.0)** |
| Initial bottom clearance | **0.001 m** |

The small rolling resistance is uncalibrated. Contact priority makes the ball's settings dominate the ordinary priority-zero robot/floor contacts. The numeric ball distribution is an implemented approximation around a size-4 football, not a claim of measured competition-ball properties.

On selected reset worlds update radius, geom bounding radius, AABB half-extents, body mass, and all three inertia components together. Expand the relevant model fields per world and recompute constants with `set_const`. Updating only visible radius without broadphase bounds/inertia would be inconsistent.

**Lifecycle constraint:** run robot joint reset first, then the pass reset; do not subsequently overwrite the root reset. Preserve the ball entity when replacing the robot with the parallel configuration.

### 8.2 Pass sampling and curriculum

For nonnegative global step `S`, `p=min(S/100000,1)`:

```text
robot_yaw ~ Uniform(-pi*p, +pi*p)
distance d ~ Uniform(1, 8) m                         # independent of p
offset_bound = min(0.6*d, p*1.0 m)
lateral_offset y ~ Uniform(-offset_bound, +offset_bound)
longitudinal_distance x = sqrt(d²-y²)
nominal_arrival_time A ~ Uniform(1.6, 5.0) s
speed v = clamp(x/A, 0.2, 5.0) m/s
```

Reset the robot to its default root pose plus environment origin and sampled yaw, with zero root linear/angular velocity. Put the ball at `(robot_initial_x+x, robot_initial_y+y, terrain_z+radius+0.001)`, with identity orientation, world linear velocity `(-v,0,0)`, and angular velocity `(0,-v/radius,0)` for initial rolling without slip.

The launch direction stays world -X; randomized robot yaw creates lateral/rear arrivals relative to the robot. At `p=0` arrivals are head-on, but launch distance already spans 1–8 m. At `p=1` offsets span up to ±1 m and yaw up to ±180°. Faster speeds are coupled to longer longitudinal distances through the travel-time sample; sampling is not divided into speed/distance buckets.

The curriculum is **not frozen** in the final configuration. Full difficulty occurs at 100000 policy steps, about iteration 4166.7 at 24 steps/iteration. Resume uses absolute progress, not an offset from the new run. Rolling resistance means nominal arrival time is a sampling parameter, not an exact physical arrival guarantee.

### 8.3 Ground-frame observation contract

Each foot's reference sole point is the ankle pitch/roll intersection plus the foot-local offset **`(0,0,-0.038 m)`**, transformed by that foot's current orientation. Average **both** sole points, including a swing foot, to obtain the origin.

Do not reuse the XML sole sites: they are approximately `(0.027364, ±0.001141, -0.03)` and are forward-biased.

Let `Rz(yaw)` be robot heading and `o` the world midpoint of the modeled soles:

```text
ball_position_G = Rz(yaw)^T * (ball_position_world - o)
ball_velocity_G = Rz(yaw)^T * ball_physical_velocity_world
observation = [position_G.x, position_G.y, velocity_G.x, velocity_G.y]
```

This is the leveled, robot-heading Ground frame. **Do not subtract robot/frame translation or rotation velocity.** A stationary world ball has zero clean velocity observation even while the robot moves; that velocity is not the derivative of relative ball position. No camera image or ball-height input is supplied.

For training noise, let `b=(1-clamp(cos(ball_bearing),-1,1))/2`. Independently sample uniform noise per component with half-widths:

```text
position: 0.02 + 0.03*b m
velocity: 0.10 + 0.15*b m/s
```

Thus front noise is ±0.02 m / ±0.1 m/s, rear noise ±0.05 m / ±0.25 m/s, with continuous interpolation between. This noise is generated inside the ball observation function. Critic and play must explicitly request `noisy=False`; disabling the observation group's corruption alone is insufficient.

Actor order is IMU angular velocity (3), projected gravity (3), joint positions (22), joint velocities (22), previous raw actions (22), ball state (4): **76 per frame, 760 with history**. Critic has the clean 76 plus the 15 privileged foot/base components. Ball Y position/velocity change sign under mirroring; X components do not.

### 8.4 Interception reward equations

Define:

- `d`: nearest-foot **XY** distance from ball to either modeled sole reference.
- `v_ball`: norm of the ball's **3D** linear velocity.
- `v_robot²`: squared world-XY root speed.
- `g_b`: projected unit gravity; `h`: ball center height above the environment's terrain origin; `r`: radius.

```text
U = exp(-(g_b.x²+g_b.y²)/0.25) * clamp(-g_b.z,0,1)
G = clamp(1 - max(h-r,0)/0.1, 0,1)
proximity = 1/(1+(d/0.5)²) * G * U
slow = 1/(1+(v_ball/0.1)²)
settled = 1/(1 + slow*v_robot²/0.2²)
control = exp(-(d/0.3)²) * slow * settled * G * U
```

Weights: **proximity 1**, **control 4.25**, **upright `U` 1**. The separate proximity term supplies guidance before the ball is slow. Stillness preference becomes stronger as the ball slows. Since `slow/(1+slow*C)` increases monotonically with `slow`, this gating does not reverse the incentive to slow the ball.

Other weights: body angular velocity -0.01, angular momentum -0.005, joint limits -1, raw action rate **-0.01**, contact-weighted XY foot slip -0.2, soft landing -0.001, self collision -1, upper-body posture -0.1, failure -5. Upper posture uses mean squared normalized error with head standard deviation **0.05 rad** and arms **0.15 rad**. Walking command-tracking, standing-pose, clearance/swing-height, and gait incentives are not carried over.

The `controlled` metric requires: `d<=0.3`, ball speed `<=0.1`, robot XY speed `<=0.2`, `g_b.z<-0.9`, and `h<=r+0.05`. `intercepted` merely detects **any robot-ball contact**. Neither a contact count nor long episodes establish clean foot trapping. XY proximity does not constrain foot height; the original interception task still has a potential body-caging/squat loophole and no non-foot-ball penalty.

### 8.5 Escape and fixed-target failures

For ball-to-root horizontal displacement `delta`, define separating speed:

```text
separating = dot(delta, ball_velocity_xy-robot_velocity_xy) / max(norm(delta),1e-6)
```

Escape is eligible when root distance is **>0.6 m**, separating speed **>0.05 m/s**, and ball XY speed **>0.1 m/s**. While eligible, fail with probability:

```text
P = 1 - exp(-dt)     # use -expm1(-dt) numerically
```

This gives a one-second continuous-time hazard scale while eligible; sampled termination time is discretized to policy steps. It is not a deterministic one-second countdown.

The fixed target is a **0.15 m radius XY disk** centered at `(robot_initial_x-2 m, launch_y)`, on the undisturbed world-X pass path. Detect intersection with the segment from previous to current ball position, not just endpoint inclusion; clear segment history on partial reset. This is a small disk, not an entire goal line.

Retain failure on excessive velocity, stochastic 63° tilt, and non-foot ground contact, plus terrain-bound timeout. Trapping does not end the episode. Play disables observation noise but does not remove these ball-task terminations or make episodes infinite.

### 8.6 AMP and reset separation

Ball AMP uses walking/running demonstrations, not soccer-kick clips or a teacher policy checkpoint. Dataset: **`whirlwind-ams/lafan_locomotion_k1`**; clips `run2_subject1_05/06/07` and `walk3_subject2_01/02/03/04`. Use speed factor 1, mirror augmentation, and speed variants **±10% / ±20%**. Parallel linkage conversion follows augmentation.

Keep **pass resets**, not locomotion motion-pose resets. Features are leg joint positions, leg velocities, optional base linear velocity, then projected gravity: **30 dimensions for serial**, **27 for parallel**. The discriminator's independent history remains 10. Use BCE, discriminator hidden layers 256/128, style weight **0.3**, and the inherited dt scaling. With discriminator logit `z` and configured reward scale 1:

```text
style_reward = softplus(z) = log(1+exp(z))   # use numerically stable softplus
R = 0.7*R_task + 0.3*dt*style_reward
```

This BCE reward transform is inherited, not a local replacement for the discriminator loss.

The actor remains 22-output Gaussian; head/arms are not discriminator style features. New task-local runner/routing code keeps observation/export shapes independent of velocity's changing interface. Compatibility with the excluded PR's API uses ordinary PPO/AMP config classes with `optimizer="adam"` or `"muon"`, rather than removed Muon-specific classes, and omits the removed discriminator `reward_clamp_epsilon` setting.

## 9. BallControl: receive, clear, pass, shoot

`Mjlab-BallControl-Flat-Booster-K1` is a new **serial flat PPO/Adam** task with experiment `k1_ball_control`. It extends interception but keeps its checkpoints separate. Symmetry support exists for diagnostics; this registration does not enable DA or AMP.

### 9.1 Four commands, fixed world intent

Actor command is `(vx_G, vy_G, allow_overspeed)`:

| Nonzero target velocity? | Overspeed bit | Meaning / initial ball |
|---|---|---|
| No | 0 | Receive and retain / incoming |
| No | 1 | Strong interception/clearance / incoming |
| Yes | 0 | Precise pass / stationary |
| Yes | 1 | Directed shot / stationary |

Training samples the two booleans independently with probability 0.5, giving four equally likely modes. For pass/shot, speed is uniform **0.2–5 m/s** and world angle uniform `[-pi*p,+pi*p]` with the same 100000-step curriculum. Keep the target **world-fixed for the episode**, rotate it into current heading axes for observations, and do not silently replace a zero command with a nonzero kick target.

Reset ordering: first generate the shared pass state, then sample/override the command; for pass/shot zero all six ball linear/angular velocity components. This preserves a distant ball while making it initially stationary. BallControl fixes radius to **0.1025 m**, but still randomizes mass 0.35–0.39 kg and recomputes constants.

Keep ball proprioception at 760 actor / 91 critic dimensions, then append command (3) and impact history (3). Impact history is **total foot-impact count, time since first foot impact, and measurement time since separation**; the two times are -1 before their events. Actor total is **820**, critic **97**. For this task the new critic terms are appended **after the inherited 91**, unlike the velocity takeover flag's insertion before privileged terms.

### 9.2 Contact tracker: exact event and timing rules

Use two disjoint robot-ball force sensors:

- Foot sensor: left/right foot link bodies.
- Non-foot sensor: all other robot bodies.

Both use net force and a **four-substep history**, covering the full policy step. A contact is a nonzero measured net force, not just overlap or a force threshold of 10 N.

For each environment:

1. Consume substeps in chronological order; the sensor stores newest first, so reverse its history axis.
2. Compare each foot's current contact against its immediately preceding substep, seeded with the prior policy step's final contact state. Count each false→true transition. Simultaneous impacts by both feet count as two; persistent contact does not repeatedly increment.
3. On the first foot impact, store its policy-step timestamp and the previous policy sample's world-XY ball velocity as incoming velocity.
4. Detect the first transition from any foot contact to **neither foot contacting**, including impact/separation/recontact within one policy step. Store separation once.
5. Starting after the separation step, integrate world-XY ball velocity over a fixed **2.0 s** window. Read current free-joint `qvel`, use float64 accumulation, clip the final sample weight to make total integration time exactly 2 s, and divide by elapsed time for the mean.
6. Set `completed_now` for one policy step only. Later touches restart neither the first-impact timer nor the measurement window. Completion does not terminate the episode.

At `dt=0.02`, the separation step contributes no velocity sample; the next **100** steps complete the average. Contact detection has physics-substep resolution, but impact/separation timestamps have policy-step resolution. “Incoming” is the sample before the **first foot impact**, not necessarily the original launch velocity if earlier body contacts altered the ball.

The tracker also latches **any measured foot or non-foot ball contact** until reset. This latch only governs approach reward; kick counts, timers, and outcome scoring remain foot-only.

Use per-environment episode steps as the time authority. Stamp reset history at zero because command reset runs before the episode counter is cleared. Cache repeated updates with the Python tuple `(physics_substep_counter, common_step_counter)`, then a per-world consumed-step guard. This avoids repeated CUDA-synchronizing `nonzero()` calls from every reward/metric/observation while still working when the viewer freezes or rewinds curriculum progress. No isolated throughput gain is claimed.

### 9.3 Mode-conditioned reward specification

Let `v_out` be the two-second mean outgoing horizontal velocity, `v_target` the world target, `s_out=norm(v_out)`, `s_target=norm(v_target)`, and `theta` their angle:

```text
direction_score = exp(-(theta/0.25 rad)²)
tolerance = max(0.1 m/s, 0.2*s_target)
pass_error = max(abs(s_out-s_target)/tolerance - 1, 0)
shot_error = min((s_out-s_target)/tolerance, 0)
directed_score = direction_score * exp(-chosen_error²) * (s_out > 0)
```

Pass speed credit is full throughout the tolerance band. A requested **5 m/s accepts 4–6 m/s** at full speed credit; 4.5 is an example within that band, not its lower boundary. Shot speed credit saturates at/above the request; below it the penalty is soft, not a hard binary minimum-speed condition.

Clearance score is binary:

```text
incoming_speed > 0
AND dot(incoming_velocity, outgoing_mean_velocity) <= 0
AND outgoing_mean_speed >= 1 m/s
```

Thus direction changes by at least 90°. A clean stop is not a successful clearance. Receive has no one-shot outcome payout.

Return `outcome_score * completed_now / dt` with weight **20**, producing a one-time payout up to 20 before any other reward terms. Normal episode rewards continue afterward.

Other mode-specific changes:

| Term | Weight | Rule |
|---|---:|---|
| Approach | +1 | Robot world-XY velocity projected toward the ball from the midpoint of the soles; signed, uncapped; stop permanently on **any measured robot-ball contact** |
| Proximity | +1 | Shared proximity throughout receive; for other modes only before first foot impact |
| Receive control | +4.25 | Shared retention reward, receive mode only |
| Kick recovery | -0.5 | Robot XY speed squared, pass/shot only, starting **1 s after first foot impact** |
| Non-foot ball contact | -1 | Binary any nonzero non-foot force anywhere in the four-substep history; charge once per policy step, not per contact point |
| Air time | +0.1 | At landing: sum `min(last_air_time,0.5)`; multiply by `clamp((nearest_foot_distance-0.5)/0.5,0,1)` and positive approach projection **>0.1 m/s** |
| Effort | -0.0001 | Sum of squared actual joint torques in all four modes, including static holding |

Receive approach/air-time eligibility also requires the ball not currently be `controlled`. For other modes air time stops after first foot impact. The later any-touch fix changed **approach only**, not every proximity/air-time gate.

The approach fix closes knee/body-contact reward continuation after a touch. It does **not** cap pre-contact approach speed, require actual gap closure, or fade approach reward near the ball. Those broader proposals were not implemented.

### 9.4 Termination and collider compatibility

- Receive retains escape/target failure throughout the episode.
- Clearance uses them only until the first foot impact.
- Pass/shot bypass both, allowing outgoing travel and the full measurement window.
- General safety failures and the 10 s timeout remain.

BallControl selects the inherited `Left_Foot_Collision` / `Right_Foot_Collision` meshes without changing visuals, mass, inertia, or joint limits. Its task-local spec helper adds a mesh asset **only if absent**, preventing duplicate declarations with the updated shared XML. The mesh files themselves already belong to the excluded baseline. Source triangle counts alone do not prove smaller compiled convex hulls or a runtime speedup.

## 10. Standup and showcase compatibility

Standup is a restored task family alongside velocity, not a velocity mode. Registrations cover serial/parallel flat/rough PPO and DA, each with Adam/Muon, plus **serial flat and rough AMP**: 18 tasks. There are no parallel/Muon standup AMP registrations.

### 10.1 Fixed episode mode and carryover

Training episodes last **5 s**. The command is one boolean, fixed for the episode. Randomize the first mode with probability 0.5, then **invert at each episode boundary**. This gives alternating episode counts, not necessarily equal time spent in each mode if failures shorten episodes. There is no remaining within-episode activation-delay curriculum.

For enabled resets:

- If the preceding disabled episode ended in an eligible timeout, restore its full terminal `qpos` and `qvel` with probability **2/3**.
- Otherwise use a fresh randomized fall reset; even eligible starts retain a 1/3 fresh-reset probability.
- Eligibility excludes excessive-velocity failures and terrain-boundary timeouts.

Capture the disabled terminal state in a **step event after termination evaluation and before simulator reset**. Normal reset clears simulation/scene state and applies fresh reset events; command reset then restores a selected cache. Merely skipping the random-reset event cannot preserve the state. Clear consumed validity per environment.

**Velocities are preserved.** Carryover does not guarantee a stationary or fully settled get-up start.

### 10.2 Broad randomized falling starts

Serial joints are sampled uniformly within their soft limits, with joint velocity uniform **[-1,+1] rad/s**. For the parallel model, leave **every ankle coordinate**, including active drives and passive rods, at its linkage-consistent default with zero velocity.

Root initialization:

- XY: environment origin plus uniform ±0.5 m.
- Orientation: normalize four independent standard-normal samples; this gives uniform SO(3) orientation.
- Root linear velocity: independent uniform ±0.5 m/s; angular velocity: independent uniform ±1 rad/s.
- Root Z: global static-terrain upper bound + a conservative robot reach radius + uniform **0.02–0.15 m**.

Compute the reach bound once: start root reach at zero; for each descendant add the norm of its parent-relative body offset and twice the norm of each hinge's off-center joint anchor. For every geom, add its body's reach, local geom-position norm, and geom bounding radius; take the maximum. Bound terrain top from transformed static-geom AABBs, or the height of horizontal planes. This avoids per-reset collision queries and places the whole robot above static terrain for arbitrary sampled hinge configurations.

It does **not** prevent self-intersection, nor produce physically plausible running falls. There is no hidden rollout, collision-rejection loop, or pose-state bank.

### 10.3 Observation and disabled-action matching

Actor terms: IMU angular velocity (3), projected gravity (3), joint positions (22), joint velocities (22), previous raw actions (22), standup flag (1). With ten-frame term-major history this is **730**. Critic adds the usual 15 privileged components for **88**. Parallel observations select 22 actuated joints, not all 34 joints.

While disabled, the main objective is still **position-output matching**, not the discussed but unimplemented graceful-fall effort objective:

```text
q_observed = newest cached, noisy actor relative joint-position sample
target_encoder = raw_action*action_scale + default_position
idle_cost = mean((target_encoder - (q_observed + default_position))²)
```

Weight is **-1**, gated to disabled mode. Use the exact cached pre-action sample, including encoder bias and observation noise; do not compare against true simulator position or regenerate noise. Copying the observation numbers directly into raw actions is also wrong because action scales are not one.

### 10.4 Enabled rewards and curricula

Let `flag` be the standup command, `g_b.z` the projected unit gravity Z component, `h` Trunk height above terrain, and `h0=0.5125 m`:

```text
U = clamp((1-g_b.z)/2,0,1)²
H = clamp(h/h0,0,1)²
standing = flag * U * H
pose = exp(-mean((q-q_default)²)/0.6²)
standing_pose = standing * pose
```

Weights: standing **5**; standing pose starts **0.25**, stays there through step **24000**, rises linearly to **1** at **72000**, then holds. This is a small pose prior separate from the main height/upright objective. Neither height nor pose alone earns the full standing reward.

Enabled-only penalties:

- Squared joint acceleration **sum**, initially weight **-1e-8**.
- Squared joint jerk **sum**, initially weight **-1e-12**, where jerk is the difference between successive sampled joint accelerations divided by policy `dt`; skip the first post-reset sample.
- Mean absolute mechanical power `mean(abs(actual_torque * joint_velocity))`, weight **-0.0001**. This is not battery energy or a static holding-effort cost.

Hold acceleration/jerk weights until **96000 steps / iteration 4000**; linearly multiply by 1→5 through **168000 / iteration 7000**, then hold at **-5e-8 / -5e-12**. Parallel terms select only actuated joints.

Gravity training curriculum, for nonnegative step `S`:

```text
gravity_scale = 0.2 + 0.8*min(S/75000,1)
gravity = (0,0,-9.81*gravity_scale)
```

It reaches 1g at iteration **3125**. Update the existing Warp gravity array in place and mirror the CPU model gravity; replacing the array could leave captured simulation graphs using old storage. Gravity is global across worlds, so a partial-reset curriculum update also affects ongoing worlds. **Play removes this curriculum and remains at 1g.**

### 10.5 Region-based contact overload in both modes

Group robot-ground contact forces into six disjoint regions: torso, head subtree, each arm subtree, and each leg subtree. Aggregate contact vectors into each region **before** applying its allowance. Use all four physics-substep samples.

Let nominal robot weight be `W = sum(nominal_body_masses)*9.81 N`. Allow:

- Torso: **W**.
- Each arm and each leg: **W/2**.
- Head: **0 N**.

For each region/substep:

```text
excess = max(norm(net_force_vector)-allowance, 0)
penalty = sum_regions(mean_substeps((excess/100 N)²))
weight = -1
```

Square **before** averaging time samples. Multiple contact points do not multiply allowed support load. Opposing forces can cancel in the net-force aggregation; this is not a sum of contact magnitudes. Allowances remain tied to nominal mass and 1g rather than varying with gravity/mass randomization.

All head-ground force is penalized, even gentle contact. The nonlinear cost discourages concentrated impacts but does not certify internal joint or structural safety. Standup has timeout, excessive-velocity failure, and terrain-bound timeout, but no extra fall/non-foot-contact termination or failure-reward term.

### 10.6 Historical robot isolation

To reproduce the selected old checkpoint, standup uses its own robot factory:

- Restore knee/hip-pitch/hip-roll caps to **112 / 68 / 76 Nm**.
- Restore head gains to **4 / 0.25** and actuator delay to **2–8 physics steps**, hold probability 0.3.
- Recompute action scales from these historical values: knee **0.35**, hip pitch **0.2125**, hip roll **0.2375**, head **0.375**; unchanged groups keep their existing scales.
- Use ordinary fixed-cap actuators, not velocity polynomial torque curves.
- Point head-2 and foot collision geoms back to the original `Head_2`, `Left_Foot`, and `Right_Foot` meshes; recreate the `head_1_collision` mesh geom on body `Head_1`, group 3.
- Preserve original terrain collision settings: contact type/affinity 1, dimension 3, priority 0, friction **(0.01,0.01,0.01)**, `solmix=1`.

This is task-local compatibility code, not a rollback of the shared robot or velocity calibration. Exact collision shapes depend on the named baseline mesh assets. An extra trunk site does not alter mass/kinematics.

### 10.7 AMP compatibility and demonstration scope

Standup AMP uses **47 features**: all 22 relative joint positions, 22 joint velocities, and projected gravity (3), with independent history 10. No base linear velocity, root height, or command flag is included in the discriminator input. Keep random-fall/carryover resets; do not add demonstration-state resets.

Use the entire unsegmented `fallAndGetUp3_subject1_k1_3066f.pkl`: **3066 frames at 30 Hz**, 22 joint positions, `xyzw` root rotations. No mirror/speed augmentation is configured. PPO remains Gaussian, not the velocity mixed distribution; entropy coefficient is **0.001**.

Capture the standup flag **before `env.step()`**, because termination/reset may change the next flag. Reward mixing is:

```text
w = 0.3 if the pre-step flag was enabled else 0
R = (1-w)*R_task + w*dt*style_reward
```

Disabled task reward is therefore not attenuated. This is **flag-gated reward**, not a flag-conditioned discriminator or segmented expert dataset; AMP sample collection/training is not filtered out solely because style reward weight is zero.

Old checkpoint `model_14850.pt` has a discriminator output layer with **129** input features, including the removed minibatch-STD feature; the current discriminator uses 128. For exact actor-only play loading (`load_cfg={"actor": True}`), delegate directly to PPO's strict actor loader and do not load the discriminator. Full legacy AMP training-resume migration is **not implemented**. Do not disable strict actor loading or rename distribution keys to hide an architecture mismatch.

The motion is a visually accepted experimental retarget, not a physically clean demonstration: its stored quality report shows up to **0.180696 m floor penetration**, **718 frames beyond 1 cm**, and **0.048531 m detected self-penetration**. Root-height exclusion hides pure vertical displacement from the discriminator but does not repair self-intersections or velocity discontinuities. Flat demonstrations on rough terrain add another distribution mismatch.

### 10.8 Rough/play settings

Standup's rough generator uses 8×8 m tiles, 10 rows, 4 columns, 20 m border, maximum initial level 2, and equal 0.25 proportions of:

- Flat terrain.
- Pyramid slope 0–0.048, 2 m center platform, 0.25 m border.
- Random roughness ±0.05 m, 0.01 m noise step, 0.25 m border, difficulty scaling.
- Perlin height 0–0.10 m, resolution 0.1 m, horizontal scale 0.2.

The coarser Perlin grid avoids the much larger 160×160 cells of a 0.05 m grid. Play uses a 5×5 tile layout and 10 m border, disables actor observation noise, and uses an effectively infinite episode at 1g.

**Important limitation:** although the rough generator's curriculum flag is enabled for training, this restored standup configuration registers only gravity, standing-pose, and smoothness curricula. It does **not** register a terrain-level advancement term. Do not infer automatic rough-level progression from the generator flag alone.

## 11. Viewer and operational changes

### 11.1 Generic curriculum Progress control

`play.py` supplies the selected task's `max_iterations` and `num_steps_per_env` to the recording-capable Viser viewer. A **Progress** integer slider spans **0 to max_iterations**, initially zero. For value `I`, the desired curriculum step is `S=I*num_steps_per_env`.

Required synchronization:

1. On the first viewer tick, reset after setting `S`, even if checkpoint loading restored a late counter.
2. When the slider changes, set `S` and recompute all registered curricula on the simulation thread under the simulation lock. New randomized start conditions take effect at the next reset.
3. Before each policy step set `common_step_counter=S-1`, since the environment increments it before reward/events/automatic reset. Restore `S` in a `finally` block.
4. Before explicit resets set `S` as well. Use the same paths during ordinary playback and lockstep recording.

This keeps difficulty fixed while physics, episode clocks, gait, head, and arm motion continue. It replaces earlier gravity/ball-only sliders; **there is no current gravity slider**. Removed play curricula cannot be restored by the slider: standup play stays at 1g. Performance-based terrain levels also cannot be reconstructed from iteration alone.

### 11.2 Push controls and status

For the selected robot, Random XY push samples angle uniformly around the circle and speed uniformly **0–3 m/s**; Strong XY push uses **exactly 3 m/s** with random direction. Overwrite root XY velocity, preserving root Z and angular velocity. These are viewer velocity kicks, not the training impulse event from section 6.

Queue the request and apply it on the simulation thread under the lock, then forward derived state. Draw an orange direction arrow **0.6 m** long at the push origin for **one wall-clock second**, accounting for the viewer's scene offset. Remove it on robot selection changes.

When a StandupCommand exists, **Strong push disables standup globally** through its GUI override before applying the velocity kick to the selected robot. The checkbox remains false across resets until manually re-enabled. This global command change versus selected-only physical push is intentional compatibility behavior.

Status adds **Robot speed (XY)**: the selected robot's instantaneous `norm(root_world_velocity[:2])`, rendered to three decimals in m/s at the existing status cadence. It is not filtered, body-relative, or 3D speed.

### 11.3 BallControl play controls

The task-specific panel offers **Random / Receive / Clear / Pass / Shoot**, pass/shot speed **0.2–5 m/s**, and world direction **-180° to +180°**. Apply & Reset starts a fresh episode for the selected robot and persists that robot's override across later resets. Random clears the override and restores training-mode sampling.

Capture the selected environment ID when clicked, not later when the queued action runs. Reset and apply under the simulation lock so a browser selection change cannot affect the wrong robot. Apply command overrides during command reset **before** deciding whether ball velocities should be zeroed. Clear impact/outcome/observation history normally; do not carry kick timing into the new episode. Re-seed recording interpolation endpoints after the reset to avoid interpolating through a teleport.

Play-only command arrows originate at the ball, have fixed **0.75 m** length, and use **blue for Pass / orange for Shoot**. Their direction is world-fixed; length does not encode speed. Receive/Clear have no command arrow. These controls do not modify training commands.

### 11.4 Retry wrappers

Three root scripts have different semantics:

| Script | Initial invocation | After ordinary failure |
|---|---|---|
| `retry_with_resume.sh` | Execute supplied argv unchanged, in current working directory | Replace/append `--agent.resume True`, sleep 10 s, retry same command; no checkpoint search |
| `train_ball_retry.sh` | Fresh 2048-env flat interception PPO | Find newest alphabetically named checkpoint-bearing `k1_ball_interception` run, pin `--agent.load-run` to that folder, resume after 10 s |
| `train_ball_control_retry.sh` | Fresh 2048-env BallControl, or forward supplied initial arguments | Same search, but only under `k1_ball_control` |

The ball scripts change to their own directory, ignore empty run directories, and stop if no checkpoint exists. They select the run folder; the training loader selects its matching checkpoint. Initial extra arguments to the BallControl script are not retained on subsequent retries; the retry argument list becomes resume plus the pinned run.

All stop on success, SIGINT/exit 130, and SIGTERM/exit 143. The generic wrapper also stops on exit 126/127 and replaces either `--agent.resume VALUE` or `--agent.resume=VALUE`. Arguments remain a Bash array; paths/spaces are not reconstructed through `eval`.

Example, **only when deliberately launching training**:

```bash
bash retry_with_resume.sh uv run train Mjlab-Velocity-Flat-DA-Muon-Booster-K1 \
  --env.scene.num-envs 4096
```

A retry loop does not repair an incompatible/corrupt checkpoint. The generic wrapper can turn a failed fresh launch into an attempted old-checkpoint resume; pin compatible run selection or use a plain fresh command after interface changes. It also does not supply checkpoint discovery when none exists.

### 11.5 Save intervals and editor configuration

Velocity and ball PPO/AMP factories save every **200 iterations**, changed from 50; BallControl inherits this. Restored standup intentionally keeps 50. Unrelated configurations already saving every 500 were not changed. This limits future write frequency but does not retroactively prune files.

The only `pyproject.toml` delta against the excluded baseline is:

```toml
[tool.pyright]
venvPath = "."
venv = ".venv"
```

This lets editor analysis resolve the project's environment. It adds no dependency and does not change runtime imports. The dependency revision itself was already pinned in the baseline.

## 12. Reproduction and migration

### 12.1 Snapshot dependencies and runner settings

At this documentation audit, installed versions were **mjlab 1.6.0, MuJoCo 3.11.0, mujoco-warp 3.11.0, Warp 1.15.0, Torch 2.11.0, and rsl-rl-lib 5.5.0**. `pyproject.toml` pins mjlab revision **`b517e0c489139e7fcee95702cfb2b01931264985`**. These are audit-environment versions, not verified historical versions for every checkpoint.

Common retained PPO settings, supplied here to make reimplementation concrete:

| Setting | Value |
|---|---|
| Actor / critic MLP | Hidden widths **512, 256, 128**, ELU, observation normalization |
| Rollout / maximum training length | **24** steps per world / **30000** iterations |
| Learning epochs / minibatches | **5 / 4** |
| Initial learning rate / schedule | **0.001 / adaptive**, desired KL **0.01** |
| PPO clip / value coefficient | **0.2 / 1.0**, clipped value loss enabled |
| Discount / GAE lambda | **0.99 / 0.95** |
| Maximum gradient norm | **1.0** |
| Actor output clipping wrapper | None by default; gait action alone clips to its frequency interval |
| Default Gaussian motor STD | **1.0** |

DA variants enable data augmentation, not mirror loss. Muon variants change the actor/critic optimizer; the AMP discriminator keeps its own optimizer. Velocity uses the mixed distribution/scheduled entropy; ball remains Gaussian with entropy 0.01; standup PPO remains Gaussian with 0.01, while standup AMP uses 0.001.

Velocity AMP retains the same seven locomotion clips and augmentations described in section 8.6, style weight 0.3, and leg-only style features (30 serial / 27 parallel). Unlike ball AMP, velocity AMP retains **motion-pose resets**. Its style mixing includes the same timestep factor. None of these settings makes the policy a clone of a pre-existing teacher network.

### 12.2 Configuration-only inspection, no simulation or training

Run from a repository/environment containing the documented files. This imports task factories but does not construct a simulator, fetch datasets, or start training:

```bash
WANDB_MODE=disabled WANDB_DISABLED=true .venv/bin/python - <<'PY'
import booster_mjlab.tasks
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg

names = [
    "Mjlab-Velocity-Flat-DA-Muon-Booster-K1",
    "Mjlab-Velocity-Flat-ExternalArms-DA-Muon-Booster-K1",
    "Mjlab-Velocity-Flat-ArmTakeover-DA-Muon-Booster-K1",
    "Mjlab-BallControl-Flat-Booster-K1",
    "Mjlab-Standup-Flat-Amp-Booster-K1",
]
for name in names:
    assert name in list_tasks(), name
    env, agent = load_env_cfg(name), load_rl_cfg(name)
    print(name, agent.experiment_name, env.episode_length_s,
          agent.actor.distribution_cfg, agent.save_interval)
PY
```

Fresh arm-training commands, shown as recipes rather than actions performed for this document:

```bash
uv run train Mjlab-Velocity-Flat-ExternalArms-DA-Muon-Booster-K1 --env.scene.num-envs 2048
uv run train Mjlab-Velocity-Flat-ArmTakeover-DA-Muon-Booster-K1 --env.scene.num-envs 2048
```

Do not add resume flags for incompatible existing checkpoints. These two experiment names intentionally isolate the new policies.

### 12.3 Reproducible equation checks

The polynomial code in section 3 is standalone and includes cutoff/sign assertions. This second standalone CPU check covers standing credit, impulse budgeting, bounded frequency initialization, and entropy boundaries:

```python
import math
import torch

def pose(errors):
    return 0.5 ** ((errors.abs().sub(0.05).clamp_min(0) / 0.45)**2).sum()

e = torch.zeros(20)
assert torch.isclose(pose(e), torch.tensor(1.0))
e[0] = 0.5
assert torch.isclose(pose(e), torch.tensor(0.5))
e[1] = 0.5
assert torch.isclose(pose(e), torch.tensor(0.25))

for duration in (0.2, 0.937, 2.0):
    actual_duration = math.ceil(duration / 0.02) * 0.02
    force = 50.0 / actual_duration
    assert math.isclose(force * actual_duration, 50.0)

concentration = torch.nn.functional.softplus(torch.tensor(0.0)) + 1
beta = torch.distributions.Beta(concentration, concentration)
assert torch.isclose(beta.mean - 0.5, torch.tensor(0.0))
assert beta.stddev < math.sqrt(1/12)

def entropy(step):
    p = min(1.0, max(0.0, (step/24 - 7500)/2500))
    return 0.01*(1-p) + 0.001*p

assert math.isclose(entropy(180000), 0.01)
assert math.isclose(entropy(210000), 0.0055)
assert math.isclose(entropy(240000), 0.001)
```

For a full reimplementation, also test:

- Actual observation-manager term order, ten-frame cache behavior, partial resets, and symmetry applied twice returning the original values.
- Force limits written to the correct actuator slots with both signs of speed; unchanged gains/scales; fresh bridge storage after model expansion.
- One gait update per policy call, zero standing phase, mirrored half-cycle, and reset masking of frequency differences.
- Entire arm phase lifecycles, speed/target bounds, encoder bias, policy handback, and ownership-masked rewards.
- Ball substep rising edges, one-time payouts, zero-command modes, target-segment crossing, frozen curriculum clocks, and histories isolated across partial resets.
- Standup pre-reset terminal-state capture, eligible carryover, disabled cached-input matching, and pre-step AMP mode gating.
- Eager deterministic inference against ONNX/TorchScript with normalization embedded exactly once and the correct motor/frequency metadata split.

These are behavior checks, not an invitation to run a large training stress test. The implementation work used temporary checks rather than adding a repository test suite.

### 12.4 Showcase artifact identities and playback

The two selected policies require different tasks even though both actor inputs have width 730:

| Artifact | Required task | SHA256 |
|---|---|---|
| `logs/rsl_rl/k1_velocity_symmetric_muon/2026-11-03_18-35-45/model_28000.pt` | `Mjlab-Velocity-Flat-DA-Muon-Booster-K1` | `6189acbc527a229374dd04f4c746ec8fec7c3fe42dd6429918953a6be5ee9a7b` |
| `logs/rsl_rl/k1_standup_amp/2026-10-29_13-12-52/model_14850.pt` | `Mjlab-Standup-Flat-Amp-Booster-K1` | `6ac33a4e06a0a34e69413400aa176f0d7bab379109c7e26616f6e31e441a07ac` |
| `../GMR/local_standup/fallAndGetUp3_subject1_k1_3066f.pkl` | Standup AMP motion dependency | `97d63661b00168451d6da305fa7be26f16d9bd774bfa9d7f5f08642a9d5b60bc` |

Playback recipes, not run by this documentation task:

```bash
WANDB_MODE=disabled WANDB_DISABLED=true uv run play \
  Mjlab-Velocity-Flat-DA-Muon-Booster-K1 --viewer viser --env.scene.num-envs 1 \
  --checkpoint-file logs/rsl_rl/k1_velocity_symmetric_muon/2026-11-03_18-35-45/model_28000.pt

WANDB_MODE=disabled WANDB_DISABLED=true uv run play \
  Mjlab-Standup-Flat-Amp-Booster-K1 --viewer viser --env.scene.num-envs 1 \
  --checkpoint-file logs/rsl_rl/k1_standup_amp/2026-10-29_13-12-52/model_14850.pt
```

The GMR pickle path is resolved relative to the repository's parent, not downloaded automatically as part of this change. Preserve the artifact or adjust the explicit configuration. The retargeter setup and discarded CMU soccer-kick candidates live outside this repository; the CMU clips are **not** training references for these ball tasks.

### 12.5 Incompatible checkpoints and external control

| Change | Why unchanged resume/deployment is unsafe |
|---|---|
| Actor history 1→10 | Different input size and term-major layout |
| Frequency action/phase observations | Different outputs and stateful deployment clock |
| Head exclusion | New joint mapping and independent head controller |
| Gaussian→mixed Beta | Different output-head width, parameters, log-probability/KL/storage; fresh training required |
| ExternalArms / ArmTakeover | Different dimensions/ownership semantics; retain sensed arm state and generate ownership flag |
| Shared motor changes | Different physical caps, head gains, delays, and action scales; old artifacts need their run snapshots |
| Old standup AMP discriminator | Removed minibatch-STD feature; actor-only showcase loading does not migrate training state |

A `std_param` versus `motors.std_param` strict-load error is evidence of a Gaussian/mixed-distribution mismatch, not something to fix by suppressing missing keys. Equal observation width alone is not compatibility: standup 730→22 and velocity 730→21 have different feature meanings, actions, dynamics, and controllers.

The showcase puts two task families and compatible playback configurations in one branch. It does **not** implement a single simulator that hot-swaps these policies, a recovery-to-walking state machine, or a combined deployed controller.

## 13. Validation and limitations

### 13.1 Evidence accumulated during implementation

Completed checks include:

- Polynomial double-precision reference versus float32 batched sweeps; maximum observed error about **0.000545 Nm**. Serial native actuator indexing, directional saturation, startup/write callbacks, and model-storage replacement checks passed. Parallel parameter packing passed separately.
- Existing velocity train/play configurations, mixed-distribution density/entropy/KL/gradient tests, Adam/Muon PPO and AMP CPU updates, checkpoint entropy-clock restore, and deterministic ONNX/TorchScript parity.
- New arm variants: **8 real CPU environments per variant over 1600 action steps**, full phase/target/ownership/reset checks; **24 CPU physics steps** and one real Muon/DA PPO update; finite parameters; export parity **650→13 / 740→21**. The 1600 action calls are not claimed as 1600 full physics rollouts.
- Normalized comparison of all **76 pre-arm task configurations** before/after adding arm variants. The audit snapshot has **78 total registrations**; existing configurations were unchanged by the arm addition.
- Serial/parallel ball configuration/geometry/history/symmetry/reset checks, native foot/non-foot contact checks, and earlier short CUDA interception smoke rollouts. These were not long-run robustness tests of every subsequent configuration.
- Standup historical geometry/inertia/actuator parity and strict selected-checkpoint inference. Approved brief one-environment CUDA showcase playback held standup upright for 10 s plus a finite 2 s disabled trial; velocity remained finite for 6 s across standing/forward/turn commands with no main-trial resets.
- Viewer/reset/recording coordination, shell retry behavior including signals, and Ruff/diff checks for the corresponding changes.

For this document, both standalone Python equation examples and the configuration-inspection example passed; all **78 registrations / 156 train-play configurations** constructed. Documented polynomial coefficients/cutoffs matched source, internal links/fences passed, and SHA256 guards confirmed the pre-existing uncommitted code was unchanged.

The documentation task itself only audits files, configurations, equations, and artifacts. It does not launch training, alter live processes, or repeat GPU playback. Temporary historical test scripts are not guaranteed to remain available on another machine; the specifications/check matrix above explain what must be recreated.

### 13.2 Known limitations and bug report

- **Confirmed, pre-existing parallel model issue:** the shared `k1_parallel.xml` references `Head_2_Collision` without declaring that mesh. Native compilation of ordinary parallel configurations is blocked. Some earlier checks injected a declaration only in a temporary test fixture; that is not a repository fix. Standup's historical spec substitutes the old mesh and was compiled separately. Do not advertise all parallel tasks as runtime-ready merely because their factories import.
- **Confirmed compatibility limit:** full old standup AMP training resume is unsupported; only strict actor-only playback bypasses the incompatible discriminator.
- **Confirmed configuration gap:** rough standup has no registered terrain-level progression term, despite the generator curriculum flag.
- **Unresolved runtime issue:** earlier ball training failed in global constant recomputation (`set_const` / Warp `solve_LD`, ctypes “abstract class”). Radius/mass reset still triggers this path, including mass-only BallControl resets. No identified fix or isolated performance benchmark is supplied here.
- **Unproven training diagnoses:** standing collapse, action-rate/posture tradeoffs, frequency spread, and ball body-caging prompted changes, but individual reward weights were not established as unique causes. Short diagnostics and aggregate logs are not broad causality/robustness evidence.
- **Physical limits:** polynomial curves and random pushes are experimental, external-arm targets can collide, broad fall resets can self-intersect, and the standup demonstration penetrates ground/body geometry. No collision-free or hardware-safe guarantee is implied.

Earlier CPython native crashes/NaNs were not established to be fixed by these changes. Constraint capacities, collision buffers, policy numeric validity, and interpreter/runtime faults must be diagnosed separately.

### 13.3 Explicitly not implemented

No automatic ball-kick policy chaining, realistic motion-clip running-fall reset bank, phase-labeled standup discriminator, graceful-fall torque objective replacing idle position matching, hard stance-width safety rule, explicit slow-gait reward, calibrated DC/thermal motor model, or velocity arm variants beyond the two flat serial DA-Muon registrations are included.

## 14. Source coverage map

Paths below are implementation pointers, not prerequisites for understanding the preceding specification. All are relative to the repository root unless prefixed otherwise. Package `__init__.py` files provide registration/import routing; they do not imply additional behavior omitted from the relevant task section.

| Changed file or family | Documented responsibility |
|---|---|
| `pyproject.toml` | Pyright environment selection, 11.5 |
| `retry_with_resume.sh`, `train_ball_retry.sh`, `train_ball_control_retry.sh` | Retry semantics and experiment isolation, 11.4 |
| `src/booster_mjlab/amp/algorithms/amp_ppo.py` | Polymorphic `construct_algorithm` factory, 5.6 / 10.7 |
| `src/booster_mjlab/mdp/terminations.py` | Excessive-velocity failure, 4.1 |
| `src/booster_mjlab/rl/exporter_utils.py` | Controlled/observed joint metadata, independent ownership, gait metadata, 5.7 |
| `src/booster_mjlab/robots/booster_k1/k1_constants.py` | Nominal caps, head gains, actuator delays, 3.1–3.2 |
| `src/booster_mjlab/robots/booster_k1/torque_speed.py` | Optional polynomial model/packing/evaluation within inherited limiter, 3.3–3.5 |
| `src/booster_mjlab/robots/booster_k1/xmls/k1.xml` | Trunk site and sole comment, 4.4 |
| `src/booster_mjlab/scripts/play.py`, `src/booster_mjlab/viewer/viser_recorder.py` | Progress, pushes, status, queued selected resets, 11.1–11.3 |
| `src/booster_mjlab/tasks/velocity/velocity_env_cfg.py` | History/actions/reward/termination/event/curriculum integration, 4–6 |
| `src/booster_mjlab/tasks/velocity/config/k1/{__init__,env_cfgs,rl_cfg,torque_curves}.py` | Registration, 20-joint selection, model conversion, runner/distribution and curves, 3–6 |
| `src/booster_mjlab/tasks/velocity/config/k1_parallel/env_cfgs.py` | Parallel actuated-joint selection and torque model conversion, 3 / 5 |
| `src/booster_mjlab/tasks/velocity/config/k1/arm_cfg.py` **(uncommitted new file)** | Two isolated arm task configurations, 7 |
| `src/booster_mjlab/tasks/velocity/mdp/{actions,gait,observations}.py` | Head controller, frequency history/phase, layout/history symmetry, 5 |
| `src/booster_mjlab/tasks/velocity/mdp/{rewards,curriculums,events}.py` | Velocity scores, continuous command limits and impulse sampling, 6 |
| `src/booster_mjlab/tasks/velocity/mdp/arm_control.py` **(uncommitted new file)** | Arm state machines and reward ownership wrappers, 7 |
| `src/booster_mjlab/tasks/velocity/rl/{distribution,ppo}.py` | Mixed Gaussian/Beta and entropy subclasses, 5.5–5.6 |
| `src/booster_mjlab/tasks/ball_interception/ball.py`, `ball_interception_env_cfg.py` | Ball asset and command-free environment, 8 |
| `src/booster_mjlab/tasks/ball_interception/config/` | Serial/parallel variants, optimizer configs, AMP observations without demo resets, 8.6 |
| `src/booster_mjlab/tasks/ball_interception/mdp/{events,observations,rewards,terminations}.py` | Per-world resets, Ground/noise/symmetry, control/metrics and failure detection, 8.1–8.5 |
| `src/booster_mjlab/tasks/ball_interception/rl/` | Shape-derived AMP runner/export routing, 8.6 |
| `src/booster_mjlab/tasks/ball_control/{__init__,env_cfg}.py` | Separate PPO registration, ball size/collider/sensor wiring, 9 |
| `src/booster_mjlab/tasks/ball_control/mdp/{command,observations}.py` | Mode/GUI/tracker state and expanded observation symmetry, 9.1–9.2 / 11.3 |
| `src/booster_mjlab/tasks/ball_control/mdp/{rewards,metrics,terminations}.py` | Mode-conditioned scores, outcome/contact metrics and failure gates, 9.3–9.4 |
| `src/booster_mjlab/tasks/standup/standup_env_cfg.py`, `config/` | Restored registrations, historical robot/terrain/runner isolation, 10 |
| `src/booster_mjlab/tasks/standup/mdp/{standup_command,events}.py` | Episode alternation, terminal carryover, falling resets and GUI flag, 10.1–10.2 |
| `src/booster_mjlab/tasks/standup/mdp/{observations,rewards,curriculums}.py` | Boolean/history symmetry, cached matching, standing/contact costs and schedules, 10.3–10.5 |
| `src/booster_mjlab/tasks/standup/rl/runner.py` | Pre-step style gating and actor-only legacy checkpoint loading, 10.7 |

To independently inventory this snapshot's scope:

```bash
git diff --stat b57b56764d43e6a865db20dfcd22698c6035fe9b
git diff --name-only b57b56764d43e6a865db20dfcd22698c6035fe9b
git ls-files --others --exclude-standard
```

The diff lists **70 tracked source/config/script paths** at this snapshot, plus the **two new arm files** not yet tracked. The final command also shows this document and unrelated `MUJOCO_LOG.TXT`; the simulator log is not part of the implementation. No task source changes, commits, package installation, or training runs are required merely to read or validate this document.
