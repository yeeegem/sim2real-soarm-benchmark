# How the simulated demonstrations were recorded

This document explains, step by step, how the 1000-episode simulated dataset
(`recordings/sim_redcubes_bluecup`, 174 000 frames) was produced: how the scene is
built and randomized, how the expert trajectory is *chosen* (waypoints, IK, timing,
grasp), what is logged, and which episodes are kept.

Everything below is driven by three files — `configs/scene.yaml` (geometry, cameras,
home pose), `configs/randomization.yaml` (per-episode jitter), and
`sim2real_soarm/sim/expert.py` (the trajectory) — plus the recorder
`sim2real_soarm/data/record.py`.

The whole dataset was generated with one command:

```bash
scripts/generate_demos.sh 1000 --workers 8
# = MUJOCO_GL=egl uv run python -m sim2real_soarm.data.record \
#       --num-episodes 1000 --out recordings/sim_redcubes_bluecup --workers 8
```

---

## 0. The one constraint that fixes every other decision

The dataset must be **schema- and unit-identical** to the real dataset
[`yeeegem/redcubes_bluecup`](https://huggingface.co/datasets/yeeegem/redcubes_bluecup),
because a policy trained on it is deployed on the real SO-ARM101 with no adaptation.
So the recording is pinned to:

| | value |
|---|---|
| features | `observation.images.front`, `observation.images.wrist` (480×640×3 video), `observation.state` (6), `action` (6) |
| fps | 30 |
| `robot_type` | `so_follower` |
| motor order | `[shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper]` |
| units | joints 1–5 = absolute **degrees**; gripper = **RANGE_0_100** |
| task string | `"Pick up a red cube and put it in the blue cup"` |

`build_features()` in `data/record.py:35` writes exactly that schema; the units bridge
is `sim/kinematics.py` (`qpos_to_state` / `state_to_ctrl`). Both state *and* action are
absolute joint targets in LeRobot calibrated units — never deltas, never radians.

---

## 1. Build the scene (once per process)

`sim2real_soarm/sim/scene.py` composes the model with MuJoCo's `MjSpec` editing API
rather than XML templating:

1. Load the vendored official SO-ARM101 MJCF `assets/so101/so101.xml`.
2. Widen the joint/actuator limits to the *calibrated real* range of motion
   (`kinematics.apply_reachable_ranges`) — the CAD limits are slightly tighter than
   what the real arm actually reaches, and the sim must be able to reproduce every
   real pose.
3. Add the table (top surface at z = 0), three white walls (far +x, ±y; the operator
   side is open), two directional lights.
4. Add two 3 cm red cubes and a **procedural cup** — a bottom disk plus 20 thin box
   wall segments forming a real interior cavity, so a cube can actually fall *into* it
   and the success check is physical, not scripted.
5. Add the two cameras: `front` (top-mounted, ~0.58 m above the workspace centre,
   looking straight down) and `wrist` (parented to the gripper body, pose taken
   verbatim from the community-standard SO101 hex-nut mount), both 640×480.
6. Recolour the MJCF's printed parts from yellow to white to match the real printed arm.
7. Add two grasp sites at fingertip depth: `tcp` (the IK target, offset so the fixed
   jaw clears the cube on descent) and `grasp_snug` (where the cube ends up once the
   moving jaw pushes it against the fixed jaw).
8. Add one inactive weld equality per cube — the grasp abstraction, see step 5.

Frame convention used everywhere: **arm base at origin, table top at z = 0, arm reaches
toward +x, left cube = +y, right cube = −y.** The left/right labelling is fixed, which
is what makes the mode-balance metric `|P(left) − 0.5|` well defined.

Collision masks are deliberately non-physical (`_apply_collision_masks`): the arm
bodies collide with *nothing*, while table–cube, table–cup, cube–cube and cube–cup
contacts stay on. The bulky arm meshes would otherwise false-collide with the table
when the slim fingers reach a cube lying flat on it. Since grasping is done by a weld
(step 5), losing finger friction costs nothing in sim.

---

## 2. Sample the episode layout (bimodal by construction)

`sample_layout()` in `sim/expert.py:174`, ranges from `configs/scene.yaml`:

| quantity | range |
|---|---|
| cube x (both) | 0.16 – 0.26 m |
| left cube y | +0.05 – +0.16 m |
| right cube y | −0.16 – −0.05 m |
| cube yaw (each, independent) | ±45° |
| cup x | 0.30 – 0.36 m |
| cup y | −0.04 – +0.04 m |
| target cube | left / right |

Two choices here matter:

- **The cube regions are wide, with a gap kept around y = 0.** An earlier, narrower
  sampling let a single "average" reach land close enough to a cube that the policy
  could ignore the cameras. Widening the regions removes that shortcut: the arm must
  localize the cube visually. The gap around y = 0 keeps the two modes visually
  distinct and clear of the cup.
- **A cube has 90° symmetry**, so ±45° yaw already spans every distinct appearance —
  more visual variety without rotated footprints overlapping.

The target is **not** a coin flip during recording. The recorder forces the
under-represented side each attempt:

```python
forced = "left" if chosen["left"] <= chosen["right"] else "right"   # record.py:101
```

so the *kept* dataset is exactly 500 left / 500 right regardless of how many attempts
were discarded. (A free coin flip would drift by a few percent, and the whole benchmark
is about mode balance, so the prior is nailed down exactly.) The standalone sampler
still does 50/50 randomly when `target=None`, which is what the tests check.

---

## 3. Randomize the episode

`sim/randomization.py` mutates the compiled `MjModel` in place, once per episode,
before recording. Ranges live in `configs/randomization.yaml`:

- **Lighting** — per-light diffuse 0.45–0.9, global ambient 0.1–0.4, light positions
  jittered ±(0.25, 0.25, 0.15) m.
- **Colours** — per-channel additive jitter around the scene base colours: cube ±0.07,
  cup ±0.10, table ±0.06, wall ±0.05. Small enough that red stays red and blue stays
  blue (the task instruction names the colours).
- **Front camera** — jitter is deliberately *anisotropic*: x/y ±5 mm and aim ±5 mm are
  tiny, but **z is jittered ±0.10 m** (≈0.48–0.68 m). The sim camera can never match the
  real C920 exactly, and the real lab camera's height is both higher than the sim
  default and uncertain, so the height sweep is what makes the visual features survive
  transfer. FOV ±1.5°.
- **Wrist camera** — mount offset ±6 mm on each axis, FOV ±5°, orientation kept.
- **Physics** — cube tangential friction sampled 0.6–1.2, cube mass scaled 0.8–1.3×.

Two more randomizations are applied by the *recorder* to the logged values, not to the
model (`record.py:110-117`):

- **Proprioception noise** — Gaussian σ = 2.5° added to `observation.state[:5]`
  (actions are left clean, `action_noise_deg: 0.0`). Raised from 0.5° on purpose: with
  clean state, joint angles predict the next action almost perfectly and the policy
  learns to replay a trajectory off proprioception instead of looking at the cameras —
  which is exactly the mechanism behind mode collapse.
- **State dropout** — with probability 0.2, the entire `observation.state` is zeroed for
  that frame. The real arm always sends valid state at inference, so this only removes
  the crutch during training and forces the action to be grounded in the images.

---

## 4. Choose the trajectory

This is the part that most determines what the policy learns. The expert is a
**feed-forward joint-space plan**, not a closed-loop controller: it solves IK at a
handful of key poses, linearly interpolates between them, and hands the recorder a
`(T, 6)` array of setpoints. It is pure planning, so it is deterministic given the
layout, and the same plan can be replayed or inspected offline.

### 4.1 The waypoints

Nine segments (`ExpertConfig`, `sim/expert.py:26`). Heights are the z of the `tcp`
fingertip site, table top at z = 0; the cube centre is at z = 0.015.

| # | segment | goal pose | gripper | steps @30 Hz |
|---|---|---|---|---|
| 1 | reach | above target cube, z = 0.075 | open 42 | 28 |
| 2 | descend | onto the cube, z = 0.020 | open 42 | 16 |
| 3 | grip dwell | hold pose | → closed 19 | 12 |
| 4 | lift | straight up, z = 0.12 | closed | 16 |
| 5 | transport | above the cup, z = 0.13 | closed | 32 |
| 6 | place | down to release height, z = 0.10 | closed | 16 |
| 7 | release dwell | hold pose | → open 42 | 12 |
| 8 | retreat | up, z = 0.15 | open | 12 |
| 9 | return home | the configured home pose | open | 30 |

**Total 174 steps = 5.8 s per episode**, identical for every episode (1000 × 174 =
174 000 frames — a fixed episode length, which also makes chunked action-horizon
training well-behaved).

Why these numbers:

- **Fingertip, not finger-base, as the grasp reference.** The SO-ARM101's fingers are
  long; targeting a point between the finger bases drives the fingertips ~65 mm through
  the table. Both grasp sites sit at the fingertip depth (local z = −0.105) so the whole
  gripper stays above the table.
- **`grasp_z = 0.020` with the cube centre at 0.015** — the fingertip ends level with
  the cube, gripper body well clear of the table.
- **`place_z = 0.10`, cup rim ≈ 0.075** — release above the rim so the claws drop the
  cube in without clipping or tipping the cup. An earlier lower release tipped it.
- **Gripper 42 open / 19 closed, in RANGE_0_100.** These are not "fully open / fully
  closed": they were picked to match the real dataset's open band and, when closed, to
  leave the moving jaw touching a 3 cm cube after it has been snugged against the fixed
  jaw. Larger closed value → a visible gap; smaller → the jaw clips into the cube.
- **Return home in every episode.** The home pose is `shoulder_pan = 0`, i.e. the arm
  points down the middle — so every episode both starts and ends at the same ambiguous
  pose from which either mode is equally plausible. That's what keeps the recorded
  distribution genuinely bimodal instead of biased by the start state.
- **Durations are asymmetric on purpose:** transport (32) is the longest because it is
  the largest displacement; the two dwells (12 each) exist so the *gripper closing and
  opening are visible over several frames* — a single-frame gripper jump is hard for a
  chunked action policy to imitate.

### 4.2 The IK

`sim/ik.py` — damped least squares on the 5 positioning joints, 100 iterations,
tolerance 1e-3, damping 0.04, step clip 0.3, joint limits enforced by clamping.

Two IK modes are used, and which one applies where was a deliberate choice
(`_ik_arm`, `sim/expert.py:90`):

- **Grasp phases (pregrasp, grasp, lift) are solved with a vertical orientation
  constraint** (`target_mat = I`, `ori_weight = 0.5`): claws straight down. A top-down
  approach is the stable, non-slip grasp and it looks right on camera.
- **Carry/place phases (transport, place, retreat) are position-only**
  (`ori_weight = 1e-6`). With 5 DOF, a full 6-D pose target is over-constrained; forcing
  verticality out at the cup (x ≈ 0.30–0.36) makes the target unreachable and DLS
  returns a contorted at-limit pose. Position-only IK is the only thing that reaches the
  far cup cleanly, and orientation there is irrelevant because the cube is welded.

Every keyframe is solved on a **dedicated scratch `MjData` re-seeded at the home pose**,
not warm-started from the previous solve. Chaining solves let the arm drift into
contorted branches at the limits; re-seeding makes every waypoint pick the same clean
IK branch the standalone solver finds. (`MjData` is re-created rather than deep-copied —
deep-copying `MjData` corrupts it.)

### 4.3 Interpolation

`_stitch()` linearly interpolates in **joint space** from the current waypoint to the
next over the segment's step count. Dwells are the same waypoint repeated with only the
gripper value changing. Joint-space interpolation (rather than Cartesian) means the
recorded actions are smooth in exactly the space the policy predicts.

---

## 5. The grasp: a weld, not friction

Reliable frictional grasping of a 3 cm cube with the SO-ARM101's long, bulky gripper is
unstable in MuJoCo. Instead, at the start of the grip dwell the expert **welds** the
cube to the gripper (`Scene.attach`, `scene.py:347`):

1. Snap the cube's free-body pose onto the `grasp_snug` site — i.e. the pose it would
   have after the moving jaw pushed it flat against the stationary jaw — and zero its
   velocity. This makes the grasp exact regardless of position-control tracking lag.
2. Compute the cube's pose relative to the gripper and write it into the weld equality's
   `eq_data` (relative position + relative quaternion), then activate the constraint.

`Scene.detach` deactivates it over the cup, and the cube falls the rest of the way under
normal physics.

Fixed event steps, derived from the segment durations:

- `attach_step = reach + descend = 44` (first frame of the grip dwell)
- `detach_step = 44 + grip_dwell + lift + transport + place = 120` (first frame of the
  release dwell)

What this preserves and what it costs:

- **Preserved:** the demonstrations are visually correct for imitation learning — the
  fingers close, the cube tracks the gripper, and the cube's free-body physics (resting
  on the table, dropping into the cup, tipping the cup) are untouched. The success check
  is a genuine physical test.
- **Cost, and it shows up on the real arm:** the demos never teach *robust frictional
  grasping*. The co-trained policy's dominant real-world failure is grasp slip (9 of its
  14 failures) — it reaches and closes on the right cube, then drops it in transport.
  See the README's failure-mode table.

---

## 6. Record the episode

Per episode, `record.py:97-146`:

```
sample layout (forced side) → scene.reset(layout) → dr.apply(rng) → expert.plan(layout)
for i, setpoint in enumerate(plan.setpoints):     # 174 iterations
    log frame:
        observation.images.front  = scene.render("front")    # 640×480 RGB
        observation.images.wrist  = scene.render("wrist")
        observation.state         = scene.get_state() + noise, maybe zeroed
        action                    = setpoint                  # the commanded target
        task                      = "Pick up a red cube and put it in the blue cup"
    scene.step(setpoint, n_substeps=17)
    if i == attach_step: scene.attach(target)
    if i == detach_step: scene.detach(target)
```

Note the ordering: **the observation is captured *before* the step that the action
commands**, which is the standard `(o_t, a_t)` convention and matches the real
teleoperated recording.

**Timing.** MuJoCo's timestep is the default 2 ms; `n_substeps = 17` gives 34 ms of
simulated time per logged frame, and the dataset declares 30 fps (33.3 ms). That ~2%
discrepancy is deliberate slack — 17 substeps is what the position actuators need to
track the setpoint without lag — and is far below anything a 30 Hz policy notices.

**Success filter.** After the 174 planned steps, the last setpoint is held for 40 more
steps to let the cube settle, then `Scene.cube_in_cup(target)` checks the cube's centre
is radially inside the cavity and between one cube-half-height and the cup rim. If it
fails, the whole episode is **discarded** (never written) and another attempt is made
with a fresh layout. Only successful demonstrations enter the dataset. The attempt
budget is `3 × num_episodes`; in practice the expert succeeds well above 80% (asserted
by `tests/test_expert.py`), so the budget is never close to binding.

---

## 7. Parallel generation and merge

`--workers N` (`record_parallel`, `record.py:162`) splits the episode count into N shards,
each generated in its own **spawned** process with its own MuJoCo/EGL context, then
merges them with LeRobot's `aggregate_datasets` and deletes the shard dirs. Episodes are
independent, so this scales roughly linearly until GPU rendering or video encoding
saturates.

Seeding: the single-process path uses `np.random.default_rng(seed)`; shard *i* uses
`seed + i * 10007` so shards never share a random stream. With a fixed seed and worker
count the dataset is reproducible.

`ProcessPoolExecutor` is used rather than `multiprocessing.Pool` because its workers are
non-daemonic — each shard still needs to spawn LeRobot's video-encoder child processes.

Output: `recordings/sim_redcubes_bluecup`, 1000 episodes / 174 000 frames, AV1-encoded
480×640 video per camera at 30 fps.

---

## 8. Verify before training

```bash
# replay one episode to a GIF and print state/action ranges
uv run python scripts/replay_dataset.py --episode 0 --out episode0.gif
uv run python scripts/replay_dataset.py --episode 0 --camera wrist --out wrist0.gif

# render the scene / cameras as stills, or orbit interactively
uv run python scripts/view_scene.py                 # -> scene_views/{front,wrist,overview}.png
uv run python scripts/view_scene.py --interactive

# headless test suite: schema, units, scene, randomization, and real expert rollouts
MUJOCO_GL=egl uv run --extra dev pytest tests/ -q
```

What to look at in the replay: the state/action ranges must sit inside the real arm's
calibrated degree ranges, the gripper must move between ~19 and ~42 in RANGE_0_100, and
the wrist view must show the cube centred between the claws at grasp. `tests/
test_dataset_schema.py` checks the written dataset against the real dataset's schema;
`tests/test_expert.py` runs live rollouts and asserts ≥80% success *and* that both modes
appear.

---

## 9. Optional: the co-training mix

`scripts/build_cotrain_dataset.py` builds `recordings/cotrain_sim_real` = the 1000 sim
episodes (1×) + the 100 real episodes (3× oversampled), after normalizing the real
copy's feature `info` blocks and rewriting its task string to match sim exactly
(`aggregate_datasets` requires byte-equal feature dicts). Result: 1300 episodes /
272 451 frames, real ≈ 36% of frames, so every shuffled batch is a sim+real mix. This is
the variant that reached 53% on the real arm.

```bash
uv run python scripts/build_cotrain_dataset.py --real-oversample 3
```

---

## Summary of the design decisions

| decision | reason |
|---|---|
| forced alternating target | kept dataset is exactly 50/50 left/right — the benchmark measures mode balance |
| wide cube sampling regions | kills the "average reach" shortcut; forces visual localization |
| home pose down the middle, start and end | neither mode is favoured by the start state |
| vertical IK for grasp, position-only for carry | 5 DOF can't do a vertical pose at the cup; a full-pose target there gives contorted at-limit solutions |
| scratch `MjData` re-seeded per waypoint | avoids IK branch drift across chained solves |
| weld grasp | frictional 3 cm grasping is unstable in sim; visually faithful, but leaves grasp slip as the real-world failure |
| arm collides with nothing | bulky arm meshes false-collide with the table; irrelevant given the weld |
| 2.5° state noise + 20% state dropout | breaks the proprioceptive shortcut behind mode collapse |
| large front-camera *height* jitter, small x/y | the real camera height is higher than sim and uncertain; that axis is the transfer-critical one |
| discard failed episodes | the dataset contains only successful demonstrations |
| absolute degrees + RANGE_0_100 | byte-compatible with the real dataset → zero-shot deployment |
