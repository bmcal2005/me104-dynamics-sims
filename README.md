# ME104 Dynamics Simulations

Python simulations of lecture examples and problem-set problems from **ME104 (Engineering Mechanics II: Dynamics) at UC Berkeley, taught by Prof. Ken Kamrin**, built to study for the final.

All problems and lecture setups are Prof. Kamrin's. The idea of turning the lecture examples into simulations came from [kianteymouri/me104_simulations](https://github.com/kianteymouri/me104_simulations) (MATLAB).

What this version adds:

- **The derivation lives in the file.** Each script opens with the setup, the free-body or energy reasoning, and the equations of motion, written the way you'd write them on an exam.
- **Every sim checks itself.** It prints a quantity that physics says must hold: energy or angular momentum stays constant, the numerical answer matches the closed form, or the velocity-analysis formula matches a numerical derivative. If the derivation were wrong, the check would fail.
- **Lagrange problems are set up from KE and PE.** `common.lagrange_eom` takes KE and PE (sympy) and does the Euler–Lagrange step, so the code follows the same steps you'd do on paper.

## Run it

```bash
pip install -r requirements.txt
python sims/l40_double_pendulum.py                 # opens the animation
python sims/l40_double_pendulum.py --save dp.gif   # writes a GIF (.mp4 works too if ffmpeg is installed)
python render_all.py                               # runs every check and writes all GIFs to gifs/
```

Parameters are constants at the top of each file. Change them and rerun.

## The simulations

| File | Topic | What it shows | Self-check |
|---|---|---|---|
| `l02_car_on_incline` | Constraint kinematics | The car always moves faster than the rope (v / cos ψ) and speeds up sharply under the pulley | closed-form ṡ vs numerical |
| `l06_ball_in_spinning_tube` | Polar coordinates, drag | The ball always flies out; the wall force is pure Coriolis, 2mṙω | closed-form r(t) vs ODE solve |
| `l07_block_lifted_by_rope` | Newton + work–energy | Minimum tension T_min to lift the block level with the supports | KE + PE − work by T |
| `l08_mass_on_spring_table` | Central force, polar | Rosette orbit; speeds up whenever r shrinks | angular momentum, KE + PE |
| `l09_stick_slip_block` | Static vs kinetic friction | Sawtooth stick-slip, with mode switching done by events instead of a velocity tolerance | slip count, peak speed |
| `l12_ball_in_spinning_cone` | Cylindrical coordinates, friction relative to a moving surface | Ball slides down, gets spun up, then climbs out | normal force from eliminating r̈ |
| `l14_bar_spring_rope` | Angular momentum about a fixed point | Constant-tension rope acts as a conservative force with PE = T·(rope length) | KE + PE (spring + rope) |
| `l16_kepler_orbit` | Orbits, conic sections | Integrates F = ma and lands exactly on r = p/(1 + e cos θ); equal-area wedges | h, energy, path vs conic |
| `l18_three_body` | N-body gravity | Figure-eight orbit, Kepler limit, binary, Pythagorean chaos (`PRESET`) | energy, momentum, angular momentum |
| `l24_newtons_cradle` | Impact, restitution | 1, 2 or 3 balls in = same number out; set e < 1 to watch it die out | KE + PE (e = 1) |
| `l28_wheels_coupling_bar` | Rigid-body kinematics, rolling | Two different wheels linked by a bar; ω₂ from velocity analysis | bar length, ω₂ formula vs numerical |
| `l40_double_pendulum` | Lagrange's equations | Chaos: a twin started 0.001 rad away splits off after ~3 s | KE + PE |
| `pset1_fireworks` | Quadratic drag | Two drag levels; drag drops the best launch angle below 45° | c = 0 vs parabola |
| `pset6_triple_pendulum` | Lagrange, 3 DOF | m, 2m, 3m on l, 2l, 3l | KE + PE |
| `pset6_cylinders_in_halfpipe` | Lagrange + rolling | Rolling adds spin KE: ¾ m(R − r)²α̇² per cylinder | KE + PE |

Lecture numbers follow the course numbering of the examples; adjust them if your notes differ.

## Layout

```
sims/common.py      animation, the "did it stay constant?" report, Lagrange helper
sims/lNN_*.py       lecture examples (NN = lecture number)
sims/psetN_*.py     problem-set problems
render_all.py       run everything, write gifs/
```
