# PSO for the Zakharov function

Lab work 2, "Models and Algorithms of Swarm Intelligence", KhNURE. Variant 9.

Particle Swarm Optimization minimizes the Zakharov function

f(x) = sum x_i^2 + (sum 0.5 i x_i)^2 + (sum 0.5 i x_i)^4, d = 25, x_i in [-5, 10],

global minimum f(0) = 0.

Experiment of the variant: stopping criteria, a fixed number of iterations vs |delta best| < 1e-8 during 100 iterations.

## Files

- `pso.py` - Zakharov function and gbest PSO with velocity limit, clipping at the bounds and two stopping criteria
- `experiments.py` - experiments: `base`, `params`, `stop` (20 runs with different seeds each)
- `visualize.py` - animation of the swarm on the 2D Zakharov function and the convergence plot (window, GIF or PNG)
- `results/` - experiment results (JSON, PNG, GIF)

## Run

```
pip install -r requirements.txt
python experiments.py
python experiments.py stop
python visualize.py
python visualize.py --gif results/pso_zakharov_2d.gif
```
