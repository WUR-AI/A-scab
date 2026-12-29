## A-scab

Gymnasium Environment for Apple Scab Model (A-scab)

The environment is designed based on the A-scab model described in Rossi et al. (2007) [1].

The A-scab model simulates the ontogenesis of pseudothecia, ascospore maturation, discharge, deposition,
and infection throughout the season. The simulation uses hourly weather data to predict these processes.
The model produces a severity index for each infection period.

![A-scab flow diagram](doc/images/A-scab-flow-diagram.png)
*Figure 1: Flow diagram of the A-scab model.
The A-scab model simulates the seasonal apple scab infection cycle, including the ontogenesis of pseudothecia, ascospore maturation, discharge, deposition, and infection processes (grouped in dashed boxes). Blue elements represent extensions to the original model, namely pesticide dynamics and biofix-based phenological alignment.*

The observation space comprises three elements:
1. The state of the tree (e.g. LAI)
2. The state of the fungus (e.g. Progress of infection)
3. The state of the weather (e.g. LeafWetness)

The action space comprises the amount of pesticide to spray, affecting the mortality rate of the fungus.


## Installation

```
pip install "ascab @ git+https://github.com/WUR-AI/A-scab.git"
```

## Quick start

```python
import ascab
import gymnasium as gym

env = gym.make("AscabTrainEnv-Discrete")
observation, info = env.reset(seed=42)
observation, reward, terminated, truncated, info = env.step(0)
env.close()
```

The package includes the original train and validation weather splits for the
registered Gymnasium environments. Use `AscabValEnv-Discrete` for validation or
substitute `Continuous` for `Discrete` to use continuous actions.

Run the environment tests with `python -m unittest ascab.test`. The tests use
the bundled weather and work offline.

## Citation

If you use A-scab Gym in your research, please cite the following paper.

Kallenberg, M. G. J., Baja, H., & Athanasiadis, I. *Discovering Effective
Pesticide Management Strategies with Reinforcement Learning*. Engineering
Applications of Artificial Intelligence.
[10.1016/j.engappai.2026.117042](https://doi.org/10.1016/j.engappai.2026.117042)

## References
[1] Rossi, V., Giosue, S., & Bugiani, R. (2007). A‐scab (Apple‐scab), a simulation model for estimating
risk of Venturia inaequalis primary infections. EPPO Bulletin, 37(2), 300-308.
