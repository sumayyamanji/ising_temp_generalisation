# Results

[![Generalization Scores](generalization_scores.png)](generalization_scores.png)
[![Generalization Visual](generalization_visual.png)](generalization_visual.png)

```json 
Total training samples: 5000
Model params: 119,298

Training for 25 epochs...
  Epoch  5/25 — loss: 0.3650
  Epoch 10/25 — loss: 0.3626
  Epoch 15/25 — loss: 0.3491
  Epoch 20/25 — loss: 0.3413
  Epoch 25/25 — loss: 0.3345

Sampling and evaluating at all test temperatures...
  T=1.500 [seen  ]  score=0.963  energy=-1.9254  |mag|=0.9280
  T=1.750 [UNSEEN]  score=0.970  energy=-1.9088  |mag|=0.9515
  T=2.000 [seen  ]  score=0.962  energy=-1.7409  |mag|=0.8716
  T=2.269 [seen  ]  score=0.937  energy=-1.5678  |mag|=0.8152
  T=2.500 [UNSEEN]  score=0.503  energy=-1.3064  |mag|=0.6190
  T=3.000 [seen  ]  score=0.641  energy=-0.8456  |mag|=0.2683
  T=3.500 [UNSEEN]  score=0.868  energy=-0.6877  |mag|=0.1840
  T=4.000 [seen  ]  score=0.704  energy=-0.5613  |mag|=0.1374

```

# Choice of metrics

1. Energy - each configuration has an energy value computed by counting how many neigbouring spin pairs are misaligned

2. Magnetization - seeing whether the model produces the right balance between ordered and disordered regions

3. Score - average of magnetization and energy


# Interpretation

## Energy and entropy as T increases
As T increases, energy increases and entropy increases. Thermal noise also increases => system is dominated by fluctutations rather than 'energy preference'

At low T: spins align / rarely flip. Low-energy. Low entropy as there are only a few valid configurations. Little thermal noise 

At high T: spins flip constantly and randomly, ie each spin is almost statistically independent of every other one. High energy as neighbours are misaligned. High entropy as there are many valid configurations. High thermal noise
- a noisy system where components are independent is easier to analyse causally as you can study parts in isolation


## Large gap near centre temperatures

Near Tc both the energy curve and magnetization curve show the largest gap between MCMC and the model. 

Tc is where the sharpest physical change happens, from T=2.5 to T=3.0: 

```json
 T=2.500 [UNSEEN]  score=0.503  energy=-1.3064  |mag|=0.6190
  T=3.000 [seen  ]  score=0.641  energy=-0.8456  |mag|=0.2683
  ```

Below Tc, system is mostly ordered (high magnetization). Above Tc it's more disordered / spins are close to independent 

The autoregressive model predicts each spin left-to-right, but at Tc spins are correlated across the whole lattice. So a spin at position 200 is still influenced by spin 0, which the model has effectively forgotten by then.


## Score function

### Low T(1.5-2.27)

```json
  T=1.500 [seen  ]  score=0.963  energy=-1.9254  |mag|=0.9280
  T=1.750 [UNSEEN]  score=0.970  energy=-1.9088  |mag|=0.9515
  T=2.000 [seen  ]  score=0.962  energy=-1.7409  |mag|=0.8716
  T=2.269 [seen  ]  score=0.937  energy=-1.5678  |mag|=0.8152
  ```

- Model generalises well here incl. the unseen T=1.75
- Makes sense since this is the ordered phase 
- T=1.75 (unseen, 0.970) scores better than T=2.27 (seen, 0.937) - model finds ordered phase easier than even the critical temp it was trained on 


### Medium T(2.5-3.0)
```json 
T=2.500 [UNSEEN]  score=0.503  energy=-1.3064  |mag|=0.6190
T=3.000 [seen  ]  score=0.641  energy=-0.8456  |mag|=0.2683
```
- Model breaks down: T=2.5 (unseen, 0.503). The model is generating still fairly ordered configurations, despite MCMC ground truth moving into disordered / fragmented phase

- T=3.0 (seen, 0.641). The temperature was in the training set and the model still performs poorly. So the failure isn't about unseen temperatures but that this transition region is hard to learn, b/c the configurations are not structured enough nor disordered enough to approximate 


### High T(3.5-4.0)
```json
  T=3.500 [UNSEEN]  score=0.868  energy=-0.6877  |mag|=0.1840
  T=4.000 [seen  ]  score=0.704  energy=-0.5613  |mag|=0.1374
```

Model recovers somewhat once the system is deeply disordered. 

Scores don't return to previously high levels when T was low: MCMC ground truth have magnetization scores close to 0 compared to higher magnetization scores for the model. Model is stil sticking to the order too much

And again the T=3.5(unseen, 0.868) outperforms the T=4.0(seen, 0.704). 


# Link to Mean Field Theory 

Here each spin would see a single "mean field" representing the average effect of the whole system. 

Instead of spins all influencing each other, we would get independent spins each responding to the same average => easier to solve

