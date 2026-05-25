# Ising Sampler — Temperature Generalization Experiment

Trains a temperature-conditioned transformer on several temperatures, 
then tests whether it generalizes to temperatures it has never seen.

Key question: does the model learn *what temperature does* to a spin system, or does it just memorise configs from specific temperatures?

Run:  

`python ising_temp_generalization.py`

Dependencies: 

torch, numpy, matplotlib
