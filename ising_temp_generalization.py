"""
Ising Sampler — Temperature Generalization Experiment

Trains a temperature-conditioned transformer on several temperatures, 
then tests whether it generalizes to temperatures it has never seen.

Key question: does the model learn *what temperature does* to a spin system,
or does it just memorize configs from specific temperatures?

Run:  python ising_temp_generalization.py
Deps: torch, numpy, matplotlib
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── 0. Config ─────────────────────────────────────────────────────────────────
N       = 16
Tc      = 2.0 / np.log(1 + np.sqrt(2))   # ≈ 2.269
SEQ_LEN = N * N
DEVICE  = "cuda" if torch.cuda.is_available() else "cpu"

# Temperatures we TRAIN on (Tc is included)
TRAIN_TEMPS = [1.5, 2.0, Tc, 3.0, 4.0]

# Temperatures we TEST on — some seen, some never seen during training.
#   seen:   1.5, Tc, 4.0
#   unseen: 1.75, 2.5, 3.5   
TEST_TEMPS = [1.5, 1.75, 2.0, Tc, 2.5, 3.0, 3.5, 4.0]

print(f"Device: {DEVICE}")
print(f"Tc = {Tc:.4f}")
print(f"Train temps: {[round(t,3) for t in TRAIN_TEMPS]}")
print(f"Test  temps: {[round(t,3) for t in TEST_TEMPS]}\n")


# 1.  MCMC SAMPLER

def mcmc_ising(N, T, n_samples, n_warmup=8000, n_thin=200):
    spins = np.random.choice([-1, 1], size=(N, N))
    samples = []
    total = n_warmup + n_samples * n_thin
    for step in range(total):
        i, j = np.random.randint(0, N, size=2)
        neighbors = (spins[(i+1)%N, j] + spins[(i-1)%N, j] +
                     spins[i, (j+1)%N] + spins[i, (j-1)%N])
        dE = 2 * spins[i, j] * neighbors
        if dE <= 0 or np.random.rand() < np.exp(-dE / T):
            spins[i, j] *= -1
        if step >= n_warmup and (step - n_warmup) % n_thin == 0:
            samples.append(spins.copy())
    return np.array(samples)


# Generate training data for each training temperature
print("Generating MCMC data for training temperatures...")
train_data = {}
for T in TRAIN_TEMPS:
    print(f"  T={T:.3f}...", end=" ", flush=True)
    train_data[T] = mcmc_ising(N, T, n_samples=1000)
    print(f"done ({len(train_data[T])} samples)")

# Generate MCMC ground truth for ALL test temperatures (including unseen)
print("\nGenerating MCMC ground truth for test temperatures...")
test_data = {}
for T in TEST_TEMPS:
    if T in train_data:
        test_data[T] = train_data[T][-500:]   # reuse training data
    else:
        print(f"  T={T:.3f} (UNSEEN)...", end=" ", flush=True)
        test_data[T] = mcmc_ising(N, T, n_samples=500)
        print("done")


# 2.  BUILD DATASET  (spins + temperature label)

all_tokens = []
all_temps  = []

for T, configs in train_data.items():
    tokens = ((configs + 1) // 2).astype(np.int64).reshape(-1, SEQ_LEN)
    all_tokens.append(tokens)
    all_temps.append(np.full(len(tokens), T, dtype=np.float32))

all_tokens = np.concatenate(all_tokens, axis=0)   # (total_samples, 256)
all_temps  = np.concatenate(all_temps,  axis=0)   # (total_samples,)

dataset = TensorDataset(
    torch.tensor(all_tokens, dtype=torch.long),
    torch.tensor(all_temps,  dtype=torch.float32)
)
loader = DataLoader(dataset, batch_size=64, shuffle=True)
print(f"\nTotal training samples: {len(all_tokens)}")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  TEMPERATURE-CONDITIONED TRANSFORMER
#
#     The key addition vs the original model:
#     A small MLP takes the scalar temperature T and produces a vector
#     that gets added to EVERY position's embedding.
#     This "tells" the model what temperature regime to sample from.
#
#     If the model generalises, it can interpolate: given T=2.5 (unseen),
#     it should produce configs between Tc-style and T=3.0-style.
# ─────────────────────────────────────────────────────────────────────────────

class TemperatureEmbedding(nn.Module):
    """Maps a scalar temperature to a d_model vector via a small MLP."""
    def __init__(self, d_model):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 32), nn.SiLU(),
            nn.Linear(32, d_model)
        )
    def forward(self, T):
        # T: (B,) → (B, 1) → (B, d_model) → (B, 1, d_model) for broadcasting
        return self.net(T.unsqueeze(-1)).unsqueeze(1)


class ConditionedIsingTransformer(nn.Module):
    def __init__(self, seq_len=256, d_model=64, n_heads=4, n_layers=3):
        super().__init__()
        self.seq_len   = seq_len
        self.embed     = nn.Embedding(3, d_model)        # 0, 1, start(2)
        self.pos_embed = nn.Embedding(seq_len, d_model)
        self.temp_embed = TemperatureEmbedding(d_model)  # ← NEW

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=128, dropout=0.1, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head        = nn.Linear(d_model, 2)

        mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
        self.register_buffer("causal_mask", mask)

    def forward(self, x, T):
        """
        x: (B, T) spin tokens
        T: (B,)   temperatures
        """
        B, S = x.shape
        start = torch.full((B, 1), 2, dtype=torch.long, device=x.device)
        x_in  = torch.cat([start, x[:, :-1]], dim=1)

        pos = torch.arange(S, device=x.device).unsqueeze(0)
        # Token + position + temperature embeddings
        h = self.embed(x_in) + self.pos_embed(pos) + self.temp_embed(T)
        h = self.transformer(h, mask=self.causal_mask[:S, :S])
        return self.head(h)

    @torch.no_grad()
    def sample(self, n_samples, T_val):
        """Sample n_samples configs at temperature T_val."""
        self.eval()
        T_tensor = torch.full((n_samples,), T_val, dtype=torch.float32, device=DEVICE)
        context  = torch.full((n_samples, 1), 2, dtype=torch.long, device=DEVICE)

        for t in range(self.seq_len):
            pos    = torch.arange(t + 1, device=DEVICE).unsqueeze(0)
            h      = self.embed(context) + self.pos_embed(pos) + self.temp_embed(T_tensor)
            S_     = t + 1
            mask   = torch.triu(torch.ones(S_, S_, device=DEVICE), diagonal=1).bool()
            h      = self.transformer(h, mask=mask)
            logits = self.head(h[:, -1, :])
            probs  = torch.softmax(logits, dim=-1)
            next_t = torch.multinomial(probs, 1)
            context = torch.cat([context, next_t], dim=1)

        tokens = context[:, 1:].cpu().numpy()
        return (tokens * 2 - 1).reshape(-1, N, N)


model = ConditionedIsingTransformer(seq_len=SEQ_LEN).to(DEVICE)
print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  TRAINING
# ─────────────────────────────────────────────────────────────────────────────

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

print("\nTraining for 25 epochs...")
for epoch in range(25):
    model.train()
    total_loss = 0.0
    for (batch, temps) in loader:
        batch = batch.to(DEVICE)
        temps = temps.to(DEVICE)
        logits = model(batch, temps)
        loss   = criterion(logits.reshape(-1, 2), batch.reshape(-1))
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        total_loss += loss.item()
    if (epoch + 1) % 5 == 0:
        print(f"  Epoch {epoch+1:2d}/25 — loss: {total_loss/len(loader):.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  EVALUATION METRICS
# ─────────────────────────────────────────────────────────────────────────────

def energy_per_spin(configs):
    right = np.roll(configs, -1, axis=2)
    down  = np.roll(configs, -1, axis=1)
    return -np.mean(configs * right + configs * down, axis=(1, 2))

def abs_magnetization(configs):
    return np.abs(np.mean(configs, axis=(1, 2)))

def score(gen, ref):
    """Overall match score between generated and reference configs."""
    e_g, e_r = energy_per_spin(gen).mean(), energy_per_spin(ref).mean()
    m_g, m_r = abs_magnetization(gen).mean(), abs_magnetization(ref).mean()
    s_e = max(0., 1 - abs(e_g - e_r) / (abs(e_r) + 1e-8))
    s_m = max(0., 1 - abs(m_g - m_r) / (m_r + 1e-8))
    return (s_e + s_m) / 2, e_g, m_g


# Evaluate at every test temperature
print("\nSampling and evaluating at all test temperatures...")
results = {}
for T in TEST_TEMPS:
    gen   = model.sample(300, T)
    ref   = test_data[T][:300]
    sc, e, m = score(gen, ref)
    seen  = T in TRAIN_TEMPS
    results[T] = {"score": sc, "energy": e, "mag": m,
                  "gen": gen, "ref": ref, "seen": seen}
    tag = "seen  " if seen else "UNSEEN"
    print(f"  T={T:.3f} [{tag}]  score={sc:.3f}  energy={e:.4f}  |mag|={m:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  PLOTS
# ─────────────────────────────────────────────────────────────────────────────

temps_sorted = sorted(results.keys())
scores  = [results[T]["score"]  for T in temps_sorted]
energies= [results[T]["energy"] for T in temps_sorted]
mags    = [results[T]["mag"]    for T in temps_sorted]

# MCMC reference curves
ref_e = [energy_per_spin(test_data[T]).mean()    for T in temps_sorted]
ref_m = [abs_magnetization(test_data[T]).mean()  for T in temps_sorted]

# ── Figure 1: Score + observables vs temperature ──────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle("Temperature Generalization — Conditioned Transformer vs MCMC", fontsize=13)

colors = ["coral" if T in TRAIN_TEMPS else "mediumseagreen" for T in temps_sorted]

ax = axes[0]
ax.bar([str(round(T,2)) for T in temps_sorted], scores, color=colors)
ax.axhline(1.0, color="black", linestyle="--", alpha=0.4)
ax.axvline(temps_sorted.index(Tc) - 0.5, color="purple", linestyle=":", alpha=0.5)
ax.set_title("Match score per temperature")
ax.set_xlabel("Temperature"); ax.set_ylabel("Score (0–1)")
ax.set_ylim(0, 1.2)
from matplotlib.patches import Patch
legend_els = [Patch(color="coral", label="Seen (train)"),
              Patch(color="mediumseagreen", label="Unseen (test only)")]
ax.legend(handles=legend_els, fontsize=9)

ax = axes[1]
ax.plot([str(round(T,2)) for T in temps_sorted], ref_e, "o-",
        color="steelblue", label="MCMC", linewidth=2)
ax.plot([str(round(T,2)) for T in temps_sorted], energies, "s--",
        color="coral",     label="Model", linewidth=2)
ax.set_title("Mean energy per spin")
ax.set_xlabel("Temperature"); ax.legend()
ax.tick_params(axis="x", rotation=45)

ax = axes[2]
ax.plot([str(round(T,2)) for T in temps_sorted], ref_m, "o-",
        color="steelblue", label="MCMC", linewidth=2)
ax.plot([str(round(T,2)) for T in temps_sorted], mags, "s--",
        color="coral",     label="Model", linewidth=2)
ax.set_title("|Magnetization| per spin")
ax.set_xlabel("Temperature"); ax.legend()
ax.tick_params(axis="x", rotation=45)

plt.tight_layout()
plt.savefig("generalization_scores.png", dpi=150, bbox_inches="tight")
print("\nSaved generalization_scores.png")

# ── Figure 2: Visual grid of samples across temperatures ──────────────────────
show_temps = [1.5, 1.75, Tc, 2.5, 3.5, 4.0]
fig, axes = plt.subplots(2, len(show_temps), figsize=(15, 5))
fig.suptitle("MCMC (top) vs Model (bottom) across temperatures", fontsize=12)

for col, T in enumerate(show_temps):
    seen_str = "" if T in TRAIN_TEMPS else " ★UNSEEN"
    axes[0, col].imshow(results[T]["ref"][0], cmap="RdBu", vmin=-1, vmax=1,
                        interpolation="nearest")
    axes[0, col].set_title(f"T={T:.2f}{seen_str}", fontsize=9)
    axes[0, col].axis("off")

    axes[1, col].imshow(results[T]["gen"][0], cmap="RdBu", vmin=-1, vmax=1,
                        interpolation="nearest")
    axes[1, col].set_title(f"score={results[T]['score']:.3f}", fontsize=9)
    axes[1, col].axis("off")

axes[0, 0].set_ylabel("MCMC", fontsize=10)
axes[1, 0].set_ylabel("Model", fontsize=10)

plt.tight_layout()
plt.savefig("generalization_visual.png", dpi=150, bbox_inches="tight")
print("Saved generalization_visual.png")

plt.show()
