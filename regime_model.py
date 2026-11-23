
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler
from scipy.stats import multivariate_normal
import numpy as np

# Load data
df = pd.read_csv("spy_data.csv", index_col=0, parse_dates=True)

features = ["Log_Return", "Volatility"]

# Chronological training / testing split
train = df.loc[df.index < "2021-01-01"].copy()
test = df.loc[df.index >= "2021-01-01"].copy()

# Standardize features using training data only
scaler = StandardScaler()
X_train = scaler.fit_transform(train[features])
X_test = scaler.transform(test[features])

# Train Gaussian Hidden Markov Model
model = GaussianHMM(
    n_components=3,
    covariance_type="full",
    n_iter=200,
    random_state=42
)

model.fit(X_train)

# Decode historical training states
train["Regime"] = model.predict(X_train)

train.to_csv("train_regimes.csv")

# Calculate observation likelihood for all regimes
likelihoods = []
observation = X_test[0]
total_likelihood = 0

for i in range(model.n_components):
    likelihood = multivariate_normal.pdf(
        observation,
        mean=model.means_[i],
        cov=model.covars_[i]
    )
    likelihoods.append(likelihood)
    print(f"Regime {i} likelihood:", likelihood)
    total_likelihood += likelihood

print()

for i, l in enumerate(likelihoods):
    print(f"Regime {i} normalized likelihood: {l / total_likelihood}")

print()

last_regime = train["Regime"].iloc[-1]

# Assume final training regime is known
last_probs = np.zeros(model.n_components)
last_probs[last_regime] = 1.0

# Predict next day's regime probabilities
prior_probs = last_probs @ model.transmat_

print("Previous regime probabilities: ", prior_probs)

# How well today's data fits each regime
likelihoods_np = np.array(likelihoods)
unnormalized_posterior = prior_probs * likelihoods_np

total_unnormalized_posterior = np.sum(unnormalized_posterior)

# Posterior probability: Updated probabilities after seeing today's data
posterior_probs = unnormalized_posterior / total_unnormalized_posterior
print(f"Posterior regime probabilities:: {posterior_probs}")



# Inspect results
print("Converged:", model.monitor_.converged)
print("\nRegime statistics:")
print(
    train.groupby("Regime")[features]
    .agg(["mean", "std"])
    .round(5)
)

print("\nTransition probabilities:")
print(model.transmat_.round(3))

print("\nInitial state probabilities:")
print(model.startprob_.round(3))


print("\nGaussian distributions")
print(model.means_.shape)
print(model.covars_.shape)

print("\nTraining observations:", len(train))
print("Testing observations:", len(test))