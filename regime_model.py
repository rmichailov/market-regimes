
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler
from scipy.stats import multivariate_normal
import numpy as np

def forward_filter(model, X, initial_probs):
    filtered_probs = []
    prior_probs = initial_probs.copy()
    for observation in X:
        likelihoods = []

        for i in range(model.n_components):
            likelihood = multivariate_normal.pdf(
                observation,
                mean=model.means_[i],
                cov=model.covars_[i]
            )
            likelihoods.append(likelihood)

        # How well today's data fits each regime
        likelihoods_np = np.array(likelihoods)
        unnormalized_posterior = prior_probs * likelihoods_np

        total_unnormalized_posterior = np.sum(unnormalized_posterior)

        # Posterior probability: Updated probabilities after seeing today's data
        posterior_probs = unnormalized_posterior / total_unnormalized_posterior

        filtered_probs.append(posterior_probs)
        prior_probs = posterior_probs @ model.transmat_

    return filtered_probs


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

# Transition matrix learned by HMM when after
# model.fit(X_train) is called
np.save("transition_matrix.npy", model.transmat_)

# Decode historical training states
train["Regime"] = model.predict(X_train)

train.to_csv("train_regimes.csv")

train_filtered_probs = forward_filter(model, X_train, model.startprob_)

test_initial_probs = train_filtered_probs[-1] @ model.transmat_
test_filtered_probs = forward_filter(model, X_test, test_initial_probs)

test_filtered_probs_np = np.array(test_filtered_probs)
test["Regime"] = np.argmax(test_filtered_probs_np, axis=1)

test["Prob_Regime_0"] = test_filtered_probs_np[:, 0]
test["Prob_Regime_1"] = test_filtered_probs_np[:, 1]
test["Prob_Regime_2"] = test_filtered_probs_np[:, 2]

test.to_csv("test_regimes.csv")

print(test["Regime"].value_counts())
print(test["Regime"].value_counts(normalize=True))
print()
print("Training filtered observations:", len(train_filtered_probs))
print("Testing filtered observations:", len(test_filtered_probs))
print()
print("Final training probabilities:", train_filtered_probs[-1])
print("Final testing probabilities:", test_filtered_probs[-1])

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