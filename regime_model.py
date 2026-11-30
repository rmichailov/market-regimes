import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler
from scipy.stats import multivariate_normal
import numpy as np

# Estimate each day's regime probabilities 
# using observations through that day.
def forward_filter(model, X, initial_probs):
    filtered_probs = []
    prior_probs = initial_probs.copy()
    for observation in X:
        likelihoods = []

        # Evaluate the observation under each regime's 
        # fitted Gaussian distribution.
        for i in range(model.n_components):
            likelihood = multivariate_normal.pdf(
                observation,
                mean=model.means_[i],
                cov=model.covars_[i]
            )
            likelihoods.append(likelihood)

        # How well today's data fits each regime
        likelihoods_np = np.array(likelihoods)

        # Weight each likelihood by the regime 
        # probability before seeing today's data.
        unnormalized_posterior = prior_probs * likelihoods_np

        total_unnormalized_posterior = np.sum(unnormalized_posterior)

        # Posterior probability: Updated probabilities after seeing today's data
        # Normalize the weighted likelihoods so the probabilities sum to 1.
        posterior_probs = unnormalized_posterior / total_unnormalized_posterior

        filtered_probs.append(posterior_probs)
        # Project today's posterior forward to get the next day's prior.
        prior_probs = posterior_probs @ model.transmat_

    return filtered_probs


# Load data
df = pd.read_csv("spy_data.csv", index_col=0, parse_dates=True)

# Use daily log return and volatility as the model's 
# two observed features.
features = ["Log_Return", "Volatility"]

# Chronological training / testing split
train = df.loc[df.index < "2021-01-01"].copy()
test = df.loc[df.index >= "2021-01-01"].copy()

# Standardize features using training data only
scaler = StandardScaler()
X_train = scaler.fit_transform(train[features])
X_test = scaler.transform(test[features])

# Train Gaussian Hidden Markov Model
# Fit three regimes, each with its own full feature covariance matrix.
model = GaussianHMM(
    n_components=3,
    covariance_type="full",
    n_iter=200,
    random_state=42
)

model.fit(X_train)

# Transition matrix learned by HMM when after
# model.fit(X_train) is called
# Save the matrix for the portfolio script's next-day regime forecasts.
np.save("transition_matrix.npy", model.transmat_)

# Decode historical training states
# Assign one regime per training day using the model's sequence decoder.
train["Regime"] = model.predict(X_train)

# Export the labeled training data for estimating returns by regime.
train.to_csv("train_regimes.csv")

# Filter the training sequence to carry its final probabilities into the test period.
train_filtered_probs = forward_filter(model, X_train, model.startprob_)

# Advance the last training posterior by one day to initialize the test filter.
test_initial_probs = train_filtered_probs[-1] @ model.transmat_
test_filtered_probs = forward_filter(model, X_test, test_initial_probs)

# Arrange the filtered probabilities as one row per day and one column per regime.
test_filtered_probs_np = np.array(test_filtered_probs)

# Label each test day with the regime that has the highest filtered probability.
test["Regime"] = np.argmax(test_filtered_probs_np, axis=1)

# Export the full probability distribution alongside each day's regime label.
test["Prob_Regime_0"] = test_filtered_probs_np[:, 0]
test["Prob_Regime_1"] = test_filtered_probs_np[:, 1]
test["Prob_Regime_2"] = test_filtered_probs_np[:, 2]

test.to_csv("test_regimes.csv")

# Check the frequency of each test regime and the filter output for both periods.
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
# Summarize the original, unscaled features by decoded training regime.
print(
    train.groupby("Regime")[features]
    .agg(["mean", "std"])
    .round(5)
)

# Rows are current regimes and columns are next-day regimes.
print("\nTransition probabilities:")
print(model.transmat_.round(3))

print("\nInitial state probabilities:")
print(model.startprob_.round(3))


# Check the shapes of the fitted means and covariance matrices.
print("\nGaussian distributions")
print(model.means_.shape)
print(model.covars_.shape)

print("\nTraining observations:", len(train))
print("Testing observations:", len(test))