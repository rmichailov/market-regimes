
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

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