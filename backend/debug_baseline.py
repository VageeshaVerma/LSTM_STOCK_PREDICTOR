# debug_baseline.py
import joblib, numpy as np, os
from pprint import pprint

MODEL_DIR = "models"
TICKER = "AAPL"

scaler_path = os.path.join(MODEL_DIR, f"{TICKER}_scaler.joblib")
lr_path     = os.path.join(MODEL_DIR, f"{TICKER}_lr.joblib")
feat_path   = os.path.join(MODEL_DIR, f"{TICKER}_feature_cols.joblib")

print("Checking files:", scaler_path, lr_path, feat_path)
assert os.path.exists(scaler_path) and os.path.exists(lr_path) and os.path.exists(feat_path), "Model files missing"

scaler = joblib.load(scaler_path)
lr = joblib.load(lr_path)
feature_cols = joblib.load(feat_path)

print("\n--- SCALER info (first feature = target 'Close') ---")
if hasattr(scaler, "data_min_"):
    print("scaler.data_min_[0]:", scaler.data_min_[0])
    print("scaler.data_max_[0]:", scaler.data_max_[0])
if hasattr(scaler, "min_") and hasattr(scaler, "scale_"):
    print("scaler.min_[0]:", scaler.min_[0], "scaler.scale_[0]:", scaler.scale_[0])
print("scaler range fallback: assuming target scaled to [0,1] if MinMaxScaler used")

print("\n--- LR model info ---")
try:
    print("lr.n_features_in_:", getattr(lr, "n_features_in_", None))
    print("lr.coef_.shape:", getattr(lr, "coef_", None).shape if hasattr(lr, "coef_") else None)
    print("lr.intercept_:", getattr(lr, "intercept_", None))
except Exception as e:
    print("Couldn't inspect lr internals:", e)

# Now reproduce the same "last_seq" flattening flow used in production.
# We'll reconstruct using the saved scaler: try to load original scaled features file if you have one,
# otherwise try to fetch last rows from the training artifacts. If you don't have original features,
# we can't reconstruct exact last_seq — so we will instead check the magnitudes of lr.predict on some dummy vectors.

print("\n--- Quick predict tests ---")
# 1) try a zero vector
zero_x = np.zeros((1, getattr(lr, "n_features_in_", 300)))
try:
    p_zero = lr.predict(zero_x)[0]
    print("lr.predict(zero_vector) ->", p_zero)
except Exception as e:
    print("lr.predict(zero_vector) failed:", e)

# 2) try a small random vector
rand_x = np.random.normal(0, 0.01, size=(1, getattr(lr, "n_features_in_", 300)))
try:
    p_rand = lr.predict(rand_x)[0]
    print("lr.predict(random small) ->", p_rand)
except Exception as e:
    print("lr.predict(random_small) failed:", e)

# 3) If you have a saved example flattened sequence from training, test it:
example_flat_path = os.path.join(MODEL_DIR, f"{TICKER}_example_last_flat.npy")
if os.path.exists(example_flat_path):
    last_seq = np.load(example_flat_path).astype(float).reshape(1, -1)
    p_last = lr.predict(last_seq)[0]
    print("lr.predict(saved last_seq) ->", p_last)
    # Now demonstrate inverse_transform used in code:
    n_features = int(last_seq.shape[1] /  getattr(scaler, "n_features_in_", 1)) if hasattr(scaler, "n_features_in_") else getattr(scaler, "n_features_in_", 1)
    # easier: assume scaler expects same n_features as feature_cols length
    n_features = len(feature_cols)
    stacked = np.hstack([np.array([p_last]).reshape(-1,1), np.zeros((1, n_features-1))])
    try:
        inv = scaler.inverse_transform(stacked)[:,0]
        print("inverse_transform on stacked ->", inv)
    except Exception as e:
        print("scaler.inverse_transform failed:", e)
else:
    print("No saved example flattened sequence found (optional).")

print("\n--- Check potential extrapolation behavior ---")
# Show what happens when we inverse_transform an out-of-range scaled value:
test_scaled_values = np.array([ -10.0, -1.0, -0.1, 0.0, 0.5, 1.0, 1.5, 10.0 ]).reshape(-1,1)
filler = np.zeros((len(test_scaled_values), len(feature_cols)-1))
test_stacked = np.hstack([test_scaled_values, filler])
try:
    outs = scaler.inverse_transform(test_stacked)[:,0]
    print("inverse_transform for test scaled values ->")
    pprint(list(zip(test_scaled_values.ravel().tolist(), outs.tolist())))
except Exception as e:
    print("inverse_transform error on test values:", e)

print("\nDONE. Paste the printed lines here (especially scaler mins/max, lr outputs, and inverse_transform for test values).")
