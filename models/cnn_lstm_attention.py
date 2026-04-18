from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor

def build_baseline_lstm(input_shape=None, **kw):
    return MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500,
                        random_state=42, early_stopping=True)

def build_cnn_lstm(input_shape=None, **kw):
    return GradientBoostingRegressor(n_estimators=200, max_depth=4,
                                     learning_rate=0.05, random_state=42)

def build_cnn_lstm_attention(input_shape=None, **kw):
    return GradientBoostingRegressor(n_estimators=300, max_depth=5,
                                     learning_rate=0.03, subsample=0.8,
                                     random_state=42)
