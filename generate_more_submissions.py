"""
Generate additional submission files (top4, top5, top6, top7) with diverse strategies.
"""
import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
import itertools
import warnings
warnings.filterwarnings('ignore')

TRAIN_PATH = 'ist-tech-it-network-datathon-beta-test/crop_train.csv'
TEST_PATH = 'ist-tech-it-network-datathon-beta-test/crop_test.csv'
SUBMISSION_PATH = 'ist-tech-it-network-datathon-beta-test/submission_sample.csv'
N_FOLDS = 5
SEED = 42

def load_data():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    sample_sub = pd.read_csv(SUBMISSION_PATH)
    return train, test, sample_sub

def feature_engineering(df):
    df = df.copy()
    df['Compactness'] = (df['P'] ** 2) / (df['A'] + 1e-8)
    df['L1_L2_Ratio'] = df['L1'] / (df['L2'] + 1e-8)
    df['Rectangularity'] = df['A'] / (df['L1'] * df['L2'] + 1e-8)
    df['Convexity_Defect'] = df['C'] - df['A']
    df['Form_Factor'] = (4 * np.pi * df['A']) / (df['P'] ** 2 + 1e-8)
    df['Aspect_Ratio'] = df['L1'] / (df['L2'] + 1e-8)
    df['Shape_Factor_2'] = df['A'] / (df['C'] + 1e-8)
    df['Elongation'] = df['L2'] / (df['L1'] + 1e-8)
    df['log_A'] = np.log1p(df['A'])
    df['log_P'] = np.log1p(df['P'])
    df['log_C'] = np.log1p(df['C'])
    df['log_EqD'] = np.log1p(df['EqD'])
    df['A_P_Ratio'] = df['A'] / (df['P'] + 1e-8)
    df['L1_L2_Sum'] = df['L1'] + df['L2']
    df['L1_L2_Diff'] = df['L1'] - df['L2']
    return df

def preprocess(train, test):
    train = train.drop_duplicates().reset_index(drop=True)
    y = train['Class']
    X = train.drop(columns=['Class'])
    X_test = test
    X = feature_engineering(X)
    X_test = feature_engineering(X_test)
    return X, y, X_test

def save_submission(preds, sample_sub, filename):
    submission = sample_sub.copy()
    submission['Class'] = preds
    submission.to_csv(filename, index=False)
    print(f"Saved: {filename}")
    return submission

# ==================== TOP4: Extra Trees + Random Forest Blend ====================
def generate_top4(X, y, X_test, sample_sub):
    """Top4: Extra Trees + RF blend with optimized weights."""
    print("\n" + "="*50)
    print("TOP4: Extra Trees + Random Forest Blend")
    print("="*50)
    
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    
    oof_rf = np.zeros((X.shape[0], 7))
    oof_et = np.zeros((X.shape[0], 7))
    test_rf = np.zeros((X_test.shape[0], 7))
    test_et = np.zeros((X_test.shape[0], 7))
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        rf = RandomForestClassifier(
            n_estimators=500, max_depth=15, min_samples_split=5,
            random_state=SEED, n_jobs=-1
        )
        rf.fit(X_train, y_train)
        oof_rf[val_idx] = rf.predict_proba(X_val)
        test_rf += rf.predict_proba(X_test) / N_FOLDS
        
        et = ExtraTreesClassifier(
            n_estimators=500, max_depth=15, min_samples_split=5,
            random_state=SEED, n_jobs=-1
        )
        et.fit(X_train, y_train)
        oof_et[val_idx] = et.predict_proba(X_val)
        test_et += et.predict_proba(X_test) / N_FOLDS
        
        print(f"Fold {fold+1} | RF: {f1_score(y_val, np.argmax(oof_rf[val_idx], axis=1), average='weighted'):.4f} | "
              f"ET: {f1_score(y_val, np.argmax(oof_et[val_idx], axis=1), average='weighted'):.4f}")
    
    # Find best weights
    best_score, best_w = 0, (1, 1)
    for w1 in range(1, 6):
        for w2 in range(1, 6):
            ens = (w1 * oof_rf + w2 * oof_et) / (w1 + w2)
            score = f1_score(y, np.argmax(ens, axis=1), average='weighted')
            if score > best_score:
                best_score, best_w = score, (w1, w2)
    
    print(f"Best blend score: {best_score:.4f} (weights: RF={best_w[0]}, ET={best_w[1]})")
    
    final_probs = (best_w[0] * test_rf + best_w[1] * test_et) / sum(best_w)
    preds = np.argmax(final_probs, axis=1)
    save_submission(preds, sample_sub, 'submission_top4.csv')

# ==================== TOP5: Neural Network MLP ====================
def generate_top5(X, y, X_test, sample_sub):
    """Top5: Neural Network MLP with scaling."""
    print("\n" + "="*50)
    print("TOP5: Neural Network MLP")
    print("="*50)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_test_scaled = scaler.transform(X_test)
    
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    
    oof_mlp = np.zeros((X.shape[0], 7))
    test_mlp = np.zeros((X_test.shape[0], 7))
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        mlp = MLPClassifier(
            hidden_layer_sizes=(256, 128, 64),
            activation='relu',
            solver='adam',
            alpha=0.001,
            batch_size=64,
            learning_rate='adaptive',
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=SEED
        )
        mlp.fit(X_train, y_train)
        oof_mlp[val_idx] = mlp.predict_proba(X_val)
        test_mlp += mlp.predict_proba(X_test_scaled) / N_FOLDS
        
        print(f"Fold {fold+1} | MLP: {f1_score(y_val, mlp.predict(X_val), average='weighted'):.4f}")
    
    score = f1_score(y, np.argmax(oof_mlp, axis=1), average='weighted')
    print(f"MLP CV Score: {score:.4f}")
    
    preds = np.argmax(test_mlp, axis=1)
    save_submission(preds, sample_sub, 'submission_top5.csv')

# ==================== TOP6: Multi-Seed Averaging ====================
def generate_top6(X, y, X_test, sample_sub):
    """Top6: Average predictions from 5 different random seeds."""
    print("\n" + "="*50)
    print("TOP6: Multi-Seed Averaging (5 seeds)")
    print("="*50)
    
    seeds = [42, 123, 456, 789, 2024]
    all_test_preds = []
    all_cv_scores = []
    
    for seed in seeds:
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        
        oof_lgb = np.zeros((X.shape[0], 7))
        test_lgb = np.zeros((X_test.shape[0], 7))
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            lgb_model = lgb.LGBMClassifier(
                objective='multiclass', num_class=7, n_estimators=500,
                learning_rate=0.1, num_leaves=31, feature_fraction=0.8,
                bagging_fraction=0.8, random_state=seed, n_jobs=-1, verbose=-1
            )
            lgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                         callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)])
            
            oof_lgb[val_idx] = lgb_model.predict_proba(X_val)
            test_lgb += lgb_model.predict_proba(X_test) / N_FOLDS
        
        cv_score = f1_score(y, np.argmax(oof_lgb, axis=1), average='weighted')
        all_cv_scores.append(cv_score)
        all_test_preds.append(test_lgb)
        print(f"Seed {seed}: CV = {cv_score:.4f}")
    
    print(f"Mean CV across seeds: {np.mean(all_cv_scores):.4f} (+/- {np.std(all_cv_scores):.4f})")
    
    # Average all seed predictions
    final_probs = np.mean(all_test_preds, axis=0)
    preds = np.argmax(final_probs, axis=1)
    save_submission(preds, sample_sub, 'submission_top6.csv')

# ==================== TOP7: Optimized Pseudo-Labeling ====================
def generate_top7(X, y, X_test, sample_sub):
    """Top7: Pseudo-labeling with high confidence threshold + ensemble."""
    print("\n" + "="*50)
    print("TOP7: Optimized Pseudo-Labeling (threshold=0.95)")
    print("="*50)
    
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    
    # Stage 1: Train base models
    oof_xgb = np.zeros((X.shape[0], 7))
    oof_lgb = np.zeros((X.shape[0], 7))
    oof_cat = np.zeros((X.shape[0], 7))
    test_xgb = np.zeros((X_test.shape[0], 7))
    test_lgb = np.zeros((X_test.shape[0], 7))
    test_cat = np.zeros((X_test.shape[0], 7))
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        xgb_model = xgb.XGBClassifier(
            objective='multi:softprob', num_class=7, n_estimators=500,
            learning_rate=0.1, max_depth=6, subsample=0.8, colsample_bytree=0.8,
            random_state=SEED, n_jobs=-1, tree_method='hist', early_stopping_rounds=50
        )
        xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        oof_xgb[val_idx] = xgb_model.predict_proba(X_val)
        test_xgb += xgb_model.predict_proba(X_test) / N_FOLDS
        
        lgb_model = lgb.LGBMClassifier(
            objective='multiclass', num_class=7, n_estimators=500,
            learning_rate=0.1, num_leaves=31, feature_fraction=0.8,
            bagging_fraction=0.8, random_state=SEED, n_jobs=-1, verbose=-1
        )
        lgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                     callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)])
        oof_lgb[val_idx] = lgb_model.predict_proba(X_val)
        test_lgb += lgb_model.predict_proba(X_test) / N_FOLDS
        
        cat_model = CatBoostClassifier(
            loss_function='MultiClass', iterations=500, learning_rate=0.1,
            depth=6, random_seed=SEED, verbose=False, allow_writing_files=False
        )
        cat_model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=50)
        oof_cat[val_idx] = cat_model.predict_proba(X_val)
        test_cat += cat_model.predict_proba(X_test) / N_FOLDS
        
        print(f"Fold {fold+1}")
    
    # Weighted ensemble
    ensemble_probs = (test_xgb + test_lgb + test_cat) / 3
    ensemble_oof = (oof_xgb + oof_lgb + oof_cat) / 3
    
    # Pseudo-labeling: add high-confidence test predictions
    confidence_threshold = 0.95
    max_probs = np.max(ensemble_probs, axis=1)
    confident_mask = max_probs >= confidence_threshold
    pseudo_labels = np.argmax(ensemble_probs, axis=1)
    
    print(f"\nConfident predictions (threshold={confidence_threshold}): {confident_mask.sum()} / {len(confident_mask)}")
    
    # Stage 2: Retrain with pseudo-labels
    X_augmented = pd.concat([X, X_test[confident_mask]], ignore_index=True)
    y_augmented = pd.concat([y, pd.Series(pseudo_labels[confident_mask])], ignore_index=True)
    
    skf2 = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED+1)
    final_test_preds = np.zeros((X_test.shape[0], 7))
    
    for fold, (train_idx, val_idx) in enumerate(skf2.split(X_augmented, y_augmented)):
        X_train = X_augmented.iloc[train_idx]
        y_train = y_augmented.iloc[train_idx]
        
        lgb_final = lgb.LGBMClassifier(
            objective='multiclass', num_class=7, n_estimators=500,
            learning_rate=0.1, num_leaves=31, feature_fraction=0.8,
            bagging_fraction=0.8, random_state=SEED+1, n_jobs=-1, verbose=-1
        )
        lgb_final.fit(X_train, y_train)
        final_test_preds += lgb_final.predict_proba(X_test) / N_FOLDS
    
    preds = np.argmax(final_test_preds, axis=1)
    save_submission(preds, sample_sub, 'submission_top7.csv')

def main():
    train, test, sample_sub = load_data()
    X, y, X_test = preprocess(train, test)
    
    generate_top4(X, y, X_test, sample_sub)
    generate_top5(X, y, X_test, sample_sub)
    generate_top6(X, y, X_test, sample_sub)
    generate_top7(X, y, X_test, sample_sub)
    
    print("\n" + "="*50)
    print("ALL SUBMISSIONS GENERATED!")
    print("="*50)

if __name__ == "__main__":
    main()
