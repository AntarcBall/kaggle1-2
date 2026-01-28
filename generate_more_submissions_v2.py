"""
Generate additional submission files (top8, top9, top10, top11, top12) with diverse strategies.
"""
import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier, 
                              VotingClassifier, HistGradientBoostingClassifier,
                              GradientBoostingClassifier, StackingClassifier)
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.linear_model import LogisticRegression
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

# ==================== TOP8: HistGradientBoosting + Quantile Transform ====================
def generate_top8(X, y, X_test, sample_sub):
    """Top8: HistGradientBoosting with QuantileTransformer for robust scaling."""
    print("\n" + "="*50)
    print("TOP8: HistGradientBoosting + Quantile Transform")
    print("="*50)
    
    scaler = QuantileTransformer(n_quantiles=100, random_state=SEED)
    X_scaled = scaler.fit_transform(X)
    X_test_scaled = scaler.transform(X_test)
    
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    
    oof_hgb = np.zeros((X.shape[0], 7))
    test_hgb = np.zeros((X_test.shape[0], 7))
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        hgb = HistGradientBoostingClassifier(
            max_iter=500,
            learning_rate=0.1,
            max_depth=10,
            min_samples_leaf=20,
            l2_regularization=0.1,
            random_state=SEED,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=50
        )
        hgb.fit(X_train, y_train)
        oof_hgb[val_idx] = hgb.predict_proba(X_val)
        test_hgb += hgb.predict_proba(X_test_scaled) / N_FOLDS
        
        print(f"Fold {fold+1} | HGB: {f1_score(y_val, hgb.predict(X_val), average='weighted'):.4f}")
    
    score = f1_score(y, np.argmax(oof_hgb, axis=1), average='weighted')
    print(f"HGB CV Score: {score:.4f}")
    
    preds = np.argmax(test_hgb, axis=1)
    save_submission(preds, sample_sub, 'submission_top8.csv')

# ==================== TOP9: Optimized GradientBoosting ====================
def generate_top9(X, y, X_test, sample_sub):
    """Top9: Sklearn GradientBoosting with careful tuning."""
    print("\n" + "="*50)
    print("TOP9: Optimized Sklearn GradientBoosting")
    print("="*50)
    
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    
    oof_gb = np.zeros((X.shape[0], 7))
    test_gb = np.zeros((X_test.shape[0], 7))
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        gb = GradientBoostingClassifier(
            n_estimators=300,
            learning_rate=0.1,
            max_depth=6,
            min_samples_split=10,
            min_samples_leaf=5,
            subsample=0.8,
            random_state=SEED
        )
        gb.fit(X_train, y_train)
        oof_gb[val_idx] = gb.predict_proba(X_val)
        test_gb += gb.predict_proba(X_test) / N_FOLDS
        
        print(f"Fold {fold+1} | GB: {f1_score(y_val, gb.predict(X_val), average='weighted'):.4f}")
    
    score = f1_score(y, np.argmax(oof_gb, axis=1), average='weighted')
    print(f"GB CV Score: {score:.4f}")
    
    preds = np.argmax(test_gb, axis=1)
    save_submission(preds, sample_sub, 'submission_top9.csv')

# ==================== TOP10: Super Voting Ensemble ====================
def generate_top10(X, y, X_test, sample_sub):
    """Top10: Hard voting ensemble of diverse models."""
    print("\n" + "="*50)
    print("TOP10: Super Voting Ensemble (Hard Voting)")
    print("="*50)
    
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    
    all_oof_preds = []
    all_test_preds = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        # Train multiple models
        xgb_model = xgb.XGBClassifier(
            objective='multi:softprob', num_class=7, n_estimators=300,
            learning_rate=0.1, max_depth=6, subsample=0.8, colsample_bytree=0.8,
            random_state=SEED, n_jobs=-1, tree_method='hist'
        )
        xgb_model.fit(X_train, y_train)
        
        lgb_model = lgb.LGBMClassifier(
            objective='multiclass', num_class=7, n_estimators=300,
            learning_rate=0.1, num_leaves=31, feature_fraction=0.8,
            bagging_fraction=0.8, random_state=SEED, n_jobs=-1, verbose=-1
        )
        lgb_model.fit(X_train, y_train)
        
        cat_model = CatBoostClassifier(
            loss_function='MultiClass', iterations=300, learning_rate=0.1,
            depth=6, random_seed=SEED, verbose=False, allow_writing_files=False
        )
        cat_model.fit(X_train, y_train)
        
        rf_model = RandomForestClassifier(
            n_estimators=300, max_depth=15, random_state=SEED, n_jobs=-1
        )
        rf_model.fit(X_train, y_train)
        
        et_model = ExtraTreesClassifier(
            n_estimators=300, max_depth=15, random_state=SEED, n_jobs=-1
        )
        et_model.fit(X_train, y_train)
        
        # Get predictions (hard voting = most common class)
        preds = np.array([
            xgb_model.predict(X_val),
            lgb_model.predict(X_val),
            cat_model.predict(X_val).flatten(),
            rf_model.predict(X_val),
            et_model.predict(X_val)
        ])
        
        # For test, accumulate probabilities
        test_probs = (
            xgb_model.predict_proba(X_test) +
            lgb_model.predict_proba(X_test) +
            cat_model.predict_proba(X_test) +
            rf_model.predict_proba(X_test) +
            et_model.predict_proba(X_test)
        )
        
        all_oof_preds.append(preds)
        all_test_preds.append(test_probs)
        
        # Calculate fold score using majority voting
        from scipy import stats
        mode_preds = stats.mode(preds, axis=0)[0].flatten()
        fold_score = f1_score(y_val, mode_preds, average='weighted')
        print(f"Fold {fold+1} | Voting Score: {fold_score:.4f}")
    
    # Final prediction: sum of test probs across folds, then average
    final_probs = np.mean(all_test_preds, axis=0)
    preds = np.argmax(final_probs, axis=1)
    
    # Calculate CV score
    all_preds_flat = np.concatenate(all_oof_preds, axis=1)
    mode_preds = stats.mode(all_preds_flat, axis=0)[0].flatten()
    cv_score = f1_score(y, mode_preds, average='weighted')
    print(f"Voting Ensemble CV Score: {cv_score:.4f}")
    
    save_submission(preds, sample_sub, 'submission_top10.csv')

# ==================== TOP11: Feature Selection + Tuned XGB ====================
def generate_top11(X, y, X_test, sample_sub):
    """Top11: XGBoost with feature importance selection."""
    print("\n" + "="*50)
    print("TOP11: Feature Selection + Tuned XGBoost")
    print("="*50)
    
    # First, train XGB to get feature importances
    X_full = X.copy()
    y_full = y.copy()
    
    xgb_temp = xgb.XGBClassifier(
        objective='multi:softprob', num_class=7, n_estimators=300,
        learning_rate=0.1, max_depth=6, random_state=SEED, n_jobs=-1
    )
    xgb_temp.fit(X_full, y_full)
    
    # Get feature importances
    importances = xgb_temp.feature_importances_
    feature_names = X.columns.tolist()
    
    # Select top features (above median importance)
    threshold = np.median(importances)
    selected_features = [f for f, imp in zip(feature_names, importances) if imp >= threshold]
    
    print(f"Selected {len(selected_features)} features out of {len(feature_names)}")
    print(f"Selected: {selected_features}")
    
    X_selected = X[selected_features]
    X_test_selected = X_test[selected_features]
    
    # Now train with selected features
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    
    oof_xgb = np.zeros((X_selected.shape[0], 7))
    test_xgb = np.zeros((X_test_selected.shape[0], 7))
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_selected, y_full)):
        X_train, X_val = X_selected.iloc[train_idx], X_selected.iloc[val_idx]
        y_train, y_val = y_full.iloc[train_idx], y_full.iloc[val_idx]
        
        model = xgb.XGBClassifier(
            objective='multi:softprob', num_class=7, n_estimators=500,
            learning_rate=0.08, max_depth=7, subsample=0.85, colsample_bytree=0.85,
            min_child_weight=2, gamma=0.05, reg_alpha=0.05, reg_lambda=0.5,
            random_state=SEED, n_jobs=-1, tree_method='hist', early_stopping_rounds=50
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        
        oof_xgb[val_idx] = model.predict_proba(X_val)
        test_xgb += model.predict_proba(X_test_selected) / N_FOLDS
        
        print(f"Fold {fold+1} | XGB: {f1_score(y_val, model.predict(X_val), average='weighted'):.4f}")
    
    score = f1_score(y_full, np.argmax(oof_xgb, axis=1), average='weighted')
    print(f"XGB (Feature Selected) CV Score: {score:.4f}")
    
    preds = np.argmax(test_xgb, axis=1)
    save_submission(preds, sample_sub, 'submission_top11.csv')

# ==================== TOP12: LGBM + CatBoost Blend ====================
def generate_top12(X, y, X_test, sample_sub):
    """Top12: Clean LGBM + CatBoost blend (no XGB)."""
    print("\n" + "="*50)
    print("TOP12: LGBM + CatBoost Blend (No XGB)")
    print("="*50)
    
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    
    oof_lgb = np.zeros((X.shape[0], 7))
    oof_cat = np.zeros((X.shape[0], 7))
    test_lgb = np.zeros((X_test.shape[0], 7))
    test_cat = np.zeros((X_test.shape[0], 7))
    
    scores_lgb = []
    scores_cat = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        lgb_model = lgb.LGBMClassifier(
            objective='multiclass', num_class=7, n_estimators=600,
            learning_rate=0.08, num_leaves=40, feature_fraction=0.85,
            bagging_fraction=0.85, bagging_freq=5, min_child_samples=20,
            reg_alpha=0.1, reg_lambda=0.1,
            random_state=SEED, n_jobs=-1, verbose=-1
        )
        lgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                     callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)])
        
        oof_lgb[val_idx] = lgb_model.predict_proba(X_val)
        test_lgb += lgb_model.predict_proba(X_test) / N_FOLDS
        lgb_score = f1_score(y_val, lgb_model.predict(X_val), average='weighted')
        scores_lgb.append(lgb_score)
        
        cat_model = CatBoostClassifier(
            loss_function='MultiClass', iterations=600, learning_rate=0.08,
            depth=7, l2_leaf_reg=3, random_seed=SEED, 
            verbose=False, allow_writing_files=False
        )
        cat_model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=50)
        
        oof_cat[val_idx] = cat_model.predict_proba(X_val)
        test_cat += cat_model.predict_proba(X_test) / N_FOLDS
        cat_score = f1_score(y_val, cat_model.predict(X_val).flatten(), average='weighted')
        scores_cat.append(cat_score)
        
        print(f"Fold {fold+1} | LGB: {lgb_score:.4f} | CAT: {cat_score:.4f}")
    
    print(f"Mean F1 | LGB: {np.mean(scores_lgb):.4f} | CAT: {np.mean(scores_cat):.4f}")
    
    # Find best blend ratio
    best_score, best_w = 0, (1, 1)
    for w1 in range(1, 10):
        for w2 in range(1, 10):
            ens = (w1 * oof_lgb + w2 * oof_cat) / (w1 + w2)
            score = f1_score(y, np.argmax(ens, axis=1), average='weighted')
            if score > best_score:
                best_score, best_w = score, (w1, w2)
    
    print(f"Best blend: {best_score:.4f} (LGB={best_w[0]}, CAT={best_w[1]})")
    
    final_probs = (best_w[0] * test_lgb + best_w[1] * test_cat) / sum(best_w)
    preds = np.argmax(final_probs, axis=1)
    save_submission(preds, sample_sub, 'submission_top12.csv')

def main():
    train, test, sample_sub = load_data()
    X, y, X_test = preprocess(train, test)
    
    generate_top8(X, y, X_test, sample_sub)
    generate_top9(X, y, X_test, sample_sub)
    generate_top10(X, y, X_test, sample_sub)
    generate_top11(X, y, X_test, sample_sub)
    generate_top12(X, y, X_test, sample_sub)
    
    print("\n" + "="*50)
    print("ALL SUBMISSIONS (TOP8-TOP12) GENERATED!")
    print("="*50)

if __name__ == "__main__":
    main()
